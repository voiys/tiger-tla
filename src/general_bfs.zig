//! Tier-2 breadth-first model checker over the general evaluator (`eval.ModelEnv`).
//!
//! Semantics follow TLC (and fasttlc's checker): initial states are counted as generated, a
//! state outside the CONSTRAINT is not stored but its invariants are still checked, invariants
//! are checked on every initial state and on every new successor in generation order, and a
//! violation reports the shortest trace (BFS parents) up to the offending state.
//!
//! Safety searches retain two levels of state values and replay the recorded shortest path.
//! Graph searches keep permanent rows for liveness. The search runs on one worker:
//! the evaluator and the value arenas are single-threaded, so `CheckOptions.workers` is accepted
//! but the search does not split across threads.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const ast = @import("ast.zig");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const por = @import("por.zig");
const simulate = @import("simulate.zig");
const spin_barrier = @import("spin_barrier.zig");
const mem_util = @import("mem_util.zig");
const disk_store = @import("disk_store.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const inc_unpacked_mod = @import("general_bfs_inc_unpacked.zig");
const inc_packed_mod = @import("general_bfs_inc_packed.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const none = value.none;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const disk_seen_id = fpset_mod.disk_seen_id;

pub const BfsError = fpset_mod.BfsError;

pub const TemporalHit = union(enum) {
    violated: struct {
        prop_name: []const u8,
        states: []u32,
        actions: []i32,
    },
    eval_error: []const u8,
};

/// Packed state-row storage returned from `run_general_bfs_packed` when record mode runs packed.
pub const PackedGraph = struct {
    schema: packed_row.PackedSchema = .empty,
    leaves: packed_row.PackedLeafPool = .empty,
    store: packed_row.PackedRowStore = .empty,

    pub const empty: PackedGraph = .{};

    pub fn active(self: *const PackedGraph) bool {
        assert(!self.schema.active or self.schema.total_slots > 0);
        return self.schema.active;
    }

    pub fn deinit(self: *PackedGraph, gpa: std.mem.Allocator) void {
        assert(!self.schema.active or self.schema.total_slots > 0);
        self.store.deinit(gpa);
        self.leaves.deinit(gpa);
        self.schema.deinit(gpa);
        self.* = .empty;
    }

    pub inline fn read_row(
        self: *const PackedGraph,
        s: u32,
        buf: *[packed_row.max_flat_slots]packed_row.LeafId,
    ) []const packed_row.LeafId {
        assert(self.schema.active);
        return self.store.read_row(s, buf);
    }

    pub fn materialize_state(
        self: *const PackedGraph,
        pool: *value.ValuePool,
        s: u32,
        out: *[packed_row.max_vars]ValueId,
    ) value.Error![]const ValueId {
        assert(self.schema.active);
        var buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const slots = self.store.read_row(s, &buf);
        return materialize_row_buf(&self.schema, &self.leaves, null, pool, slots, out);
    }
};

pub const TemporalHooks = struct {
    ctx: *anyopaque,
    on_init_fn: ?*const fn (
        ctx: *anyopaque,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    on_step_fn: ?*const fn (
        ctx: *anyopaque,
        src_id: u32,
        dst_id: u32,
        dst_row: []const ValueId,
        act: i32,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    periodic_live_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        all_rows: []const ValueId,
        result: *types.CheckResult,
    ) BfsError!bool = null,
    periodic_live_packed_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        packed_graph: *const PackedGraph,
        result: *types.CheckResult,
    ) BfsError!bool = null,
};

fn sym_order_weight(p: *const value.ValuePool, v: ValueId) u64 {
    assert(v != none);
    const e = p.get(v);
    assert(e.tag != .undef);
    return switch (e.tag) {
        .bool_v, .int_v, .str_v, .model_v => 0,
        .tuple, .record, .fcn => blk: {
            if (e.n == 0) break :blk 0;
            const start: u32 = if (e.tag == .tuple) 0 else e.n;
            const vals = p.kids_slice(v)[start .. start + e.n];
            for (vals) |kv| {
                const kt = p.tag(kv);
                if (kt != .bool_v and kt != .int_v and kt != .str_v and kt != .model_v) {
                    break :blk 2;
                }
            }
            break :blk 1;
        },
        .lazy_fcn => 2,
        else => if (value.ValuePool.is_set_tag(e.tag)) 3 else 4,
    };
}

// ==================================================================== fingerprint set

const tag_byte = fpset_mod.tag_byte;
const match_byte = fpset_mod.match_byte;
const match_tag_any_level = fpset_mod.match_tag_any_level;
const load_ctrl = fpset_mod.load_ctrl;
pub const FpSet128 = fpset_mod.FpSet128;
pub const FpSet = FpSet128;

const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;
const var_term128 = fast_fpset_mod.var_term128;
const fp128_add = fast_fpset_mod.fp128_add;
const fp128_delta = fast_fpset_mod.fp128_delta;
const mix128 = fast_fpset_mod.mix128;

// ==================================================================== the checker

const Failure = struct {
    status: types.CheckStatus,
    name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    /// state ids of the trace (the last one may be `trace_extra` instead)
    trace_to: u32 = no_parent,
    /// a successor that is not (or not yet) stored, appended after `trace_to`
    extra_row: ?[]const ValueId = null,
    extra_act: i32 = -1,
    queue_adjust: u64 = 0,
    /// TLC's error code for an evaluation error (`eval_code_invariant`/`eval_code_spec`), or 0.
    eval_code: u16 = 0,
    /// the evaluation error happened on a state outside the model
    eval_nested: bool = false,
    initial_violation: bool = false,
    safety_temporal: bool = false,
    /// Pre-formatted trace from an on-the-fly safety temporal monitor or periodic liveness check.
    custom_trace: ?[]const u8 = null,
    periodic_result: ?types.CheckResult = null,
    /// Violated invariant index for Mode B unreduced trace verification.
    violated_inv_idx: u32 = invalid,
};

const PermMap = std.AutoHashMapUnmanaged(u32, u32);
const max_flat_sym: usize = 32;

const FlatPerm = struct {
    from_id: [max_flat_sym]ValueId = @splat(none),
    to_id: [max_flat_sym]ValueId = @splat(none),
    len: u8 = 0,
};

/// Sorts `keys` (all model values of one type) by name id, permuting `vals` alongside when given.
/// False (nothing changed) when they are not all of one model type or exceed 16 entries.
fn try_sort_model_pairs(
    pool: *const value.ValuePool,
    keys: []ValueId,
    vals: ?[]ValueId,
) bool {
    assert(vals == null or vals.?.len == keys.len);
    assert(pool.empty_set != none);
    if (keys.len == 0 or keys.len > 16) return false;
    const first = pool.get(keys[0]);
    if (first.tag != .model_v) return false;
    const mt = first.b;
    var str_ids: [16]u32 = undefined;
    str_ids[0] = first.a;
    for (keys[1..], 1..) |k, idx| {
        const e = pool.get(k);
        if (e.tag != .model_v or e.b != mt) return false;
        str_ids[idx] = e.a;
    }
    var i: usize = 1;
    while (i < keys.len) : (i += 1) {
        const ks = str_ids[i];
        const kv = keys[i];
        const vv = if (vals) |vs| vs[i] else none;
        var j = i;
        while (j > 0 and str_ids[j - 1] > ks) : (j -= 1) {
            str_ids[j] = str_ids[j - 1];
            keys[j] = keys[j - 1];
            if (vals) |vs| vs[j] = vs[j - 1];
        }
        str_ids[j] = ks;
        keys[j] = kv;
        if (vals) |vs| vs[j] = vv;
    }
    return true;
}

pub const sym_group_max: usize = 1 << 16;
const direct_sym_threshold: u64 = 1;
const max_sym_blocks: usize = 8;
pub const max_sym_elems: usize = 64;

const SymElemRef = struct {
    block: u8,
    idx: u8,
};

const SymCell = struct {
    block: u8,
    src: u64,
    dst: u64,
};

const SymUndo = struct {
    ci: u8,
    prev: SymCell,
};

const SymRel = enum(u8) { eq, lt };

const SymFrame = struct {
    k: u32,
    rel: SymRel,
    branch_ci: u8,
    branch_u: u8,
    rem_dst: u64,
    undo_base: u32,
    cell_count_base: u8,
    child_undo_base: u32,
    child_cell_count: u8,
};

const SymBranch = struct {
    ci: u8,
    u: u8,
};

const RefineResult = union(enum) {
    invariant,
    resolved,
    need_branch: SymBranch,
};

fn sat_factorial(n: usize) u64 {
    assert(n <= max_sym_elems);
    assert(direct_sym_threshold >= 1);
    var acc: u64 = 1;
    var k: u64 = 2;
    while (k <= n) : (k += 1) acc = acc *| k;
    return acc;
}

fn low_bits(mask: u64, count: u32) u64 {
    assert(@popCount(mask) >= count);
    assert(count <= 64);
    var rem = mask;
    var out: u64 = 0;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const bit = rem & (~rem +% 1);
        out |= bit;
        rem ^= bit;
    }
    assert(@popCount(out) == count);
    return out;
}

fn block_full_mask(len: u8) u64 {
    assert(len >= 1);
    assert(len <= 64);
    const full: u64 = if (len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(len)) - 1;
    assert(@popCount(full) == len);
    return full;
}

const max_flat_nodes: usize = 4096;
const max_perm_cells: usize = 8;
const direct_fp_salt_lo: u64 = 0xD1AE_C759_4D00_0001;
const direct_fp_salt_hi: u64 = 0x594D_4650_5341_4C54;

const FlatKind = enum(u8) {
    const_val,
    sym_elem,
    tuple,
    record,
    set_enum,
    fcn,
};

const FlatNode = struct {
    kind: FlatKind,
    elem_idx: u8 = 0,
    child_start: u32 = 0,
    child_len: u32 = 0,
    meta_start: u32 = 0,
    fp: value.Fp128 = .zero,
};

const BuildFrame = struct {
    id: ValueId,
    expanded: bool = false,
    node_base: u32 = 0,
    child_base: u32 = 0,
    meta_base: u32 = 0,
    out_base: u32 = 0,
    child_count: u32 = 0,
};

const PermCell = struct {
    block: u8,
    len: u8,
    dst_start: u8,
    src: [5]u8 = undefined,
};

const max_small_group: usize = 48;
const max_small_elems: usize = 10;
const orbit_cache_size: usize = 8192;
const orbit_cache_mask: usize = orbit_cache_size - 1;
const orbit_sym_tag: u32 = 0x8000_0000;

inline fn pad_group_m(m: usize) usize {
    assert(m >= 2);
    assert(m <= max_small_group);
    const mp = (m + 3) & ~@as(usize, 3);
    assert(mp >= m);
    assert(mp <= max_small_group);
    return mp;
}

const PackedOrbFrame = struct {
    node_idx: u16,
    slot_base: u16,
    next_child: u16 = 0,
    res_base: u32,
    fp_base: u32,
};

const PackedOrbSrc = enum(u8) {
    const_fp,
    sym_elem,
    global_leaf,
    local_leaf,
    ephem_leaf,
    tmp_stk,
};

const PackedOrbRes = struct {
    src: PackedOrbSrc,
    const_fp: value.Fp128 = .zero,
    off: u32 = 0,
};

const PackedOrbitDelta = struct {
    fp: value.Fp128,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask = packed_row.slot_mask_empty,
};

/// Precomputed schema & global-leaf symmetry orbit table for packed-row BFS (`|G| <= 48`).
const PackedSymPlan = struct {
    const max_slot_orb: usize = 8;

    active: bool = false,
    m: u8 = 0,
    node_meta_off: []u32 = &.{},
    key_is_sym: []bool = &.{},
    key_fps: []value.Fp128 = &.{},
    univ_off: []u32 = &.{},
    univ_has_sym: []bool = &.{},
    univ_is_sym: []bool = &.{},
    univ_fps: []value.Fp128 = &.{},
    empty_set_fp: value.Fp128 = .zero,
    leaf_orbs: std.ArrayList(OrbRes) = .empty,
    leaf_sym_fps: std.ArrayList(value.Fp128) = .empty,
    leaf_pm_lo: std.ArrayList(u64) = .empty,
    leaf_pm_hi: std.ArrayList(u64) = .empty,
    synced_leaves: u32 = 0,
    flat_active: bool = false,
    m_pad: u8 = 0,
    slot_perm_lo: []u64 = &.{},
    slot_perm_hi: []u64 = &.{},
    slot_fixed: [packed_row.max_flat_slots]bool = @splat(false),
    slot_orb_k: [packed_row.max_flat_slots]u8 = @splat(0),
    slot_orb_off: [packed_row.max_flat_slots]u16 = @splat(0),
    slot_orb_basis: []value.Fp128 = &.{},
    slot_orb_idx: []u8 = &.{},
    slot_basis: [packed_row.max_flat_slots]value.Fp128 = @splat(value.Fp128.zero),
    raw_slot_ui: [packed_row.max_flat_slots]u8 = @splat(0),
    raw_slot_word: [packed_row.max_flat_slots]u8 = @splat(0),
    bit_perm_lo: []u64 = &.{},
    bit_perm_hi: []u64 = &.{},

    fn deinit(self: *PackedSymPlan, gpa: std.mem.Allocator) void {
        assert(self.m <= max_small_group);
        assert(self.synced_leaves <= self.leaf_orbs.items.len);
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
            if (@field(self, f).len > 0) gpa.free(@field(self, f));
        }
        mem_util.deinit_fields(self, gpa);
        self.* = .{};
    }

    fn init(
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        dsym: *DirectSym,
        pool: *value.ValuePool,
    ) value.Error!PackedSymPlan {
        assert(schema.active and dsym.small_m >= 2);
        assert(dsym.small_m <= max_small_group);
        try dsym.ensure_orbit_cache(gpa);
        const m: usize = dsym.small_m;
        const empty_fp = try Checker.fingerprint_value(pool, pool.empty_set);
        const node_meta_off = try gpa.alloc(u32, schema.nodes.len);
        errdefer gpa.free(node_meta_off);
        @memset(node_meta_off, 0);
        var key_is_sym: std.ArrayList(bool) = .empty;
        errdefer key_is_sym.deinit(gpa);
        var key_fps: std.ArrayList(value.Fp128) = .empty;
        errdefer key_fps.deinit(gpa);
        for (schema.nodes, 0..) |nd, ni| {
            if (nd.kind != .fixed_fcn) continue;
            node_meta_off[ni] = @intCast(key_is_sym.items.len);
            for (0..nd.len) |c| {
                const kv = try schema.slot_key_val(pool, @intCast(ni), @intCast(c));
                const orb = (try dsym.orb_eval_value(gpa, pool, kv)) orelse {
                    gpa.free(node_meta_off);
                    key_is_sym.deinit(gpa);
                    key_fps.deinit(gpa);
                    return .{};
                };
                try append_orb_entry(gpa, dsym, orb, m, &key_is_sym, &key_fps);
            }
        }
        return init_univs(
            gpa,
            schema,
            dsym,
            pool,
            empty_fp,
            node_meta_off,
            &key_is_sym,
            &key_fps,
        );
    }

    fn init_univs(
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        dsym: *DirectSym,
        pool: *value.ValuePool,
        empty_fp: value.Fp128,
        node_meta_off: []u32,
        key_is_sym: *std.ArrayList(bool),
        key_fps: *std.ArrayList(value.Fp128),
    ) value.Error!PackedSymPlan {
        assert(dsym.small_m >= 2);
        assert(dsym.small_m <= max_small_group);
        const m: usize = dsym.small_m;
        const univ_off = try gpa.alloc(u32, schema.bitset_univs.len);
        errdefer gpa.free(univ_off);
        const univ_has_sym = try gpa.alloc(bool, schema.bitset_univs.len);
        errdefer gpa.free(univ_has_sym);
        var univ_is_sym: std.ArrayList(bool) = .empty;
        errdefer univ_is_sym.deinit(gpa);
        var univ_fps: std.ArrayList(value.Fp128) = .empty;
        errdefer univ_fps.deinit(gpa);
        for (schema.bitset_univs, 0..) |bu, ui| {
            univ_off[ui] = @intCast(univ_is_sym.items.len);
            var any_u = false;
            for (bu.elems) |ev| {
                const orb = (try dsym.orb_eval_value(gpa, pool, ev)) orelse {
                    gpa.free(node_meta_off);
                    key_is_sym.deinit(gpa);
                    key_fps.deinit(gpa);
                    gpa.free(univ_off);
                    gpa.free(univ_has_sym);
                    univ_is_sym.deinit(gpa);
                    univ_fps.deinit(gpa);
                    return .{};
                };
                if (orb.is_sym) any_u = true;
                try append_orb_entry(gpa, dsym, orb, m, &univ_is_sym, &univ_fps);
            }
            univ_has_sym[ui] = any_u;
        }
        const kis = try key_is_sym.toOwnedSlice(gpa);
        errdefer gpa.free(kis);
        const kfps = try key_fps.toOwnedSlice(gpa);
        errdefer gpa.free(kfps);
        const uis = try univ_is_sym.toOwnedSlice(gpa);
        errdefer gpa.free(uis);
        const ufps = try univ_fps.toOwnedSlice(gpa);
        errdefer gpa.free(ufps);
        var plan: PackedSymPlan = .{
            .active = true,
            .m = dsym.small_m,
            .node_meta_off = node_meta_off,
            .key_is_sym = kis,
            .key_fps = kfps,
            .univ_off = univ_off,
            .univ_has_sym = univ_has_sym,
            .univ_is_sym = uis,
            .univ_fps = ufps,
            .empty_set_fp = empty_fp,
        };
        try plan.init_flat_perm(gpa, schema);
        return plan;
    }

    fn match_orbit_bijection(
        is_sym: []const bool,
        fps: []const value.Fp128,
        m: usize,
        out_perm: []u16,
    ) bool {
        const n = is_sym.len;
        assert(m >= 2);
        assert(m <= max_small_group);
        assert(fps.len == n * m);
        assert(out_perm.len == n * m);
        if (n == 0 or n > packed_row.max_bitset_elems) return false;
        for (0..n) |i| {
            const fi = fps[i * m];
            for (i + 1..n) |j| if (fi.eql(fps[j * m])) return false;
        }
        var seen: [packed_row.max_bitset_elems]u8 = undefined;
        for (0..m) |p| {
            @memset(seen[0..n], 0);
            for (0..n) |c| {
                const dst: usize = if (!is_sym[c]) c else blk: {
                    const target = fps[c * m + p];
                    var found: usize = n;
                    for (0..n) |j| {
                        if (fps[j * m].eql(target)) {
                            found = j;
                            break;
                        }
                    }
                    if (found == n) return false;
                    break :blk found;
                };
                if (seen[dst] != 0) return false;
                seen[dst] = 1;
                out_perm[c * m + p] = @intCast(dst);
            }
            if (p == 0) {
                for (0..n) |c| if (out_perm[c * m] != c) return false;
            }
        }
        return true;
    }

    const FlatWalkFrame = struct {
        node_idx: u16,
        src_base: u16,
        dst_base: [max_small_group]u16,
    };

    fn walk_flat_fcn(
        self: *const PackedSymPlan,
        schema: *const packed_row.PackedSchema,
        fr: FlatWalkFrame,
        nd: packed_row.ShapeNode,
        kperm: *[packed_row.max_dom_len * max_small_group]u16,
        stk: *[packed_row.max_flat_slots]FlatWalkFrame,
        sp: *usize,
    ) bool {
        const m: usize = self.m;
        assert(nd.kind == .fixed_fcn and m >= 2);
        assert(m <= max_small_group);
        if (nd.len > packed_row.max_dom_len or sp.* + nd.len > stk.len) return false;
        const ko = self.node_meta_off[fr.node_idx];
        const kp = kperm[0 .. @as(usize, nd.len) * m];
        if (!match_orbit_bijection(
            self.key_is_sym[ko..][0..nd.len],
            self.key_fps[ko * m ..][0 .. @as(usize, nd.len) * m],
            m,
            kp,
        )) return false;
        if (!nd.uniform) {
            for (0..nd.len) |c| {
                for (0..m) |p| if (kp[c * m + p] != c) return false;
            }
        }
        for (0..nd.len) |c| {
            const ss = schema.child_at(fr.node_idx, @intCast(c));
            var nf: FlatWalkFrame = .{
                .node_idx = ss.child_node,
                .src_base = fr.src_base + ss.rel_slot,
                .dst_base = undefined,
            };
            for (0..m) |p| {
                const ds = schema.child_at(fr.node_idx, kp[c * m + p]);
                nf.dst_base[p] = fr.dst_base[p] + ds.rel_slot;
            }
            stk[sp.*] = nf;
            sp.* += 1;
        }
        return true;
    }

    fn walk_flat_var(
        self: *const PackedSymPlan,
        schema: *const packed_row.PackedSchema,
        vi: u16,
        slot_perm: []u16,
        raw_ui: *[packed_row.max_flat_slots]u8,
        raw_word: *[packed_row.max_flat_slots]u8,
    ) bool {
        const m: usize = self.m;
        assert(vi < schema.n_vars and m >= 2);
        assert(m <= max_small_group);
        var stk: [packed_row.max_flat_slots]FlatWalkFrame = undefined;
        var sp: usize = 1;
        stk[0] = .{
            .node_idx = schema.var_roots[vi],
            .src_base = schema.var_slot_start[vi],
            .dst_base = @splat(schema.var_slot_start[vi]),
        };
        var kperm: [packed_row.max_dom_len * max_small_group]u16 = undefined;
        while (sp > 0) {
            sp -= 1;
            const fr = stk[sp];
            const nd = schema.nodes[fr.node_idx];
            switch (nd.kind) {
                .leaf => {
                    for (0..m) |p| slot_perm[@as(usize, fr.src_base) * m + p] = fr.dst_base[p];
                },
                .bitset_set => {
                    for (0..m) |p| if (fr.dst_base[p] != fr.src_base) return false;
                    for (0..nd.slot_count) |wi| {
                        const si = fr.src_base + wi;
                        raw_ui[si] = @intCast(nd.key_start);
                        raw_word[si] = @intCast(wi);
                        for (0..m) |p| slot_perm[si * m + p] = @intCast(si);
                    }
                },
                .fixed_record, .fixed_tuple => {
                    if (sp + nd.len > stk.len) return false;
                    for (0..nd.len) |c| {
                        const step = schema.child_at(fr.node_idx, @intCast(c));
                        var nf: FlatWalkFrame = .{
                            .node_idx = step.child_node,
                            .src_base = fr.src_base + step.rel_slot,
                            .dst_base = undefined,
                        };
                        for (0..m) |p| nf.dst_base[p] = fr.dst_base[p] + step.rel_slot;
                        stk[sp] = nf;
                        sp += 1;
                    }
                },
                .fixed_fcn => {
                    if (!self.walk_flat_fcn(schema, fr, nd, &kperm, &stk, &sp)) return false;
                },
            }
        }
        return true;
    }

    fn init_flat_bitsets(
        self: *const PackedSymPlan,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        out_perm: *[]u16,
        out_basis: *[]value.Fp128,
    ) error{OutOfMemory}!bool {
        const m: usize = self.m;
        assert(self.active);
        assert(m >= 2);
        if (self.univ_is_sym.len == 0) return true;
        const bperm = try gpa.alloc(u16, self.univ_is_sym.len * m);
        errdefer gpa.free(bperm);
        const bbasis = try gpa.alloc(value.Fp128, self.univ_is_sym.len);
        errdefer gpa.free(bbasis);
        for (schema.bitset_univs, 0..) |bu, ui| {
            const uo = self.univ_off[ui];
            const n = bu.elems.len;
            if (!match_orbit_bijection(
                self.univ_is_sym[uo..][0..n],
                self.univ_fps[uo * m ..][0 .. n * m],
                m,
                bperm[uo * m ..][0 .. n * m],
            )) {
                gpa.free(bperm);
                gpa.free(bbasis);
                return false;
            }
            for (0..n) |b| {
                const seed: u64 = (@as(u64, ui) << 24) | @as(u64, @intCast(b));
                bbasis[uo + b] = .{
                    .lo = mix64(seed *% 0x9E37_79B9_7F4A_7C15 ^ 0x4249_5453_4554_0001),
                    .hi = mix64_b(seed *% 0x517C_C1B7_2722_0A95 ^ 0x4249_5453_4554_0002),
                };
            }
        }
        out_perm.* = bperm;
        out_basis.* = bbasis;
        return true;
    }

    fn build_flat_soa(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        ts: usize,
        sperm: []const u16,
        bperm: []const u16,
        bbasis: []const value.Fp128,
    ) error{OutOfMemory}!void {
        const m: usize = self.m;
        const m_pad: usize = (m + 3) & ~@as(usize, 3);
        assert(m >= 2 and m_pad <= max_small_group);
        assert(sperm.len == ts * m);
        const slo = try gpa.alloc(u64, ts * m_pad);
        errdefer gpa.free(slo);
        const shi = try gpa.alloc(u64, ts * m_pad);
        errdefer gpa.free(shi);
        @memset(slo, 0);
        @memset(shi, 0);
        for (0..ts) |si| {
            for (0..m) |p| {
                const b = self.slot_basis[sperm[si * m + p]];
                slo[si * m_pad + p] = b.lo;
                shi[si * m_pad + p] = b.hi;
            }
        }
        const nb = self.univ_is_sym.len;
        const blo: []u64 = if (nb > 0) try gpa.alloc(u64, nb * m_pad) else &.{};
        errdefer if (blo.len > 0) gpa.free(blo);
        const bhi: []u64 = if (nb > 0) try gpa.alloc(u64, nb * m_pad) else &.{};
        errdefer if (bhi.len > 0) gpa.free(bhi);
        if (nb > 0) {
            @memset(blo, 0);
            @memset(bhi, 0);
            for (schema.bitset_univs, 0..) |bu, ui| {
                const uo = self.univ_off[ui];
                for (0..bu.elems.len) |bi| {
                    const idx = uo + bi;
                    for (0..m) |p| {
                        const term = bbasis[uo + bperm[idx * m + p]];
                        blo[idx * m_pad + p] = term.lo;
                        bhi[idx * m_pad + p] = term.hi;
                    }
                }
            }
        }
        self.m_pad = @intCast(m_pad);
        self.slot_perm_lo = slo;
        self.slot_perm_hi = shi;
        self.bit_perm_lo = blo;
        self.bit_perm_hi = bhi;
    }

    fn free_flat_soa(self: *PackedSymPlan, gpa: std.mem.Allocator) void {
        assert(!self.flat_active);
        assert(self.slot_perm_lo.len == self.slot_perm_hi.len);
        if (self.slot_perm_lo.len > 0) gpa.free(self.slot_perm_lo);
        if (self.slot_perm_hi.len > 0) gpa.free(self.slot_perm_hi);
        if (self.bit_perm_lo.len > 0) gpa.free(self.bit_perm_lo);
        if (self.bit_perm_hi.len > 0) gpa.free(self.bit_perm_hi);
        self.slot_perm_lo = &.{};
        self.slot_perm_hi = &.{};
        self.bit_perm_lo = &.{};
        self.bit_perm_hi = &.{};
    }

    fn build_slot_orbits(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        ts: usize,
        sperm: []const u16,
    ) error{OutOfMemory}!void {
        const m: usize = self.m;
        const m_pad: usize = self.m_pad;
        assert(m >= 2);
        assert(m_pad == pad_group_m(m));
        assert(ts > 0 and ts <= packed_row.max_flat_slots);
        assert(sperm.len == ts * m);
        var basis_list: std.ArrayList(value.Fp128) = .empty;
        errdefer basis_list.deinit(gpa);
        const orb_idx = try gpa.alloc(u8, ts * m_pad);
        errdefer gpa.free(orb_idx);
        @memset(orb_idx, 0);
        for (0..ts) |si| {
            if (self.slot_fixed[si]) {
                self.slot_orb_k[si] = 1;
                continue;
            }
            var uniq: [max_slot_orb]u16 = undefined;
            var k: usize = 0;
            var overflow = false;
            for (0..m) |p| {
                const dst = sperm[si * m + p];
                var found: usize = k;
                for (0..k) |j| {
                    if (uniq[j] == dst) {
                        found = j;
                        break;
                    }
                }
                if (found == k) {
                    if (k >= max_slot_orb) {
                        overflow = true;
                        break;
                    }
                    uniq[k] = dst;
                    k += 1;
                }
                orb_idx[si * m_pad + p] = @intCast(found);
            }
            if (overflow) {
                self.slot_orb_k[si] = 0;
            } else {
                assert(k >= 2);
                assert(k <= max_slot_orb);
                self.slot_orb_k[si] = @intCast(k);
                self.slot_orb_off[si] = @intCast(basis_list.items.len);
                for (0..k) |j| try basis_list.append(gpa, self.slot_basis[uniq[j]]);
            }
        }
        self.slot_orb_basis = try basis_list.toOwnedSlice(gpa);
        self.slot_orb_idx = orb_idx;
    }

    fn init_flat_perm(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
    ) error{OutOfMemory}!void {
        const m: usize = self.m;
        const ts: usize = schema.total_slots;
        assert(self.active and m >= 2 and ts > 0);
        assert(ts <= packed_row.max_flat_slots);
        assert(m <= max_small_group);
        const sperm = try gpa.alloc(u16, ts * m);
        defer gpa.free(sperm);
        @memset(sperm, 0xFFFF);
        var raw_ui: [packed_row.max_flat_slots]u8 = @splat(0);
        var raw_word: [packed_row.max_flat_slots]u8 = @splat(0);
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            if (!self.walk_flat_var(schema, vi, sperm, &raw_ui, &raw_word)) return;
        }
        var seen: [packed_row.max_flat_slots]u8 = undefined;
        for (0..m) |p| {
            @memset(seen[0..ts], 0);
            for (0..ts) |si| {
                const d = sperm[si * m + p];
                if (d >= ts or seen[d] != 0) return;
                seen[d] = 1;
            }
        }
        var bperm: []u16 = &.{};
        defer if (bperm.len > 0) gpa.free(bperm);
        var bbasis: []value.Fp128 = &.{};
        defer if (bbasis.len > 0) gpa.free(bbasis);
        if (!try self.init_flat_bitsets(gpa, schema, &bperm, &bbasis)) return;
        for (0..ts) |si| {
            var fixed = true;
            for (0..m) |p| if (sperm[si * m + p] != si) {
                fixed = false;
                break;
            };
            self.slot_fixed[si] = fixed;
            self.slot_basis[si] = .{
                .lo = mix64(@as(u64, @intCast(si)) *% 0x9E37_79B9_7F4A_7C15 ^ 0x534C_4F54_0001),
                .hi = mix64_b(@as(u64, @intCast(si)) *% 0x517C_C1B7_2722_0A95 ^ 0x534C_4F54_0002),
            };
        }
        try self.build_flat_soa(gpa, schema, ts, sperm, bperm, bbasis);
        errdefer self.free_flat_soa(gpa);
        try self.build_slot_orbits(gpa, ts, sperm);
        self.raw_slot_ui = raw_ui;
        self.raw_slot_word = raw_word;
        self.flat_active = true;
    }

    fn append_orb_entry(
        gpa: std.mem.Allocator,
        dsym: *const DirectSym,
        orb: OrbRes,
        m: usize,
        is_sym_list: *std.ArrayList(bool),
        fp_list: *std.ArrayList(value.Fp128),
    ) error{OutOfMemory}!void {
        assert(m >= 2);
        assert(m <= max_small_group);
        assert(fp_list.items.len == is_sym_list.items.len * m);
        try is_sym_list.append(gpa, orb.is_sym);
        const base = fp_list.items.len;
        try ensure_len_uninit(gpa, fp_list, base + m);
        if (!orb.is_sym) {
            fp_list.items[base] = orb.const_fp;
        } else {
            for (0..m) |p| fp_list.items[base + p] = dsym.orb_res_fp(orb, p);
        }
    }

    inline fn append_compact_leaf_header(
        gpa: std.mem.Allocator,
        orb: OrbRes,
        orbs: *std.ArrayList(OrbRes),
    ) error{OutOfMemory}!bool {
        if (!orb.is_sym) {
            try orbs.append(gpa, .{ .is_sym = false, .const_fp = orb.const_fp, .fp_off = 0 });
            return true;
        }
        if ((orb.fp_off & orbit_sym_tag) != 0) {
            try orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = orb.fp_off });
            return true;
        }
        return false;
    }

    fn append_compact_leaf(
        gpa: std.mem.Allocator,
        dsym: *const DirectSym,
        orb: OrbRes,
        m: usize,
        orbs: *std.ArrayList(OrbRes),
        sym_fps: *std.ArrayList(value.Fp128),
    ) error{OutOfMemory}!void {
        assert(m >= 2);
        assert(m <= max_small_group);
        assert(sym_fps.items.len % m == 0);
        if (try append_compact_leaf_header(gpa, orb, orbs)) return;
        const off: u32 = @intCast(sym_fps.items.len);
        try ensure_len_uninit(gpa, sym_fps, @as(usize, off) + m);
        for (0..m) |p| sym_fps.items[@as(usize, off) + p] = dsym.orb_res_fp(orb, p);
        try orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }

    fn append_compact_leaf_flat(
        gpa: std.mem.Allocator,
        dsym: *const DirectSym,
        orb: OrbRes,
        m: usize,
        m_pad: usize,
        orbs: *std.ArrayList(OrbRes),
        pm_lo: *std.ArrayList(u64),
        pm_hi: *std.ArrayList(u64),
    ) error{OutOfMemory}!void {
        assert(m >= 2 and m <= max_small_group);
        assert(m_pad == pad_group_m(m));
        assert(pm_lo.items.len == pm_hi.items.len);
        assert(pm_lo.items.len % m_pad == 0);
        if (try append_compact_leaf_header(gpa, orb, orbs)) return;
        const off: u32 = @intCast(pm_lo.items.len);
        try ensure_len_uninit(gpa, pm_lo, @as(usize, off) + m_pad);
        errdefer value.truncate_list(pm_lo, off);
        try ensure_len_uninit(gpa, pm_hi, @as(usize, off) + m_pad);
        errdefer value.truncate_list(pm_hi, off);
        const dlo = pm_lo.items[off..][0..m_pad];
        const dhi = pm_hi.items[off..][0..m_pad];
        for (0..m) |p| {
            const pm = DirectSym.flat_premix(dsym.orb_res_fp(orb, p));
            dlo[p] = pm.lo;
            dhi[p] = pm.hi;
        }
        @memset(dlo[m..m_pad], 0);
        @memset(dhi[m..m_pad], 0);
        try orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }

    fn sync_global_leaves(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        leaves: *const packed_row.PackedLeafPool,
        dsym: *DirectSym,
        pool: *value.ValuePool,
    ) value.Error!bool {
        assert(self.active);
        assert(self.m >= 2);
        const target = leaves.count();
        assert(self.synced_leaves <= target);
        if (self.synced_leaves == target) return true;
        try dsym.ensure_orbit_cache(gpa);
        const m: usize = self.m;
        try self.leaf_orbs.ensureTotalCapacity(gpa, target);
        var lid = self.synced_leaves;
        while (lid < target) : (lid += 1) {
            const vid = leaves.val_of(lid);
            const orb = (try dsym.orb_eval_value(gpa, pool, vid)) orelse return false;
            if (self.flat_active) {
                try append_compact_leaf_flat(
                    gpa,
                    dsym,
                    orb,
                    m,
                    self.m_pad,
                    &self.leaf_orbs,
                    &self.leaf_pm_lo,
                    &self.leaf_pm_hi,
                );
            } else {
                try append_compact_leaf(gpa, dsym, orb, m, &self.leaf_orbs, &self.leaf_sym_fps);
            }
            self.synced_leaves = lid + 1;
        }
        return true;
    }

    inline fn copy_orbit_leaf(
        gpa: std.mem.Allocator,
        o: OrbRes,
        flat_mode: bool,
        m: usize,
        dst_orbs: *std.ArrayList(OrbRes),
        dst_fps: *std.ArrayList(value.Fp128),
        src_fps: []const value.Fp128,
        dst_lo: *std.ArrayList(u64),
        dst_hi: *std.ArrayList(u64),
        src_lo: []const u64,
        src_hi: []const u64,
    ) error{OutOfMemory}!void {
        if (!o.is_sym or (o.fp_off & orbit_sym_tag) != 0) {
            try dst_orbs.append(gpa, o);
            return;
        }
        if (flat_mode) {
            const mp = pad_group_m(m);
            const off: u32 = @intCast(dst_lo.items.len);
            try dst_lo.appendSlice(gpa, src_lo[o.fp_off..][0..mp]);
            errdefer value.truncate_list(dst_lo, off);
            try dst_hi.appendSlice(gpa, src_hi[o.fp_off..][0..mp]);
            errdefer value.truncate_list(dst_hi, off);
            try dst_orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
            return;
        }
        const off: u32 = @intCast(dst_fps.items.len);
        try dst_fps.appendSlice(gpa, src_fps[o.fp_off..][0..m]);
        try dst_orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }

    fn copy_from_worker(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        lsym: *const WorkerLocalSym,
        li: usize,
    ) error{OutOfMemory}!void {
        assert(self.active);
        assert(self.m >= 2);
        assert(li < lsym.orbs.items.len);
        assert(self.synced_leaves == self.leaf_orbs.items.len);
        assert(!self.flat_active or lsym.flat_mode);
        try copy_orbit_leaf(
            gpa,
            lsym.orbs.items[li],
            self.flat_active,
            self.m,
            &self.leaf_orbs,
            &self.leaf_sym_fps,
            lsym.sym_fps.items,
            &self.leaf_pm_lo,
            &self.leaf_pm_hi,
            lsym.pm_lo.items,
            lsym.pm_hi.items,
        );
        self.synced_leaves += 1;
    }
};

/// Per-worker orbit cache strictly parallel to `WorkerLeafBuf.vals` and `ephem_live_vals`.
const WorkerLocalSym = struct {
    flat_mode: bool = false,
    orbs: std.ArrayList(OrbRes) = .empty,
    sym_fps: std.ArrayList(value.Fp128) = .empty,
    pm_lo: std.ArrayList(u64) = .empty,
    pm_hi: std.ArrayList(u64) = .empty,
    ephem_orbs: std.ArrayList(OrbRes) = .empty,
    ephem_sym_fps: std.ArrayList(value.Fp128) = .empty,
    ephem_pm_lo: std.ArrayList(u64) = .empty,
    ephem_pm_hi: std.ArrayList(u64) = .empty,

    fn deinit(self: *WorkerLocalSym, gpa: std.mem.Allocator) void {
        assert(self.orbs.items.len <= packed_row.max_local_leaves);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        mem_util.deinit_fields(self, gpa);
        self.* = .{};
    }

    fn reset(self: *WorkerLocalSym) void {
        assert(self.orbs.items.len <= packed_row.max_local_leaves);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        value.truncate_list(&self.orbs, 0);
        value.truncate_list(&self.sym_fps, 0);
        value.truncate_list(&self.pm_lo, 0);
        value.truncate_list(&self.pm_hi, 0);
        self.clear_ephem();
    }

    fn clear_ephem(self: *WorkerLocalSym) void {
        assert(self.ephem_orbs.items.len <= self.ephem_orbs.capacity);
        assert(self.ephem_pm_lo.items.len == self.ephem_pm_hi.items.len);
        value.truncate_list(&self.ephem_orbs, 0);
        value.truncate_list(&self.ephem_sym_fps, 0);
        value.truncate_list(&self.ephem_pm_lo, 0);
        value.truncate_list(&self.ephem_pm_hi, 0);
    }

    /// Appends the orbit of `vid` to the persistent (`ephem == false`) or ephemeral lane.
    fn append_orbit(
        self: *WorkerLocalSym,
        comptime ephem: bool,
        gpa: std.mem.Allocator,
        dsym: *DirectSym,
        pool: *value.ValuePool,
        vid: ValueId,
    ) value.Error!bool {
        const lane = if (ephem) &self.ephem_orbs else &self.orbs;
        const lo = if (ephem) &self.ephem_pm_lo else &self.pm_lo;
        const hi = if (ephem) &self.ephem_pm_hi else &self.pm_hi;
        const fps = if (ephem) &self.ephem_sym_fps else &self.sym_fps;
        assert(dsym.small_m >= 2);
        assert(vid != none);
        assert(lo.items.len == hi.items.len);
        try dsym.ensure_orbit_cache(gpa);
        const orb = (try dsym.orb_eval_value(gpa, pool, vid)) orelse return false;
        if (self.flat_mode) {
            const pad = pad_group_m(dsym.small_m);
            const m = dsym.small_m;
            try PackedSymPlan.append_compact_leaf_flat(gpa, dsym, orb, m, pad, lane, lo, hi);
        } else {
            try PackedSymPlan.append_compact_leaf(gpa, dsym, orb, dsym.small_m, lane, fps);
        }
        return true;
    }

    fn promote_ephem(
        self: *WorkerLocalSym,
        gpa: std.mem.Allocator,
        ei: usize,
        m: usize,
    ) error{OutOfMemory}!void {
        assert(ei < self.ephem_orbs.items.len);
        assert(m >= 2);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        return PackedSymPlan.copy_orbit_leaf(
            gpa,
            self.ephem_orbs.items[ei],
            self.flat_mode,
            m,
            &self.orbs,
            &self.sym_fps,
            self.ephem_sym_fps.items,
            &self.pm_lo,
            &self.pm_hi,
            self.ephem_pm_lo.items,
            self.ephem_pm_hi.items,
        );
    }
};

const OrbitSlot = struct {
    vid: ValueId = none,
    epoch: u64 = 0,
    is_sym: bool = false,
    const_fp: value.Fp128 = .zero,
};

const OrbFrame = struct {
    orig_id: ValueId,
    norm_id: ValueId,
    tag: value.Tag,
    child_count: u32,
    res_base: u32,
    fp_base: u32,
    expanded: bool = false,
};

const OrbRes = struct {
    is_sym: bool,
    const_fp: value.Fp128,
    fp_off: u32,
};

inline fn ensure_len_uninit(
    gpa: std.mem.Allocator,
    list: anytype,
    n: usize,
) BfsError!void {
    assert(n <= std.math.maxInt(u32));
    assert(list.items.len <= list.capacity);
    if (builtin.mode == .debug) {
        try list.resize(gpa, n);
        return;
    }
    if (n > list.capacity) try list.ensureTotalCapacity(gpa, n);
    list.items.len = n;
}

/// Stabilizer-chain branch-and-bound canonicalizer for direct products of full symmetric groups
/// `Sym(B_0) x ... x Sym(B_{m-1})` with `|G| >= 2`. Strictly iterative (zero runtime recursion).
pub const DirectSym = struct {
    const term_cache_size: usize = 512;
    const term_cache_mask: usize = term_cache_size - 1;

    const TermCacheKey = struct {
        lid: packed_row.LeafId = packed_row.leaf_none,
        si: u16 = 0,
        epoch: u16 = 0,
    };

    block_count: u8 = 0,
    block_off: [max_sym_blocks]u8 = @splat(0),
    block_len: [max_sym_blocks]u8 = @splat(0),
    elem_count: u8 = 0,
    elem_strs: [max_sym_elems]intern.StrId = @splat(invalid),
    elem_block: [max_sym_elems]u8 = @splat(0),
    elem_local: [max_sym_elems]u8 = @splat(0),
    elem_fps: [max_sym_elems]value.Fp128 = @splat(value.Fp128.zero),
    small_m: u8 = 0,
    small_elem_fps: [max_small_elems][max_small_group]value.Fp128 = undefined,
    small_elem_img: [max_small_elems][max_small_group]u8 = undefined,
    small_elem_pm_lo: [max_small_elems][max_small_group]u64 = undefined,
    small_elem_pm_hi: [max_small_elems][max_small_group]u64 = undefined,
    model_lut: std.ArrayList(u8) = .empty,
    cells: [max_sym_elems]SymCell = undefined,
    cell_count: u8 = 0,
    undo: std.ArrayList(SymUndo) = .empty,
    frames: std.ArrayList(SymFrame) = .empty,
    memo: value.EpochMap(ValueId, ValueId) = .empty,
    scan_work: std.ArrayList(ValueId) = .empty,
    last_win_fwd: [max_sym_elems]u8 = @splat(0),
    has_last_win: bool = false,
    flat_nodes: std.ArrayList(FlatNode) = .empty,
    flat_children: std.ArrayList(u32) = .empty,
    flat_meta: std.ArrayList(u32) = .empty,
    flat_roots: std.ArrayList(u32) = .empty,
    build_stack: std.ArrayList(BuildFrame) = .empty,
    build_out: std.ArrayList(u32) = .empty,
    build_has_sym: std.ArrayList(bool) = .empty,
    node_h: std.ArrayList(u64) = .empty,
    node_ctx: std.ArrayList(u64) = .empty,
    fp_buf: std.ArrayList(value.Fp128) = .empty,
    moving_flags: std.ArrayList(u8) = .empty,
    moving_idx: std.ArrayList(u32) = .empty,
    moving_roots: std.ArrayList(u32) = .empty,
    sig_lo_buf: [max_sym_elems]u64 = @splat(0),
    sig_hi_buf: [max_sym_elems]u64 = @splat(0),
    color_buf: [max_sym_elems]u16 = @splat(0),
    new_color_buf: [max_sym_elems]u16 = @splat(0),
    order_buf: [max_sym_elems]u8 = @splat(0),
    fwd_buf: [max_sym_elems]u8 = @splat(0),
    perm_cells_buf: [max_perm_cells]PermCell = undefined,
    orbit_level_epoch: u64 = 1,
    orbit_parent_sid: u32 = no_parent,
    orbit_parent_level: u64 = 0,
    orbit_parent_acc: [max_small_group]value.Fp128 = @splat(value.Fp128.zero),
    orbit_work_acc: [max_small_group]value.Fp128 = @splat(value.Fp128.zero),
    orbit_parent_flat: FlatAcc = .{},
    orbit_work_flat: FlatAcc = .{},
    orbit_parent_min_fp: value.Fp128 = .zero,
    orbit_parent_slots: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    orbit_parent_slots_len: u16 = 0,
    orbit_parent_vars: std.ArrayList(value.Fp128) = .empty,
    orbit_parent_vids: std.ArrayList(ValueId) = .empty,
    orbit_slots: []OrbitSlot = &.{},
    orbit_fps: []value.Fp128 = &.{},
    term_cache_keys: []TermCacheKey = &.{},
    term_cache_lo: []u64 = &.{},
    term_cache_hi: []u64 = &.{},
    term_cache_m_pad: u8 = 0,
    term_local_epoch: u16 = 1,
    orb_stack: std.ArrayList(OrbFrame) = .empty,
    orb_res: std.ArrayList(OrbRes) = .empty,
    orb_fp_stk: std.ArrayList(value.Fp128) = .empty,
    packed_orb_res: std.ArrayList(PackedOrbRes) = .empty,
    packed_orb_fps: std.ArrayList(value.Fp128) = .empty,

    pub fn active(self: *const DirectSym) bool {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        return self.block_count > 0;
    }

    inline fn lookup_sym(self: *const DirectSym, s: intern.StrId) ?u8 {
        assert(self.elem_count <= max_sym_elems);
        assert(self.block_count <= max_sym_blocks);
        if (s >= self.model_lut.items.len) return null;
        const idx = self.model_lut.items[s];
        return if (idx == 0xFF) null else idx;
    }

    inline fn lookup_ref(self: *const DirectSym, s: intern.StrId) ?SymElemRef {
        assert(self.elem_count <= max_sym_elems);
        assert(self.block_count <= max_sym_blocks);
        const idx = self.lookup_sym(s) orelse return null;
        return .{ .block = self.elem_block[idx], .idx = self.elem_local[idx] };
    }

    fn clone_config(src: *const DirectSym, gpa: std.mem.Allocator) BfsError!DirectSym {
        assert(src.block_count <= max_sym_blocks);
        assert(src.elem_count <= max_sym_elems);
        var out: DirectSym = .{
            .block_count = src.block_count,
            .block_off = src.block_off,
            .block_len = src.block_len,
            .elem_count = src.elem_count,
            .elem_strs = src.elem_strs,
            .elem_block = src.elem_block,
            .elem_local = src.elem_local,
            .elem_fps = src.elem_fps,
            .small_m = src.small_m,
            .small_elem_fps = src.small_elem_fps,
            .small_elem_img = src.small_elem_img,
            .small_elem_pm_lo = src.small_elem_pm_lo,
            .small_elem_pm_hi = src.small_elem_pm_hi,
        };
        errdefer out.deinit(gpa);
        try out.model_lut.appendSlice(gpa, src.model_lut.items);
        return out;
    }

    pub fn deinit(self: *DirectSym, gpa: std.mem.Allocator) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.memo.deinit(gpa);
        mem_util.deinit_fields(self, gpa);
        if (self.orbit_slots.len > 0) gpa.free(self.orbit_slots);
        if (self.orbit_fps.len > 0) gpa.free(self.orbit_fps);
        if (self.term_cache_keys.len > 0) gpa.free(self.term_cache_keys);
        if (self.term_cache_lo.len > 0) gpa.free(self.term_cache_lo);
        if (self.term_cache_hi.len > 0) gpa.free(self.term_cache_hi);
        self.* = .{};
    }

    fn begin_level(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.orbit_parent_sid = no_parent;
        self.orbit_parent_slots_len = 0;
        value.truncate_list(&self.orbit_parent_vids, 0);
        self.orbit_level_epoch +%= 1;
        if (self.orbit_level_epoch == 0) {
            self.orbit_level_epoch = 1;
            if (self.orbit_slots.len > 0) @memset(self.orbit_slots, .{});
        }
        self.term_local_epoch +%= 1;
        if (self.term_local_epoch == 0) {
            self.term_local_epoch = 1;
            if (self.term_cache_keys.len > 0) @memset(self.term_cache_keys, .{});
        }
    }

    fn reset(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.block_count = 0;
        self.elem_count = 0;
        self.small_m = 0;
        self.cell_count = 0;
        self.has_last_win = false;
        self.orbit_parent_sid = no_parent;
        self.orbit_parent_slots_len = 0;
        value.truncate_list(&self.orbit_parent_vids, 0);
        self.orbit_level_epoch = 1;
        self.term_local_epoch = 1;
        if (self.orbit_slots.len > 0) @memset(self.orbit_slots, .{});
        if (self.term_cache_keys.len > 0) @memset(self.term_cache_keys, .{});
        self.model_lut.clearRetainingCapacity();
        self.undo.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        self.memo.clear();
        self.scan_work.clearRetainingCapacity();
        self.clear_flat_bufs();
    }

    fn clear_flat_bufs(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        value.truncate_list(&self.flat_nodes, 0);
        value.truncate_list(&self.flat_children, 0);
        value.truncate_list(&self.flat_meta, 0);
        value.truncate_list(&self.flat_roots, 0);
        value.truncate_list(&self.build_stack, 0);
        value.truncate_list(&self.build_out, 0);
        value.truncate_list(&self.build_has_sym, 0);
    }

    fn rebuild_small_group(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        var order: u64 = 1;
        for (0..self.block_count) |b| order = order *| sat_factorial(self.block_len[b]);
        if (order < 2 or order > max_small_group or self.elem_count > max_small_elems) {
            self.small_m = 0;
            return;
        }
        self.small_m = @intCast(order);
        const m_pad = pad_group_m(@intCast(order));
        var p: u32 = 0;
        while (p < order) : (p += 1) {
            var rem = p;
            var fwd: [max_sym_elems]u8 = @splat(0);
            for (0..self.block_count) |b| {
                const off = self.block_off[b];
                const len = self.block_len[b];
                const fac: u32 = @intCast(sat_factorial(len));
                var src: [5]u8 = undefined;
                for (0..len) |j| src[j] = @intCast(off + j);
                apply_cell_perm(len, rem % fac, src[0..len], 0, &fwd);
                rem /= fac;
            }
            for (0..self.elem_count) |e| {
                const target = self.block_off[self.elem_block[e]] + fwd[e];
                const fp = self.elem_fps[target];
                const pm = flat_premix(fp);
                self.small_elem_fps[e][p] = fp;
                self.small_elem_img[e][p] = fwd[e];
                self.small_elem_pm_lo[e][p] = pm.lo;
                self.small_elem_pm_hi[e][p] = pm.hi;
            }
        }
        for (0..self.elem_count) |e| {
            for (@intCast(order)..m_pad) |q| {
                self.small_elem_img[e][q] = 0;
                self.small_elem_pm_lo[e][q] = 0;
                self.small_elem_pm_hi[e][q] = 0;
            }
        }
    }

    fn add_block(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        strs: []const intern.StrId,
    ) BfsError!void {
        assert(strs.len >= 2);
        assert(strs.len <= max_sym_elems);
        assert(self.block_count < max_sym_blocks);
        const b = self.block_count;
        const off = self.elem_count;
        assert(@as(usize, off) + strs.len <= max_sym_elems);
        self.block_off[b] = off;
        self.block_len[b] = @intCast(strs.len);
        const max_s = strs[strs.len - 1];
        if (@as(usize, max_s) + 1 > self.model_lut.items.len) {
            const old = self.model_lut.items.len;
            try self.model_lut.resize(gpa, @as(usize, max_s) + 1);
            @memset(self.model_lut.items[old..], 0xFF);
        }
        for (strs, 0..) |s, i| {
            assert(i == 0 or strs[i - 1] < s);
            const idx: u8 = @intCast(off + i);
            self.elem_strs[idx] = s;
            self.elem_block[idx] = b;
            self.elem_local[idx] = @intCast(i);
            const ef = mix128(.{
                .lo = 0x5359_4D45_4C45_4D00 ^ @as(u64, idx),
                .hi = (@as(u64, s) *% 0x9E37_79B9_7F4A_7C15) | 1,
            });
            self.elem_fps[idx] = .{ .lo = ef.lo | 1, .hi = ef.hi | 1 };
            self.model_lut.items[s] = idx;
        }
        self.elem_count += @intCast(strs.len);
        self.block_count += 1;
        self.rebuild_small_group();
    }

    fn find_cell(self: *const DirectSym, block: u8, u: u8) u8 {
        assert(block < self.block_count);
        assert(u < self.block_len[block]);
        const bit = @as(u64, 1) << @intCast(u);
        for (self.cells[0..self.cell_count], 0..) |c, ci| {
            if (c.block == block and (c.src & bit) != 0) return @intCast(ci);
        }
        unreachable;
    }

    fn split_singleton(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        ci: u8,
        u: u8,
        t: u8,
    ) BfsError!void {
        assert(ci < self.cell_count);
        const prev = self.cells[ci];
        const ubit = @as(u64, 1) << @intCast(u);
        const tbit = @as(u64, 1) << @intCast(t);
        assert((prev.src & ubit) != 0);
        assert((prev.dst & tbit) != 0);
        if (prev.src == ubit) return;
        assert(self.cell_count < max_sym_elems);
        try self.undo.append(gpa, .{ .ci = ci, .prev = prev });
        self.cells[ci] = .{ .block = prev.block, .src = ubit, .dst = tbit };
        self.cells[self.cell_count] = .{
            .block = prev.block,
            .src = prev.src ^ ubit,
            .dst = prev.dst ^ tbit,
        };
        self.cell_count += 1;
    }

    fn restore(self: *DirectSym, undo_base: u32, cell_count_base: u8) void {
        assert(undo_base <= self.undo.items.len);
        assert(cell_count_base <= self.cell_count);
        while (self.undo.items.len > undo_base) {
            const e = self.undo.pop().?;
            self.cells[e.ci] = e.prev;
        }
        self.cell_count = cell_count_base;
    }

    fn fill_completion(self: *const DirectSym, fwd: *[max_sym_elems]u8) void {
        assert(self.block_count > 0);
        assert(self.cell_count <= self.elem_count);
        for (self.cells[0..self.cell_count]) |c| {
            assert(@popCount(c.src) == @popCount(c.dst));
            const off = self.block_off[c.block];
            var sm = c.src;
            var dm = c.dst;
            while (sm != 0) {
                const u: u8 = @intCast(@ctz(sm));
                const t: u8 = @intCast(@ctz(dm));
                fwd[off + u] = t;
                sm &= sm - 1;
                dm &= dm - 1;
            }
        }
    }

    fn permuted_fwd(
        self: *const DirectSym,
        pool: *value.ValuePool,
        id: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!?ValueId {
        assert(id != none);
        assert(self.block_count > 0);
        return switch (pool.tag(id)) {
            .bool_v, .int_v, .str_v, .interval => id,
            .model_v => blk: {
                const ref = self.lookup_ref(pool.str_of(id)) orelse break :blk id;
                const off = self.block_off[ref.block];
                const t = fwd[off + ref.idx];
                if (t == ref.idx) break :blk id;
                break :blk try pool.mk_model(self.elem_strs[off + t]);
            },
            else => self.memo.get(id),
        };
    }

    pub fn permute_fwd(
        self: *DirectSym,
        checker: anytype,
        root: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!ValueId {
        assert(root != none);
        assert(self.block_count > 0);
        const pool = &checker.env.pool;
        self.memo.clear();
        if (try self.permuted_fwd(pool, root, fwd)) |hit| return hit;
        assert(checker.perm_work.items.len == 0);
        try checker.perm_work.append(checker.gpa, .{ .id = root });
        defer value.truncate_list(&checker.perm_work, 0);
        while (checker.perm_work.items.len > 0) {
            const top = checker.perm_work.items.len - 1;
            const fr = checker.perm_work.items[top];
            if (!fr.expanded) {
                if (try self.permuted_fwd(pool, fr.id, fwd) != null) {
                    value.truncate_list(&checker.perm_work, top);
                    continue;
                }
                const src = if (pool.is_fcn_like(fr.id)) fr.id else try pool.elems(fr.id);
                checker.perm_work.items[top].src = src;
                checker.perm_work.items[top].expanded = true;
                if (try self.permute_fwd_push(checker, src, fwd)) continue;
            }
            const cur = checker.perm_work.items[top];
            const img = try self.permute_fwd_build(checker, cur.src, fwd);
            try self.memo.put(checker.gpa, cur.id, img);
            value.truncate_list(&checker.perm_work, top);
        }
        return (try self.permuted_fwd(pool, root, fwd)).?;
    }

    inline fn fwd_lookup(
        self: *const DirectSym,
        pool: *value.ValuePool,
        id: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!?ValueId {
        return self.permuted_fwd(pool, id, fwd);
    }

    fn permute_fwd_push(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!bool {
        return SharedEval.permute_push_kids(checker, src, self, fwd, fwd_lookup);
    }

    fn permute_fwd_build(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!ValueId {
        assert(self.block_count > 0);
        return SharedEval.permute_build_with(checker, src, self, fwd, false, fwd_lookup);
    }

    fn norm_value(pool: *value.ValuePool, id: ValueId) value.Error!ValueId {
        assert(id != none);
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval, .model_v, .tuple, .record, .fcn => id,
            .set_enum => if (e.b == 0) id else pool.elems(id),
            else => pool.elems(id),
        };
    }

    fn scan_sym(
        self: *DirectSym,
        checker: anytype,
        roots: []const ValueId,
        saw_sym: *bool,
        need_branch: bool,
    ) value.Error!?SymBranch {
        assert(self.block_count > 0);
        assert(self.scan_work.items.len == 0);
        const pool = &checker.env.pool;
        try self.scan_work.appendSlice(checker.gpa, roots);
        defer self.scan_work.clearRetainingCapacity();
        var best: ?SymBranch = null;
        var best_sz: u32 = std.math.maxInt(u32);
        while (self.scan_work.pop()) |id0| {
            const id = try norm_value(pool, id0);
            const e = pool.get(id);
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => {
                    const ref = self.lookup_ref(e.a) orelse continue;
                    saw_sym.* = true;
                    if (!need_branch) return null;
                    const ci = self.find_cell(ref.block, ref.idx);
                    const sz = @popCount(self.cells[ci].src);
                    if (sz > 1 and sz < best_sz) {
                        best = .{ .ci = ci, .u = ref.idx };
                        best_sz = sz;
                        if (best_sz == 2) return best;
                    }
                },
                .tuple, .set_enum, .record, .fcn => {
                    const kids = StoredValue.kid_count(e);
                    const first = if (e.tag == .record) e.n else 0;
                    for (first..kids) |k| {
                        try self.scan_work.append(checker.gpa, pool.kid(id, @intCast(k)));
                    }
                },
                else => unreachable,
            }
        }
        return best;
    }

    fn refine_set_fast3(
        self: *DirectSym,
        checker: anytype,
        s: ValueId,
        saw_sym: *bool,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(s);
        assert(e.tag == .set_enum);
        assert(e.b == 0);
        assert(self.block_count > 0);
        var hit_mask: [max_sym_blocks]u64 = @splat(0);
        var any_hit = false;
        for (0..e.n) |i| {
            const elem = pool.kid(s, @intCast(i));
            switch (pool.tag(elem)) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => if (self.lookup_ref(pool.str_of(elem))) |ref| {
                    hit_mask[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                    any_hit = true;
                    saw_sym.* = true;
                },
                else => return false,
            }
        }
        if (!any_hit) return true;
        const orig_count = self.cell_count;
        for (0..orig_count) |ci| {
            const prev = self.cells[ci];
            const hit = prev.src & hit_mask[prev.block];
            if (hit == 0 or hit == prev.src) continue;
            assert(self.cell_count < max_sym_elems);
            try self.undo.append(checker.gpa, .{ .ci = @intCast(ci), .prev = prev });
            const low = low_bits(prev.dst, @popCount(hit));
            self.cells[ci] = .{ .block = prev.block, .src = hit, .dst = low };
            self.cells[self.cell_count] = .{
                .block = prev.block,
                .src = prev.src ^ hit,
                .dst = prev.dst ^ low,
            };
            self.cell_count += 1;
        }
        return true;
    }

    fn refine_block_by_values(
        self: *DirectSym,
        checker: anytype,
        block: u8,
        val_of: *const [max_sym_elems]ValueId,
    ) value.Error!void {
        assert(block < self.block_count);
        const pool = &checker.env.pool;
        const off = self.block_off[block];
        const orig_count = self.cell_count;
        for (0..orig_count) |ci| {
            const prev = self.cells[ci];
            if (prev.block != block or @popCount(prev.src) <= 1) continue;
            var elems: [max_sym_elems]u8 = undefined;
            var r: usize = 0;
            var sm = prev.src;
            while (sm != 0) : (sm &= sm - 1) {
                elems[r] = @intCast(@ctz(sm));
                r += 1;
            }
            assert(r >= 2);
            var i: usize = 1;
            while (i < r) : (i += 1) {
                const cur = elems[i];
                var j = i;
                while (j > 0 and try pool.value_cmp(
                    val_of[off + elems[j - 1]],
                    val_of[off + cur],
                ) == .gt) : (j -= 1) {
                    elems[j] = elems[j - 1];
                }
                elems[j] = cur;
            }
            if (try pool.value_cmp(val_of[off + elems[0]], val_of[off + elems[r - 1]]) == .eq) {
                continue;
            }
            try self.split_cell_runs(checker, @intCast(ci), prev, elems[0..r], off, val_of);
        }
    }

    fn split_cell_runs(
        self: *DirectSym,
        checker: anytype,
        ci: u8,
        prev: SymCell,
        elems: []const u8,
        off: u8,
        val_of: *const [max_sym_elems]ValueId,
    ) value.Error!void {
        assert(elems.len >= 2);
        assert(ci < self.cell_count);
        const pool = &checker.env.pool;
        try self.undo.append(checker.gpa, .{ .ci = ci, .prev = prev });
        var rem_dst = prev.dst;
        var pos: usize = 0;
        var first = true;
        while (pos < elems.len) {
            const rep = val_of[off + elems[pos]];
            var run_src: u64 = @as(u64, 1) << @intCast(elems[pos]);
            var run_len: u32 = 1;
            pos += 1;
            while (pos < elems.len and
                try pool.value_cmp(val_of[off + elems[pos]], rep) == .eq) : (pos += 1)
            {
                run_src |= @as(u64, 1) << @intCast(elems[pos]);
                run_len += 1;
            }
            const sub_dst = low_bits(rem_dst, run_len);
            rem_dst ^= sub_dst;
            const cell: SymCell = .{ .block = prev.block, .src = run_src, .dst = sub_dst };
            if (first) {
                self.cells[ci] = cell;
                first = false;
            } else {
                assert(self.cell_count < max_sym_elems);
                self.cells[self.cell_count] = cell;
                self.cell_count += 1;
            }
        }
        assert(rem_dst == 0);
    }

    fn try_refine_fcn_fast4(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        saw_sym: *bool,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn);
        assert(self.block_count > 0);
        var seen: [max_sym_blocks]u64 = @splat(0);
        var val_of: [max_sym_elems]ValueId = @splat(none);
        var any_block = false;
        for (0..e.n) |i| {
            const key = pool.kid(f, @intCast(i));
            const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
            if (pool.tag(key) == .model_v) {
                if (self.lookup_ref(pool.str_of(key))) |ref| {
                    seen[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                    val_of[self.block_off[ref.block] + ref.idx] = val;
                    any_block = true;
                    continue;
                }
            }
            var k_sym = false;
            _ = try self.scan_sym(checker, &.{key}, &k_sym, false);
            if (k_sym) return false;
        }
        if (!any_block) return false;
        for (0..self.block_count) |b| {
            if (seen[b] != 0 and seen[b] != block_full_mask(self.block_len[b])) return false;
        }
        for (0..e.n) |i| {
            var v_sym = false;
            const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
            _ = try self.scan_sym(checker, &.{val}, &v_sym, false);
            if (v_sym) return false;
        }
        saw_sym.* = true;
        for (0..self.block_count) |b| {
            if (seen[b] != 0) try self.refine_block_by_values(checker, @intCast(b), &val_of);
        }
        return true;
    }

    fn refine_fcn_step(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        walk: *[64]ValueId,
        wp: *usize,
        saw_sym: *bool,
    ) value.Error!?SymBranch {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn);
        assert(e.n > 0);
        assert(wp.* <= walk.len);
        var dom_sym = false;
        var dom_hit: ?SymBranch = null;
        var best_sz: u32 = std.math.maxInt(u32);
        for (0..e.n) |i| {
            if (try self.scan_sym(checker, &.{pool.kid(f, @intCast(i))}, &dom_sym, true)) |h| {
                const sz = @popCount(self.cells[h.ci].src);
                if (sz < best_sz) {
                    dom_hit = h;
                    best_sz = sz;
                }
            }
        }
        if (dom_sym) saw_sym.* = true;
        if (dom_hit) |dh| {
            if (try self.try_refine_fcn_fast4(checker, f, saw_sym)) return null;
            return dh;
        }
        return self.push_fixed_dom_fcn_vals(checker, f, dom_sym, walk, wp, saw_sym);
    }

    fn push_fixed_dom_fcn_vals(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        dom_sym: bool,
        walk: *[64]ValueId,
        wp: *usize,
        saw_sym: *bool,
    ) value.Error!?SymBranch {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn);
        assert(e.n > 0);
        assert(wp.* <= walk.len);
        if (e.n > 32 or wp.* + e.n > walk.len) {
            return self.scan_sym(checker, &.{f}, saw_sym, true);
        }
        var order: [32]u32 = undefined;
        for (0..e.n) |i| order[i] = @intCast(i);
        if (dom_sym) {
            var fwd: [max_sym_elems]u8 = @splat(0);
            self.fill_completion(&fwd);
            var imgs: [32]ValueId = undefined;
            for (0..e.n) |i| {
                imgs[i] = try self.permute_fwd(checker, pool.kid(f, @intCast(i)), &fwd);
            }
            var i: usize = 1;
            while (i < e.n) : (i += 1) {
                const cur = order[i];
                var j = i;
                while (j > 0 and
                    try pool.value_cmp(imgs[order[j - 1]], imgs[cur]) == .gt) : (j -= 1)
                {
                    order[j] = order[j - 1];
                }
                order[j] = cur;
            }
        }
        var k: usize = e.n;
        while (k > 0) {
            k -= 1;
            walk[wp.*] = pool.kid(f, e.n + order[k]);
            wp.* += 1;
        }
        return null;
    }

    fn refine_value(self: *DirectSym, checker: anytype, root: ValueId) value.Error!RefineResult {
        assert(root != none);
        assert(self.block_count > 0);
        const pool = &checker.env.pool;
        var walk: [64]ValueId = undefined;
        var wp: usize = 1;
        walk[0] = root;
        var saw_sym = false;
        while (wp > 0) {
            wp -= 1;
            const v = try norm_value(pool, walk[wp]);
            const e = pool.get(v);
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => if (self.lookup_ref(e.a)) |ref| {
                    saw_sym = true;
                    const ci = self.find_cell(ref.block, ref.idx);
                    if (@popCount(self.cells[ci].src) > 1) {
                        const t: u8 = @intCast(@ctz(self.cells[ci].dst));
                        try self.split_singleton(checker.gpa, ci, ref.idx, t);
                    }
                },
                .tuple, .record => {
                    if (wp + e.n <= walk.len) {
                        const base_k = if (e.tag == .record) e.n else 0;
                        var k: usize = e.n;
                        while (k > 0) {
                            k -= 1;
                            walk[wp] = pool.kid(v, base_k + @as(u32, @intCast(k)));
                            wp += 1;
                        }
                    } else if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                .set_enum => {
                    if (e.n == 0) continue;
                    if (e.n == 1 and wp < walk.len) {
                        walk[wp] = pool.kid(v, 0);
                        wp += 1;
                        continue;
                    }
                    if (try self.refine_set_fast3(checker, v, &saw_sym)) continue;
                    if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                .fcn => {
                    if (e.n == 0) continue;
                    if (try self.refine_fcn_step(checker, v, &walk, &wp, &saw_sym)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                else => unreachable,
            }
        }
        return if (saw_sym) .resolved else .invariant;
    }

    fn seed_from_last_win(
        self: *DirectSym,
        checker: anytype,
        base: []const ValueId,
    ) value.Error!void {
        assert(base.len == checker.n);
        assert(self.has_last_win);
        const order = checker.perm_order.items;
        const pool = &checker.env.pool;
        for (order, 0..) |slot, k| {
            const img = try self.permute_fwd(checker, base[slot], &self.last_win_fwd);
            checker.perm_candidate.items[slot] = img;
            const best = checker.perm_best.items[slot];
            if (img == best and pool.get(img).deep) continue;
            const cmp = try pool.value_cmp(img, best);
            if (cmp == .gt) return;
            if (cmp == .lt) {
                for (order[k + 1 ..]) |rem| {
                    checker.perm_candidate.items[rem] = try self.permute_fwd(
                        checker,
                        base[rem],
                        &self.last_win_fwd,
                    );
                }
                std.mem.swap(std.ArrayList(ValueId), &checker.perm_best, &checker.perm_candidate);
                return;
            }
        }
    }

    pub fn canonicalize(
        self: *DirectSym,
        checker: anytype,
        base: []const ValueId,
    ) value.Error![]const ValueId {
        assert(base.len == checker.n);
        assert(self.block_count > 0);
        try checker.perm_best.resize(checker.gpa, base.len);
        @memcpy(checker.perm_best.items, base);
        try checker.perm_candidate.resize(checker.gpa, base.len);
        try checker.perm_order.resize(checker.gpa, base.len);
        for (checker.perm_order.items, 0..) |*slot, i| slot.* = @intCast(i);
        checker.canonical_order(base);
        if (self.has_last_win) try self.seed_from_last_win(checker, base);
        for (0..self.block_count) |b| {
            const full = block_full_mask(self.block_len[b]);
            self.cells[b] = .{ .block = @intCast(b), .src = full, .dst = full };
        }
        self.cell_count = self.block_count;
        self.undo.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        try self.frames.append(checker.gpa, .{
            .k = 0,
            .rel = .eq,
            .branch_ci = 0xFF,
            .branch_u = 0,
            .rem_dst = 0,
            .undo_base = 0,
            .cell_count_base = self.cell_count,
            .child_undo_base = 0,
            .child_cell_count = self.cell_count,
        });
        while (self.frames.items.len > 0) try self.step_search(checker, base);
        return checker.perm_best.items;
    }

    fn step_search(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
        assert(self.frames.items.len > 0);
        assert(base.len == checker.n);
        const top = &self.frames.items[self.frames.items.len - 1];
        if (top.branch_ci != 0xFF) {
            self.restore(top.child_undo_base, top.child_cell_count);
            if (top.rem_dst == 0) {
                self.restore(top.undo_base, top.cell_count_base);
                _ = self.frames.pop();
                return;
            }
            const t: u8 = @intCast(@ctz(top.rem_dst));
            top.rem_dst &= top.rem_dst - 1;
            const k = top.k;
            const rel = top.rel;
            try self.split_singleton(checker.gpa, top.branch_ci, top.branch_u, t);
            try self.frames.append(checker.gpa, .{
                .k = k,
                .rel = rel,
                .branch_ci = 0xFF,
                .branch_u = 0,
                .rem_dst = 0,
                .undo_base = @intCast(self.undo.items.len),
                .cell_count_base = self.cell_count,
                .child_undo_base = @intCast(self.undo.items.len),
                .child_cell_count = self.cell_count,
            });
            return;
        }
        if (top.k == base.len) {
            if (top.rel == .lt) {
                @memcpy(checker.perm_best.items, checker.perm_candidate.items);
                self.fill_completion(&self.last_win_fwd);
                self.has_last_win = true;
                for (self.frames.items) |*fr| fr.rel = .eq;
            }
            self.restore(top.undo_base, top.cell_count_base);
            _ = self.frames.pop();
            return;
        }
        try self.step_slot(checker, base);
    }

    fn step_slot(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        const slot = checker.perm_order.items[top.k];
        assert(slot < base.len);
        const v = base[slot];
        const ref_res = try self.refine_value(checker, v);
        switch (ref_res) {
            .need_branch => |br| {
                top.branch_ci = br.ci;
                top.branch_u = br.u;
                top.rem_dst = self.cells[br.ci].dst;
                top.child_undo_base = @intCast(self.undo.items.len);
                top.child_cell_count = self.cell_count;
                return;
            },
            .invariant, .resolved => {},
        }
        const img = if (ref_res == .invariant) v else blk: {
            var fwd: [max_sym_elems]u8 = @splat(0);
            self.fill_completion(&fwd);
            break :blk try self.permute_fwd(checker, v, &fwd);
        };
        if (top.rel == .eq) {
            const best = checker.perm_best.items[slot];
            if (!(img == best and checker.env.pool.get(img).deep)) {
                const cmp = try checker.env.pool.value_cmp(img, best);
                if (cmp == .gt) {
                    self.restore(top.undo_base, top.cell_count_base);
                    _ = self.frames.pop();
                    return;
                }
                if (cmp == .lt) top.rel = .lt;
            }
        }
        checker.perm_candidate.items[slot] = img;
        top.k += 1;
    }

    fn emit_flat_node(self: *DirectSym, gpa: std.mem.Allocator, node: FlatNode) BfsError!u32 {
        assert(self.flat_nodes.items.len <= max_flat_nodes);
        assert(self.block_count > 0);
        const idx: u32 = @intCast(self.flat_nodes.items.len);
        try self.flat_nodes.append(gpa, node);
        return idx;
    }

    fn flatten_leaf(
        self: *DirectSym,
        checker: anytype,
        id: ValueId,
        used_mask: *u64,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(id);
        assert(self.block_count > 0);
        if (e.tag == .model_v) {
            if (self.lookup_sym(e.a)) |idx| {
                assert(idx < self.elem_count);
                used_mask.* |= @as(u64, 1) << @intCast(idx);
                const nid = try self.emit_flat_node(checker.gpa, .{
                    .kind = .sym_elem,
                    .elem_idx = idx,
                });
                try self.build_out.append(checker.gpa, nid);
                try self.build_has_sym.append(checker.gpa, true);
                return true;
            }
        }
        const nid = try self.emit_flat_node(checker.gpa, .{
            .kind = .const_val,
            .fp = try Checker.fingerprint_value(pool, id),
        });
        try self.build_out.append(checker.gpa, nid);
        try self.build_has_sym.append(checker.gpa, false);
        return true;
    }

    fn flatten_push_children(self: *DirectSym, checker: anytype, id: ValueId) BfsError!void {
        const pool = &checker.env.pool;
        const e = pool.get(id);
        const child_count: u32 = if (e.tag == .fcn) e.n * 2 else e.n;
        const start: u32 = if (e.tag == .record) e.n else 0;
        assert(child_count > 0);
        assert(child_count <= StoredValue.kid_count(e) - start);
        const top = &self.build_stack.items[self.build_stack.items.len - 1];
        top.id = id;
        top.expanded = true;
        top.node_base = @intCast(self.flat_nodes.items.len);
        top.child_base = @intCast(self.flat_children.items.len);
        top.meta_base = @intCast(self.flat_meta.items.len);
        top.out_base = @intCast(self.build_out.items.len);
        top.child_count = child_count;
        const kids = pool.kids_slice(id)[start .. start + child_count];
        try self.build_stack.ensureUnusedCapacity(checker.gpa, kids.len);
        var k: usize = kids.len;
        while (k > 0) {
            k -= 1;
            self.build_stack.appendAssumeCapacity(.{ .id = kids[k] });
        }
    }

    fn flatten_pop_compound(self: *DirectSym, checker: anytype, fr: BuildFrame) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(fr.id);
        assert(self.build_out.items.len == fr.out_base + fr.child_count);
        assert(self.build_has_sym.items.len == fr.out_base + fr.child_count);
        var any_sym = false;
        for (self.build_has_sym.items[fr.out_base..]) |hs| if (hs) {
            any_sym = true;
            break;
        };
        if (!any_sym) {
            value.truncate_list(&self.flat_nodes, fr.node_base);
            value.truncate_list(&self.flat_children, fr.child_base);
            value.truncate_list(&self.flat_meta, fr.meta_base);
            const nid = try self.emit_flat_node(checker.gpa, .{
                .kind = .const_val,
                .fp = try Checker.fingerprint_value(pool, fr.id),
            });
            value.truncate_list(&self.build_out, fr.out_base);
            value.truncate_list(&self.build_has_sym, fr.out_base);
            try self.build_out.append(checker.gpa, nid);
            try self.build_has_sym.append(checker.gpa, false);
            return self.flat_nodes.items.len <= max_flat_nodes;
        }
        const cstart: u32 = @intCast(self.flat_children.items.len);
        try self.flat_children.appendSlice(checker.gpa, self.build_out.items[fr.out_base..]);
        const mstart: u32 = @intCast(self.flat_meta.items.len);
        if (e.tag == .record) {
            try self.flat_meta.appendSlice(checker.gpa, pool.kids_slice(fr.id)[0..e.n]);
        }
        const kind: FlatKind = switch (e.tag) {
            .tuple => .tuple,
            .record => .record,
            .set_enum => .set_enum,
            .fcn => .fcn,
            else => unreachable,
        };
        const nid = try self.emit_flat_node(checker.gpa, .{
            .kind = kind,
            .child_start = cstart,
            .child_len = fr.child_count,
            .meta_start = mstart,
        });
        value.truncate_list(&self.build_out, fr.out_base);
        value.truncate_list(&self.build_has_sym, fr.out_base);
        try self.build_out.append(checker.gpa, nid);
        try self.build_has_sym.append(checker.gpa, true);
        return self.flat_nodes.items.len <= max_flat_nodes;
    }

    fn flatten_value(
        self: *DirectSym,
        checker: anytype,
        root_id: ValueId,
        used_mask: *u64,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        assert(root_id != none);
        assert(self.block_count > 0);
        try self.build_stack.append(checker.gpa, .{ .id = root_id });
        while (self.build_stack.items.len > 0) {
            const fr = self.build_stack.items[self.build_stack.items.len - 1];
            if (fr.expanded) {
                _ = self.build_stack.pop();
                if (!(try self.flatten_pop_compound(checker, fr))) return false;
                continue;
            }
            const e0 = pool.get(fr.id);
            if (e0.tag == .bool_v or e0.tag == .int_v or e0.tag == .str_v or
                e0.tag == .model_v or e0.tag == .interval)
            {
                _ = self.build_stack.pop();
                _ = try self.flatten_leaf(checker, fr.id, used_mask);
                if (self.flat_nodes.items.len > max_flat_nodes) return false;
                continue;
            }
            if (e0.tag == .undef or e0.tag == .lazy_fcn or e0.tag == .filter_set or !e0.fin) {
                return false;
            }
            const id = if (e0.tag == .tuple or e0.tag == .record or e0.tag == .fcn or
                (e0.tag == .set_enum and e0.b == 0))
                fr.id
            else blk: {
                if (value.ValuePool.is_set_tag(e0.tag) and e0.tag != .set_enum and
                    pool.known_size(fr.id) > @as(i64, @intCast(max_flat_nodes)))
                {
                    return false;
                }
                break :blk try pool.elems(fr.id);
            };
            const e = pool.get(id);
            if (e.n == 0) {
                _ = self.build_stack.pop();
                _ = try self.flatten_leaf(checker, id, used_mask);
                if (self.flat_nodes.items.len > max_flat_nodes) return false;
                continue;
            }
            const cc: usize = if (e.tag == .fcn) e.n * 2 else e.n;
            if (self.flat_nodes.items.len + cc + 1 > max_flat_nodes) return false;
            try self.flatten_push_children(checker, id);
        }
        assert(self.build_out.items.len == 1);
        return true;
    }

    fn flatten_row(self: *DirectSym, checker: anytype, r: []const ValueId) value.Error!?u64 {
        assert(r.len == checker.n);
        assert(self.block_count > 0);
        self.clear_flat_bufs();
        var used_mask: u64 = 0;
        for (r) |root_id| {
            value.truncate_list(&self.build_stack, 0);
            value.truncate_list(&self.build_out, 0);
            value.truncate_list(&self.build_has_sym, 0);
            if (!(try self.flatten_value(checker, root_id, &used_mask))) return null;
            try self.flat_roots.append(checker.gpa, self.build_out.items[0]);
        }
        assert(self.flat_roots.items.len == r.len);
        return used_mask;
    }

    fn refine_bottom_up(
        self: *DirectSym,
        color: *const [max_sym_elems]u16,
        first_round: bool,
    ) void {
        const nodes = self.flat_nodes.items;
        const nh = self.node_h.items;
        const chs = self.flat_children.items;
        const fds = self.flat_meta.items;
        assert(nh.len == nodes.len);
        assert(nodes.len > 0);
        for (nodes, 0..) |nd, i| {
            if (!first_round and nd.kind == .const_val) continue;
            nh[i] = switch (nd.kind) {
                .const_val => mix64(nd.fp.lo ^ std.math.rotl(u64, nd.fp.hi, 17)),
                .sym_elem => mix64(0x5359_4D00 ^ @as(u64, color[nd.elem_idx])),
                .tuple => blk: {
                    var h = mix64(0x5455_5000 ^ nd.child_len);
                    for (chs[nd.child_start .. nd.child_start + nd.child_len], 0..) |c, k| {
                        h = mix64(h ^ nh[c] ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15));
                    }
                    break :blk h;
                },
                .record => blk: {
                    var h = mix64(0x5245_4300 ^ nd.child_len);
                    const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
                    const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
                    for (rc, rf) |c, fd| {
                        h = mix64(h ^ nh[c] ^ (@as(u64, fd) *% 0x9E37_79B9_7F4A_7C15));
                    }
                    break :blk h;
                },
                .set_enum => blk: {
                    var sum: u64 = 0;
                    var xacc: u64 = 0;
                    for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                        const m = mix64(nh[c] ^ 0x5345_5400);
                        sum +%= m;
                        xacc ^= m;
                    }
                    break :blk mix64(sum ^ std.math.rotl(u64, xacc, 19) ^ nd.child_len);
                },
                .fcn => blk: {
                    const half = nd.child_len / 2;
                    const ks = chs[nd.child_start .. nd.child_start + half];
                    const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
                    var sum: u64 = 0;
                    var xacc: u64 = 0;
                    for (ks, vs) |kc, vc| {
                        const p = mix64(nh[kc] ^ std.math.rotl(u64, nh[vc], 23) ^ 0x4643_4E00);
                        sum +%= p;
                        xacc ^= p;
                    }
                    break :blk mix64(sum ^ std.math.rotl(u64, xacc, 29) ^ half);
                },
            };
        }
    }

    fn refine_top_down(
        self: *DirectSym,
        sig_lo: *[max_sym_elems]u64,
        sig_hi: *[max_sym_elems]u64,
    ) void {
        const nodes = self.flat_nodes.items;
        const nh = self.node_h.items;
        const ctxs = self.node_ctx.items;
        const chs = self.flat_children.items;
        const fds = self.flat_meta.items;
        assert(ctxs.len == nodes.len);
        assert(self.elem_count <= max_sym_elems);
        @memset(sig_lo[0..self.elem_count], 0);
        @memset(sig_hi[0..self.elem_count], 0);
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            ctxs[root_idx] = mix64(0x5641_5200 ^ @as(u64, v_idx));
        }
        var rev: usize = nodes.len;
        while (rev > 0) {
            rev -= 1;
            const nd = nodes[rev];
            const pctx = ctxs[rev];
            switch (nd.kind) {
                .const_val => {},
                .sym_elem => {
                    sig_lo[nd.elem_idx] +%= mix64(pctx ^ 0xA1A1_A1A1_A1A1_A1A1);
                    sig_hi[nd.elem_idx] ^= mix64_b(pctx ^ 0xB2B2_B2B2_B2B2_B2B2);
                },
                .tuple => {
                    for (chs[nd.child_start .. nd.child_start + nd.child_len], 0..) |c, k| {
                        const km = @as(u64, k) *% 0x9E37_79B9_7F4A_7C15;
                        ctxs[c] = mix64(pctx ^ mix64(0x5455_5001 ^ km ^ nh[rev]));
                    }
                },
                .record => {
                    const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
                    const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
                    for (rc, rf) |c, fd| {
                        const fm = @as(u64, fd) *% 0x9E37_79B9_7F4A_7C15;
                        ctxs[c] = mix64(pctx ^ mix64(0x5245_4301 ^ fm ^ nh[rev]));
                    }
                },
                .set_enum => {
                    const sc = mix64(0x5345_5401 ^ nh[rev]);
                    for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                        ctxs[c] = mix64(pctx ^ sc);
                    }
                },
                .fcn => {
                    const half = nd.child_len / 2;
                    const ks = chs[nd.child_start .. nd.child_start + half];
                    const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
                    for (ks, vs) |kc, vc| {
                        ctxs[kc] = mix64(
                            pctx ^ mix64(0x464B_0001 ^ nh[vc] ^ std.math.rotl(u64, nh[rev], 13)),
                        );
                        ctxs[vc] = mix64(
                            pctx ^ mix64(0x4656_0002 ^ nh[kc] ^ std.math.rotl(u64, nh[rev], 29)),
                        );
                    }
                },
            }
        }
    }

    fn elem_key_less(
        a: u8,
        b: u8,
        used_mask: u64,
        color: *const [max_sym_elems]u16,
        sig_lo: *const [max_sym_elems]u64,
        sig_hi: *const [max_sym_elems]u64,
    ) bool {
        assert(a < max_sym_elems);
        assert(b < max_sym_elems);
        assert(a != b);
        const ua = (used_mask >> @intCast(a)) & 1;
        const ub = (used_mask >> @intCast(b)) & 1;
        if (ua != ub) return ua > ub;
        if (color[a] != color[b]) return color[a] < color[b];
        if (sig_lo[a] != sig_lo[b]) return sig_lo[a] < sig_lo[b];
        return sig_hi[a] < sig_hi[b];
    }

    fn same_elem_key(
        a: u8,
        b: u8,
        used_mask: u64,
        color: *const [max_sym_elems]u16,
        sig_lo: *const [max_sym_elems]u64,
        sig_hi: *const [max_sym_elems]u64,
    ) bool {
        assert(a < max_sym_elems);
        assert(b < max_sym_elems);
        assert(a != b);
        const ua = (used_mask >> @intCast(a)) & 1;
        const ub = (used_mask >> @intCast(b)) & 1;
        return ua == ub and color[a] == color[b] and
            sig_lo[a] == sig_lo[b] and sig_hi[a] == sig_hi[b];
    }

    fn sort_and_recolor_blocks(
        self: *DirectSym,
        used_mask: u64,
        color: *[max_sym_elems]u16,
        sig_lo: *const [max_sym_elems]u64,
        sig_hi: *const [max_sym_elems]u64,
        order: *[max_sym_elems]u8,
    ) struct { num_colors: u16, has_used_tie: bool } {
        assert(self.block_count > 0);
        assert(self.elem_count <= max_sym_elems);
        const new_color = &self.new_color_buf;
        @memset(new_color[0..self.elem_count], 0);
        var next_c: u16 = 0;
        var has_tie = false;
        for (0..self.block_count) |b| {
            const off = self.block_off[b];
            const len = self.block_len[b];
            for (0..len) |i| order[off + i] = @intCast(off + i);
            var i: usize = 1;
            while (i < len) : (i += 1) {
                const cur = order[off + i];
                var j = i;
                while (j > 0 and elem_key_less(
                    cur,
                    order[off + j - 1],
                    used_mask,
                    color,
                    sig_lo,
                    sig_hi,
                )) : (j -= 1) {
                    order[off + j] = order[off + j - 1];
                }
                order[off + j] = cur;
            }
            for (0..len) |k| {
                const e = order[off + k];
                if (k > 0) {
                    const prev = order[off + k - 1];
                    if (!same_elem_key(prev, e, used_mask, color, sig_lo, sig_hi)) {
                        next_c += 1;
                    } else if (((used_mask >> @intCast(e)) & 1) != 0) {
                        has_tie = true;
                    }
                }
                new_color[e] = next_c;
            }
            next_c += 1;
        }
        @memcpy(color[0..self.elem_count], new_color[0..self.elem_count]);
        assert(next_c >= self.block_count);
        return .{ .num_colors = next_c, .has_used_tie = has_tie };
    }

    fn refine_colors(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        used_mask: u64,
        color: *[max_sym_elems]u16,
        order: *[max_sym_elems]u8,
    ) BfsError!void {
        assert(self.block_count > 0);
        assert(self.elem_count <= max_sym_elems);
        for (0..self.elem_count) |idx| color[idx] = self.elem_block[idx];
        const sig_lo = &self.sig_lo_buf;
        const sig_hi = &self.sig_hi_buf;
        if (used_mask == 0) {
            @memset(sig_lo[0..self.elem_count], 0);
            @memset(sig_hi[0..self.elem_count], 0);
            _ = self.sort_and_recolor_blocks(used_mask, color, sig_lo, sig_hi, order);
            return;
        }
        const n_nodes = self.flat_nodes.items.len;
        assert(n_nodes > 0);
        try ensure_len_uninit(gpa, &self.node_h, n_nodes);
        try ensure_len_uninit(gpa, &self.node_ctx, n_nodes);
        var prev_colors: u16 = self.block_count;
        var round: u8 = 0;
        while (round < 6) : (round += 1) {
            self.refine_bottom_up(color, round == 0);
            self.refine_top_down(sig_lo, sig_hi);
            const res = self.sort_and_recolor_blocks(used_mask, color, sig_lo, sig_hi, order);
            if (!res.has_used_tie) break;
            if (res.num_colors == prev_colors) break;
            prev_colors = res.num_colors;
        }
    }

    fn build_perm_cells(
        self: *const DirectSym,
        used_mask: u64,
        color: *const [max_sym_elems]u16,
        order: *const [max_sym_elems]u8,
        fwd: *[max_sym_elems]u8,
        perm_cells: *[max_perm_cells]PermCell,
        n_perm: *usize,
    ) u32 {
        assert(self.block_count > 0);
        assert(self.elem_count <= max_sym_elems);
        n_perm.* = 0;
        var p_used: u64 = 1;
        for (0..self.block_count) |b| {
            const off = self.block_off[b];
            const len = self.block_len[b];
            var k: usize = 0;
            while (k < len) {
                const start_e = order[off + k];
                if (((used_mask >> @intCast(start_e)) & 1) == 0) break;
                const c = color[start_e];
                var end_k = k + 1;
                while (end_k < len and color[order[off + end_k]] == c and
                    ((used_mask >> @intCast(order[off + end_k])) & 1) != 0) : (end_k += 1)
                {}
                const sz = end_k - k;
                if (sz == 1) {
                    fwd[start_e] = @intCast(k);
                } else {
                    if (sz > 5 or n_perm.* >= max_perm_cells) return 257;
                    p_used = p_used *| sat_factorial(sz);
                    if (p_used > 256) return 257;
                    var pc: PermCell = .{
                        .block = @intCast(b),
                        .len = @intCast(sz),
                        .dst_start = @intCast(k),
                    };
                    for (0..sz) |j| pc.src[j] = order[off + k + j];
                    perm_cells[n_perm.*] = pc;
                    n_perm.* += 1;
                }
                k = end_k;
            }
        }
        assert(p_used >= 1);
        assert(p_used <= 256);
        return @intCast(p_used);
    }

    fn apply_cell_perm(
        sz: u8,
        rank: u32,
        src: []const u8,
        dst_start: u8,
        fwd: *[max_sym_elems]u8,
    ) void {
        assert(sz >= 2);
        assert(sz <= 5);
        assert(src.len == sz);
        var avail: [5]u8 = .{ 0, 1, 2, 3, 4 };
        var rem = rank;
        var rem_len: u32 = sz;
        for (0..sz) |j| {
            const pick = rem % rem_len;
            rem /= rem_len;
            fwd[src[j]] = dst_start + avail[pick];
            var t: u32 = pick;
            while (t + 1 < rem_len) : (t += 1) avail[t] = avail[t + 1];
            rem_len -= 1;
        }
    }

    fn fp_flat_ordered(self: *const DirectSym, nd: FlatNode) value.Fp128 {
        const fps = self.fp_buf.items;
        const chs = self.flat_children.items;
        const fds = self.flat_meta.items;
        assert(nd.kind == .tuple or nd.kind == .record);
        assert(nd.child_start + nd.child_len <= chs.len);
        if (nd.kind == .tuple) {
            var lo = mix64(0x5455_504C_4500_0000 ^ @as(u64, nd.child_len));
            var hi = mix64_b(0x5455_504C_4511_1111 ^ (@as(u64, nd.child_len) << 7));
            for (chs[nd.child_start .. nd.child_start + nd.child_len], 0..) |ch, k| {
                const cf = fps[ch];
                lo = mix64(lo ^ cf.lo ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15));
                hi = mix64_b(hi ^ cf.hi ^ (@as(u64, k) *% 0x517C_C1B7_2722_0A95));
            }
            return .{ .lo = lo | 1, .hi = hi | 1 };
        }
        var lo = mix64(0x5245_434F_5244_0000 ^ @as(u64, nd.child_len));
        var hi = mix64_b(0x5245_434F_5244_1111 ^ (@as(u64, nd.child_len) << 7));
        const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
        const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
        for (rc, rf) |ch, fd| {
            const cf = fps[ch];
            lo = mix64(lo ^ cf.lo ^ (@as(u64, fd) *% 0x9E37_79B9_7F4A_7C15));
            hi = mix64_b(hi ^ cf.hi ^ (@as(u64, fd) *% 0xBF58_476D_1CE4_E5B9));
        }
        return .{ .lo = lo | 1, .hi = hi | 1 };
    }

    pub fn fp_flat_unordered(self: *const DirectSym, nd: FlatNode) value.Fp128 {
        const fps = self.fp_buf.items;
        const chs = self.flat_children.items;
        assert(nd.kind == .set_enum or nd.kind == .fcn);
        assert(nd.child_start + nd.child_len <= chs.len);
        if (nd.kind == .set_enum) {
            var sum128: u128 = 0;
            var x_lo: u64 = 0;
            var x_hi: u64 = 0;
            for (chs[nd.child_start .. nd.child_start + nd.child_len]) |ch| {
                const cf = fps[ch];
                const mlo = mix64(cf.lo ^ 0x5345_5431);
                const mhi = mix64_b(cf.hi ^ 0x5345_5432);
                sum128 +%= (@as(u128, mhi) << 64) | mlo;
                x_lo ^= mlo;
                x_hi ^= mhi;
            }
            const sum_lo: u64 = @truncate(sum128);
            const sum_hi: u64 = @truncate(sum128 >> 64);
            const fin = mix128(.{
                .lo = mix64(sum_lo ^ @as(u64, nd.child_len)) ^ std.math.rotl(u64, x_lo, 19),
                .hi = mix64_b(sum_hi ^ (@as(u64, nd.child_len) << 11)) ^
                    std.math.rotl(u64, x_hi, 31),
            });
            return .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }
        const half = nd.child_len / 2;
        const ks = chs[nd.child_start .. nd.child_start + half];
        const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
        var sum128: u128 = 0;
        var x_lo: u64 = 0;
        var x_hi: u64 = 0;
        for (ks, vs) |kc, vc| {
            const kf = fps[kc];
            const vf = fps[vc];
            const plo = mix64(kf.lo ^ std.math.rotl(u64, vf.lo, 23) ^ 0x4643_4E31);
            const phi = mix64_b(kf.hi ^ std.math.rotl(u64, vf.hi, 37) ^ 0x4643_4E32);
            sum128 +%= (@as(u128, phi) << 64) | plo;
            x_lo ^= plo;
            x_hi ^= phi;
        }
        const sum_lo: u64 = @truncate(sum128);
        const sum_hi: u64 = @truncate(sum128 >> 64);
        const fin = mix128(.{
            .lo = mix64(sum_lo ^ @as(u64, half)) ^ std.math.rotl(u64, x_lo, 29),
            .hi = mix64_b(sum_hi ^ (@as(u64, half) << 13)) ^ std.math.rotl(u64, x_hi, 43),
        });
        return .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
    }

    inline fn eval_flat_node_permuted(
        self: *const DirectSym,
        nd: FlatNode,
        fwd: *const [max_sym_elems]u8,
    ) value.Fp128 {
        return switch (nd.kind) {
            .const_val => nd.fp,
            .sym_elem => blk: {
                const idx = self.block_off[self.elem_block[nd.elem_idx]] + fwd[nd.elem_idx];
                break :blk self.elem_fps[idx];
            },
            .tuple, .record => self.fp_flat_ordered(nd),
            .set_enum, .fcn => self.fp_flat_unordered(nd),
        };
    }

    fn fp_flat_permuted(self: *DirectSym, fwd: *const [max_sym_elems]u8) value.Fp128 {
        const nodes = self.flat_nodes.items;
        const fps = self.fp_buf.items;
        assert(fps.len == nodes.len);
        assert(nodes.len > 0);
        assert(self.flat_roots.items.len > 0);
        for (nodes, 0..) |nd, i| fps[i] = self.eval_flat_node_permuted(nd, fwd);
        var acc: value.Fp128 = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            acc = fp128_add(acc, var_term128(@intCast(v_idx), fps[root_idx]));
        }
        return acc;
    }

    fn build_moving_nodes(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        moving_mask: u64,
    ) BfsError!void {
        const nodes = self.flat_nodes.items;
        const chs = self.flat_children.items;
        assert(nodes.len > 0);
        assert(moving_mask != 0);
        try ensure_len_uninit(gpa, &self.moving_flags, nodes.len);
        value.truncate_list(&self.moving_idx, 0);
        value.truncate_list(&self.moving_roots, 0);
        for (nodes, 0..) |nd, i| {
            const mv: u8 = switch (nd.kind) {
                .const_val => 0,
                .sym_elem => blk: {
                    const bit = @as(u64, 1) << @intCast(nd.elem_idx);
                    break :blk @intFromBool((moving_mask & bit) != 0);
                },
                .tuple, .record, .set_enum, .fcn => blk: {
                    var any: u8 = 0;
                    for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                        if (self.moving_flags.items[c] != 0) {
                            any = 1;
                            break;
                        }
                    }
                    break :blk any;
                },
            };
            self.moving_flags.items[i] = mv;
            if (mv != 0) try self.moving_idx.append(gpa, @intCast(i));
        }
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            if (self.moving_flags.items[root_idx] != 0) {
                try self.moving_roots.append(gpa, @intCast(v_idx));
            }
        }
    }

    fn fp_flat_permuted_subset(
        self: *DirectSym,
        fwd: *const [max_sym_elems]u8,
        fixed_acc: value.Fp128,
    ) value.Fp128 {
        const nodes = self.flat_nodes.items;
        const fps = self.fp_buf.items;
        assert(fps.len == nodes.len);
        assert(nodes.len > 0);
        assert(self.flat_roots.items.len > 0);
        for (self.moving_idx.items) |idx| {
            fps[idx] = self.eval_flat_node_permuted(nodes[idx], fwd);
        }
        var acc = fixed_acc;
        for (self.moving_roots.items) |v_idx| {
            const root_idx = self.flat_roots.items[v_idx];
            const term = var_term128(v_idx, fps[root_idx]);
            acc = fp128_add(acc, term);
        }
        return acc;
    }

    fn ensure_orbit_cache(self: *DirectSym, gpa: std.mem.Allocator) BfsError!void {
        assert(self.small_m >= 2);
        assert(self.small_m <= max_small_group);
        assert(self.elem_count <= max_small_elems);
        if (self.orbit_slots.len == orbit_cache_size) return;
        const slots = try gpa.alloc(OrbitSlot, orbit_cache_size);
        errdefer gpa.free(slots);
        @memset(slots, .{});
        const fps = try gpa.alloc(value.Fp128, orbit_cache_size * @as(usize, self.small_m));
        errdefer gpa.free(fps);
        try self.orb_stack.ensureTotalCapacity(gpa, 64);
        try self.orb_res.ensureTotalCapacity(gpa, 128);
        try self.orb_fp_stk.ensureTotalCapacity(gpa, 64 * @as(usize, self.small_m));
        try self.packed_orb_res.ensureTotalCapacity(gpa, 128);
        try self.packed_orb_fps.ensureTotalCapacity(gpa, 64 * @as(usize, self.small_m));
        self.orbit_slots = slots;
        self.orbit_fps = fps;
    }

    inline fn orbit_epoch(self: *const DirectSym, pool: *const value.ValuePool, id: ValueId) u64 {
        assert(id != none);
        assert(self.orbit_level_epoch > 0);
        if (!value.ValuePool.is_scratch(id)) return 1;
        if (pool.curr_entries > 0 and (id & ~value.scratch_bit) < pool.curr_entries) {
            return 2 +% (self.orbit_level_epoch << 1);
        }
        return (@as(u64, 1) << 63) | ((self.orbit_level_epoch << 32) ^ pool.scratch_epoch);
    }

    inline fn orbit_slot_idx(id: ValueId) usize {
        assert(id != none);
        return @as(usize, @truncate((id *% 0x9E37_79B1) >> 20)) & orbit_cache_mask;
    }

    inline fn orb_res_fp(self: *const DirectSym, r: OrbRes, p: usize) value.Fp128 {
        assert(p < self.small_m);
        if (!r.is_sym) return r.const_fp;
        if ((r.fp_off & orbit_sym_tag) != 0) {
            return self.small_elem_fps[r.fp_off & ~orbit_sym_tag][p];
        }
        return self.orb_fp_stk.items[r.fp_off + p];
    }

    fn orb_try_fast(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        id: ValueId,
    ) value.Error!?OrbRes {
        assert(id != none);
        assert(self.small_m >= 2);
        const e = pool.get(id);
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => {
                return .{
                    .is_sym = false,
                    .const_fp = try Checker.fingerprint_value(pool, id),
                    .fp_off = 0,
                };
            },
            .model_v => {
                if (self.lookup_sym(e.a)) |idx| {
                    assert(idx < max_small_elems);
                    return .{ .is_sym = true, .const_fp = .zero, .fp_off = orbit_sym_tag | idx };
                }
                return .{
                    .is_sym = false,
                    .const_fp = try Checker.fingerprint_value(pool, id),
                    .fp_off = 0,
                };
            },
            else => {},
        }
        const sidx = orbit_slot_idx(id);
        const slot = self.orbit_slots[sidx];
        if (slot.vid == id and slot.epoch == self.orbit_epoch(pool, id)) {
            if (!slot.is_sym) {
                return .{ .is_sym = false, .const_fp = slot.const_fp, .fp_off = 0 };
            }
            const m: usize = self.small_m;
            const off: u32 = @intCast(self.orb_fp_stk.items.len);
            try self.orb_fp_stk.appendSlice(gpa, self.orbit_fps[sidx * m ..][0..m]);
            return .{ .is_sym = true, .const_fp = .zero, .fp_off = off };
        }
        return null;
    }

    fn orb_store_cache(
        self: *DirectSym,
        pool: *const value.ValuePool,
        id: ValueId,
        is_sym: bool,
        const_fp: value.Fp128,
        sym_fps: []const value.Fp128,
    ) void {
        assert(id != none);
        assert(self.orbit_slots.len == orbit_cache_size);
        const m: usize = self.small_m;
        const sidx = orbit_slot_idx(id);
        self.orbit_slots[sidx] = .{
            .vid = id,
            .epoch = self.orbit_epoch(pool, id),
            .is_sym = is_sym,
            .const_fp = const_fp,
        };
        if (is_sym) {
            assert(sym_fps.len == m);
            @memcpy(self.orbit_fps[sidx * m ..][0..m], sym_fps);
        }
    }

    inline fn ordered_salts(
        is_tup: bool,
        fnames: []const u32,
        k: usize,
    ) struct { lo: u64, hi: u64 } {
        const key: u64 = if (is_tup) k else fnames[k];
        return .{
            .lo = key *% 0x9E37_79B9_7F4A_7C15,
            .hi = key *% (if (is_tup) @as(u64, 0x517C_C1B7_2722_0A95) else 0xBF58_476D_1CE4_E5B9),
        };
    }

    inline fn ordered_init(is_tup: bool, len: usize) struct { lo: u64, hi: u64 } {
        const base_lo: u64 = if (is_tup) 0x5455_504C_4500_0000 else 0x5245_434F_5244_0000;
        const base_hi: u64 = if (is_tup) 0x5455_504C_4511_1111 else 0x5245_434F_5244_1111;
        return .{
            .lo = mix64(base_lo ^ @as(u64, len)),
            .hi = mix64_b(base_hi ^ (@as(u64, len) << 7)),
        };
    }

    inline fn compute_ordered_orbs(
        self: *const DirectSym,
        comptime is_packed: bool,
        is_tup: bool,
        fnames: []const u32,
        kids: anytype,
        plan: ?*const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2);
        assert(m <= max_small_group);
        var init = ordered_init(is_tup, kids.len);
        var first_sym: usize = 0;
        while (first_sym < kids.len) : (first_sym += 1) {
            const kr = kids[first_sym];
            const is_const = if (is_packed) kr.src == .const_fp else !kr.is_sym;
            if (!is_const) break;
            const s = ordered_salts(is_tup, fnames, first_sym);
            init.lo = mix64(init.lo ^ kr.const_fp.lo ^ s.lo);
            init.hi = mix64_b(init.hi ^ kr.const_fp.hi ^ s.hi);
        }
        var lo: [max_small_group]u64 = undefined;
        var hi: [max_small_group]u64 = undefined;
        @memset(lo[0..m], init.lo);
        @memset(hi[0..m], init.hi);
        for (kids[first_sym..], first_sym..) |kr, k| {
            const s = ordered_salts(is_tup, fnames, k);
            const is_const = if (is_packed) kr.src == .const_fp else !kr.is_sym;
            if (is_const) {
                const clo = kr.const_fp.lo ^ s.lo;
                const chi = kr.const_fp.hi ^ s.hi;
                for (0..m) |p| {
                    lo[p] = mix64(lo[p] ^ clo);
                    hi[p] = mix64_b(hi[p] ^ chi);
                }
            } else if (is_packed) {
                const vp = self.packed_orb_slice(plan.?, lsym, kr);
                for (0..m) |p| {
                    lo[p] = mix64(lo[p] ^ vp[p].lo ^ s.lo);
                    hi[p] = mix64_b(hi[p] ^ vp[p].hi ^ s.hi);
                }
            } else {
                for (0..m) |p| {
                    const cf = self.orb_res_fp(kr, p);
                    lo[p] = mix64(lo[p] ^ cf.lo ^ s.lo);
                    hi[p] = mix64_b(hi[p] ^ cf.hi ^ s.hi);
                }
            }
        }
        for (0..m) |p| out[p] = .{ .lo = lo[p] | 1, .hi = hi[p] | 1 };
    }

    fn orb_compute_ordered(
        self: *const DirectSym,
        pool: *const value.ValuePool,
        fr: OrbFrame,
        kids: []const OrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        assert(fr.tag == .tuple or fr.tag == .record);
        const is_tup = fr.tag == .tuple;
        const fnames = if (is_tup) &.{} else pool.kids_slice(fr.norm_id)[0..kids.len];
        self.compute_ordered_orbs(false, is_tup, fnames, kids, null, null, out);
    }

    const UnorderedOrbAcc = struct {
        sums: [max_small_group]u128 = @splat(0),
        x_lo: [max_small_group]u64 = @splat(0),
        x_hi: [max_small_group]u64 = @splat(0),
        c_sum: u128 = 0,
        c_xlo: u64 = 0,
        c_xhi: u64 = 0,

        inline fn add_const(self: *UnorderedOrbAcc, lo: u64, hi: u64) void {
            self.c_sum +%= (@as(u128, hi) << 64) | lo;
            self.c_xlo ^= lo;
            self.c_xhi ^= hi;
        }

        inline fn add_lane(self: *UnorderedOrbAcc, p: usize, lo: u64, hi: u64) void {
            self.sums[p] +%= (@as(u128, hi) << 64) | lo;
            self.x_lo[p] ^= lo;
            self.x_hi[p] ^= hi;
        }

        inline fn finish_one(
            sum: u128,
            xl: u64,
            xh: u64,
            cnt: u64,
            comptime hi_sh: u6,
            comptime rlo: u6,
            comptime rhi: u6,
        ) value.Fp128 {
            const fin = mix128(.{
                .lo = mix64(@as(u64, @truncate(sum)) ^ cnt) ^ std.math.rotl(u64, xl, rlo),
                .hi = mix64_b(@as(u64, @truncate(sum >> 64)) ^ (cnt << hi_sh)) ^
                    std.math.rotl(u64, xh, rhi),
            });
            return .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }

        inline fn finish_all(
            self: *const UnorderedOrbAcc,
            m: usize,
            cnt: u64,
            comptime hi_sh: u6,
            comptime rlo: u6,
            comptime rhi: u6,
            out: []value.Fp128,
        ) void {
            for (0..m) |p| {
                out[p] = finish_one(
                    self.sums[p] +% self.c_sum,
                    self.x_lo[p] ^ self.c_xlo,
                    self.x_hi[p] ^ self.c_xhi,
                    cnt,
                    hi_sh,
                    rlo,
                    rhi,
                );
            }
        }
    };

    inline fn mix_set_elem(fp: value.Fp128) struct { lo: u64, hi: u64 } {
        return .{ .lo = mix64(fp.lo ^ 0x5345_5431), .hi = mix64_b(fp.hi ^ 0x5345_5432) };
    }

    inline fn mix_fcn_pair(kf: value.Fp128, vf: value.Fp128) struct { lo: u64, hi: u64 } {
        return .{
            .lo = mix64(kf.lo ^ std.math.rotl(u64, vf.lo, 23) ^ 0x4643_4E31),
            .hi = mix64_b(kf.hi ^ std.math.rotl(u64, vf.hi, 37) ^ 0x4643_4E32),
        };
    }

    fn orb_compute_set(
        self: *const DirectSym,
        kids: []const OrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2 and m <= max_small_group);
        assert(kids.len > 0);
        var acc: UnorderedOrbAcc = .{};
        for (kids) |kr| {
            if (!kr.is_sym) {
                const mx = mix_set_elem(kr.const_fp);
                acc.add_const(mx.lo, mx.hi);
            } else if ((kr.fp_off & orbit_sym_tag) != 0) {
                const e = kr.fp_off & ~orbit_sym_tag;
                const b = self.elem_block[e];
                const boff = self.block_off[b];
                const blen = self.block_len[b];
                assert(blen <= 4);
                var mlo_t: [4]u64 = undefined;
                var mhi_t: [4]u64 = undefined;
                var add_t: [4]u128 = undefined;
                for (0..blen) |j| {
                    const mx = mix_set_elem(self.elem_fps[boff + j]);
                    mlo_t[j] = mx.lo;
                    mhi_t[j] = mx.hi;
                    add_t[j] = (@as(u128, mx.hi) << 64) | mx.lo;
                }
                const imgs = &self.small_elem_img[e];
                for (0..m) |p| {
                    const j = imgs[p];
                    acc.sums[p] +%= add_t[j];
                    acc.x_lo[p] ^= mlo_t[j];
                    acc.x_hi[p] ^= mhi_t[j];
                }
            } else {
                const base_fps = self.orb_fp_stk.items[kr.fp_off..][0..m];
                for (0..m) |p| {
                    const mx = mix_set_elem(base_fps[p]);
                    acc.add_lane(p, mx.lo, mx.hi);
                }
            }
        }
        acc.finish_all(m, @as(u64, kids.len), 11, 19, 31, out[0..m]);
    }

    fn orb_compute_fcn(
        self: *const DirectSym,
        kids: []const OrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2 and m <= max_small_group and kids.len >= 2);
        assert((kids.len & 1) == 0);
        var acc: UnorderedOrbAcc = .{};
        const half = kids.len / 2;
        for (kids[0..half], kids[half..kids.len]) |kr, vr| {
            if (!kr.is_sym and !vr.is_sym) {
                const mx = mix_fcn_pair(kr.const_fp, vr.const_fp);
                acc.add_const(mx.lo, mx.hi);
            } else {
                for (0..m) |p| {
                    const mx = mix_fcn_pair(self.orb_res_fp(kr, p), self.orb_res_fp(vr, p));
                    acc.add_lane(p, mx.lo, mx.hi);
                }
            }
        }
        acc.finish_all(m, @as(u64, half), 13, 29, 43, out[0..m]);
    }

    fn orb_pop_compound(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        fr: OrbFrame,
    ) value.Error!void {
        assert(self.orb_res.items.len == fr.res_base + fr.child_count);
        const kids = self.orb_res.items[fr.res_base..];
        var any_sym = false;
        for (kids) |kr| if (kr.is_sym) {
            any_sym = true;
            break;
        };
        if (!any_sym) {
            const fp = try Checker.fingerprint_value(pool, fr.norm_id);
            self.orb_store_cache(pool, fr.orig_id, false, fp, &.{});
            value.truncate_list(&self.orb_res, fr.res_base);
            value.truncate_list(&self.orb_fp_stk, fr.fp_base);
            try self.orb_res.append(gpa, .{ .is_sym = false, .const_fp = fp, .fp_off = 0 });
            return;
        }
        var out: [max_small_group]value.Fp128 = undefined;
        if (fr.tag == .tuple or fr.tag == .record) {
            self.orb_compute_ordered(pool, fr, kids, &out);
        } else if (fr.tag == .set_enum) {
            self.orb_compute_set(kids, &out);
        } else {
            self.orb_compute_fcn(kids, &out);
        }
        const m: usize = self.small_m;
        self.orb_store_cache(pool, fr.orig_id, true, .zero, out[0..m]);
        value.truncate_list(&self.orb_res, fr.res_base);
        value.truncate_list(&self.orb_fp_stk, fr.fp_base);
        const off: u32 = @intCast(self.orb_fp_stk.items.len);
        try self.orb_fp_stk.appendSlice(gpa, out[0..m]);
        try self.orb_res.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }

    fn orb_expand_node(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        orig_id: ValueId,
    ) value.Error!bool {
        assert(self.orb_stack.items.len > 0);
        assert(orig_id != none);
        const e0 = pool.get(orig_id);
        if (e0.tag == .undef or e0.tag == .lazy_fcn or e0.tag == .filter_set or !e0.fin) {
            return false;
        }
        const nid = if (e0.tag == .tuple or e0.tag == .record or e0.tag == .fcn or
            (e0.tag == .set_enum and e0.b == 0))
            orig_id
        else blk: {
            if (value.ValuePool.is_set_tag(e0.tag) and e0.tag != .set_enum and
                pool.known_size(orig_id) > @as(i64, @intCast(max_flat_nodes)))
            {
                return false;
            }
            break :blk try pool.elems(orig_id);
        };
        const e = pool.get(nid);
        if (e.n == 0) {
            _ = self.orb_stack.pop();
            const fp = try Checker.fingerprint_value(pool, nid);
            self.orb_store_cache(pool, orig_id, false, fp, &.{});
            try self.orb_res.append(gpa, .{ .is_sym = false, .const_fp = fp, .fp_off = 0 });
            return true;
        }
        const cc: u32 = if (e.tag == .fcn) e.n * 2 else e.n;
        const start: u32 = if (e.tag == .record) e.n else 0;
        const top = &self.orb_stack.items[self.orb_stack.items.len - 1];
        top.norm_id = nid;
        top.tag = e.tag;
        top.child_count = cc;
        top.res_base = @intCast(self.orb_res.items.len);
        top.fp_base = @intCast(self.orb_fp_stk.items.len);
        top.expanded = true;
        const kids = pool.kids_slice(nid)[start .. start + cc];
        try self.orb_stack.ensureUnusedCapacity(gpa, kids.len);
        var k: usize = kids.len;
        while (k > 0) {
            k -= 1;
            self.orb_stack.appendAssumeCapacity(.{
                .orig_id = kids[k],
                .norm_id = none,
                .tag = .undef,
                .child_count = 0,
                .res_base = 0,
                .fp_base = 0,
            });
        }
        return true;
    }

    fn orb_eval_value(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        root_id: ValueId,
    ) value.Error!?OrbRes {
        assert(root_id != none);
        assert(self.small_m >= 2);
        value.truncate_list(&self.orb_stack, 0);
        value.truncate_list(&self.orb_res, 0);
        value.truncate_list(&self.orb_fp_stk, 0);
        if (try self.orb_try_fast(gpa, pool, root_id)) |fast| return fast;
        try self.orb_stack.append(gpa, .{
            .orig_id = root_id,
            .norm_id = none,
            .tag = .undef,
            .child_count = 0,
            .res_base = 0,
            .fp_base = 0,
        });
        var steps: u32 = 0;
        while (self.orb_stack.items.len > 0) : (steps += 1) {
            if (steps > max_flat_nodes * 4) return null;
            const fr = self.orb_stack.items[self.orb_stack.items.len - 1];
            if (fr.expanded) {
                _ = self.orb_stack.pop();
                try self.orb_pop_compound(gpa, pool, fr);
                continue;
            }
            if (try self.orb_try_fast(gpa, pool, fr.orig_id)) |fast| {
                _ = self.orb_stack.pop();
                try self.orb_res.append(gpa, fast);
                continue;
            }
            if (!(try self.orb_expand_node(gpa, pool, fr.orig_id))) return null;
        }
        assert(self.orb_res.items.len == 1);
        return self.orb_res.items[0];
    }

    inline fn min_orbit_acc(acc: *const [max_small_group]value.Fp128, m: usize) value.Fp128 {
        assert(m >= 2);
        assert(m <= max_small_group);
        assert(acc.len == max_small_group);
        var best = acc[0];
        for (1..m) |p| {
            const cand = acc[p];
            if (cand.hi < best.hi or (cand.hi == best.hi and cand.lo < best.lo)) best = cand;
        }
        return mix128(best);
    }

    pub fn canonical_fp_small(
        self: *DirectSym,
        checker: anytype,
        r: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(r.len == checker.n);
        assert(self.small_m >= 2);
        try self.ensure_orbit_cache(checker.gpa);
        const m: usize = self.small_m;
        var acc: [max_small_group]value.Fp128 = undefined;
        for (0..m) |p| acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        for (r, 0..) |vid, v_idx| {
            const orb = (try self.orb_eval_value(checker.gpa, &checker.env.pool, vid)) orelse {
                return null;
            };
            if (!orb.is_sym) {
                const term = var_term128(@intCast(v_idx), orb.const_fp);
                for (0..m) |p| {
                    acc[p] = fp128_add(acc[p], term);
                }
            } else {
                for (0..m) |p| {
                    const term = var_term128(@intCast(v_idx), self.orb_res_fp(orb, p));
                    acc[p] = fp128_add(acc[p], term);
                }
            }
        }
        return min_orbit_acc(&acc, m);
    }

    fn seed_orbit_parent_var(
        self: *DirectSym,
        checker: anytype,
        vid: ValueId,
        v_idx: usize,
        delta: bool,
    ) value.Error!bool {
        const m: usize = self.small_m;
        assert(m >= 2);
        assert((v_idx + 1) * m <= self.orbit_parent_vars.items.len);
        assert(vid != none);
        const orb = (try self.orb_eval_value(checker.gpa, &checker.env.pool, vid)) orelse {
            self.orbit_parent_sid = no_parent;
            value.truncate_list(&self.orbit_parent_vids, 0);
            return false;
        };
        const dst = self.orbit_parent_vars.items[v_idx * m ..][0..m];
        if (!orb.is_sym) {
            const term = var_term128(@intCast(v_idx), orb.const_fp);
            for (0..m) |p| {
                const prev = if (delta) dst[p] else value.Fp128.zero;
                dst[p] = term;
                self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
            }
        } else {
            for (0..m) |p| {
                const term = var_term128(@intCast(v_idx), self.orb_res_fp(orb, p));
                const prev = if (delta) dst[p] else value.Fp128.zero;
                dst[p] = term;
                self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
            }
        }
        return true;
    }

    fn seed_orbit_parent(
        self: *DirectSym,
        checker: anytype,
        sid: u32,
        s: []const ValueId,
    ) value.Error!bool {
        assert(s.len == checker.n);
        assert(self.small_m >= 2);
        assert(self.small_m <= max_small_group);
        try self.ensure_orbit_cache(checker.gpa);
        const m: usize = self.small_m;
        if (self.orbit_parent_sid != no_parent and
            self.orbit_parent_level == self.orbit_level_epoch and
            self.orbit_parent_vids.items.len == s.len and
            self.orbit_parent_vars.items.len == s.len * m)
        {
            var diff: usize = 0;
            for (s, self.orbit_parent_vids.items) |nv, ov| if (nv != ov) {
                diff += 1;
            };
            if (diff * 2 < s.len) {
                for (s, 0..) |vid, v_idx| {
                    if (self.orbit_parent_vids.items[v_idx] == vid) continue;
                    if (!try self.seed_orbit_parent_var(checker, vid, v_idx, true)) return false;
                    self.orbit_parent_vids.items[v_idx] = vid;
                }
                self.orbit_parent_sid = sid;
                return true;
            }
        }
        try ensure_len_uninit(checker.gpa, &self.orbit_parent_vars, s.len * m);
        try ensure_len_uninit(checker.gpa, &self.orbit_parent_vids, s.len);
        for (0..m) |p| {
            self.orbit_parent_acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        }
        for (s, 0..) |vid, v_idx| {
            if (!try self.seed_orbit_parent_var(checker, vid, v_idx, false)) return false;
            self.orbit_parent_vids.items[v_idx] = vid;
        }
        self.orbit_parent_sid = sid;
        self.orbit_parent_level = self.orbit_level_epoch;
        return true;
    }

    pub fn canonical_fp_small_delta(
        self: *DirectSym,
        checker: anytype,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(s.len == checker.n and t.len == checker.n);
        assert(self.small_m >= 2);
        const m: usize = self.small_m;
        if (self.orbit_parent_sid != sid or self.orbit_parent_level != self.orbit_level_epoch or
            self.orbit_parent_vars.items.len != s.len * m)
        {
            if (!(try self.seed_orbit_parent(checker, sid, s))) return null;
        }
        var acc: [max_small_group]value.Fp128 = undefined;
        @memcpy(acc[0..m], self.orbit_parent_acc[0..m]);
        for (s, t, 0..) |sv, tv, v_idx| {
            if (sv == tv) continue;
            const orb = (try self.orb_eval_value(checker.gpa, &checker.env.pool, tv)) orelse {
                return null;
            };
            const old = self.orbit_parent_vars.items[v_idx * m ..][0..m];
            if (!orb.is_sym) {
                const nt = var_term128(@intCast(v_idx), orb.const_fp);
                for (0..m) |p| {
                    acc[p] = fp128_delta(acc[p], old[p], nt);
                }
            } else {
                for (0..m) |p| {
                    const nt = var_term128(@intCast(v_idx), self.orb_res_fp(orb, p));
                    acc[p] = fp128_delta(acc[p], old[p], nt);
                }
            }
        }
        return min_orbit_acc(&acc, m);
    }

    inline fn packed_orb_slice(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        r: PackedOrbRes,
    ) [*]const value.Fp128 {
        assert(r.src != .const_fp);
        assert(self.small_m >= 2);
        assert(self.small_m == plan.m);
        return switch (r.src) {
            .sym_elem => &self.small_elem_fps[r.off],
            .global_leaf => plan.leaf_sym_fps.items.ptr + r.off,
            .local_leaf => if (lsym) |ls| ls.sym_fps.items.ptr + r.off else unreachable,
            .ephem_leaf => if (lsym) |ls| ls.ephem_sym_fps.items.ptr + r.off else unreachable,
            .tmp_stk => self.packed_orb_fps.items.ptr + r.off,
            .const_fp => unreachable,
        };
    }

    inline fn packed_leaf_orb(
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        lid: packed_row.LeafId,
    ) PackedOrbRes {
        assert(plan.active);
        assert(lid != packed_row.leaf_none);
        if ((lid & packed_row.local_leaf_bit) != 0) {
            const ls = lsym orelse unreachable;
            const li: usize = lid & packed_row.leaf_idx_mask;
            const is_ephem = (lid & packed_row.ephem_leaf_bit) != 0;
            const o = if (is_ephem) ls.ephem_orbs.items[li] else ls.orbs.items[li];
            if (!o.is_sym) return .{ .src = .const_fp, .const_fp = o.const_fp };
            if ((o.fp_off & orbit_sym_tag) != 0) {
                return .{ .src = .sym_elem, .off = o.fp_off & ~orbit_sym_tag };
            }
            return .{ .src = if (is_ephem) .ephem_leaf else .local_leaf, .off = o.fp_off };
        }
        assert(lid < plan.leaf_orbs.items.len);
        const o = plan.leaf_orbs.items[lid];
        if (!o.is_sym) return .{ .src = .const_fp, .const_fp = o.const_fp };
        if ((o.fp_off & orbit_sym_tag) != 0) {
            return .{ .src = .sym_elem, .off = o.fp_off & ~orbit_sym_tag };
        }
        return .{ .src = .global_leaf, .off = o.fp_off };
    }

    fn packed_eval_bitset_const(
        plan: *const PackedSymPlan,
        u_off: u32,
        words: []const packed_row.LeafId,
    ) PackedOrbRes {
        const m: usize = plan.m;
        assert(m >= 2);
        assert(words.len <= packed_row.max_bitset_words);
        var acc: UnorderedOrbAcc = .{};
        var cnt: u64 = 0;
        for (words, 0..) |w0, wi| {
            var w = w0;
            while (w != 0) : (cnt += 1) {
                const bit: usize = wi * 32 + @as(usize, @ctz(w));
                w &= w - 1;
                const mx = mix_set_elem(plan.univ_fps[(u_off + bit) * m]);
                acc.add_const(mx.lo, mx.hi);
            }
        }
        assert(cnt > 0);
        return .{
            .src = .const_fp,
            .const_fp = UnorderedOrbAcc.finish_one(
                acc.c_sum,
                acc.c_xlo,
                acc.c_xhi,
                cnt,
                11,
                19,
                31,
            ),
        };
    }

    fn packed_eval_bitset_sym(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        plan: *const PackedSymPlan,
        u_off: u32,
        words: []const packed_row.LeafId,
    ) BfsError!PackedOrbRes {
        const m: usize = plan.m;
        assert(m >= 2 and m <= max_small_group);
        assert(words.len <= packed_row.max_bitset_words);
        var acc: UnorderedOrbAcc = .{};
        var cnt: u64 = 0;
        for (words, 0..) |w0, wi| {
            var w = w0;
            while (w != 0) : (cnt += 1) {
                const bit: usize = wi * 32 + @as(usize, @ctz(w));
                w &= w - 1;
                const ui = u_off + bit;
                if (!plan.univ_is_sym[ui]) {
                    const mx = mix_set_elem(plan.univ_fps[ui * m]);
                    acc.add_const(mx.lo, mx.hi);
                } else {
                    const ufps = plan.univ_fps[ui * m ..][0..m];
                    for (0..m) |p| {
                        const mx = mix_set_elem(ufps[p]);
                        acc.add_lane(p, mx.lo, mx.hi);
                    }
                }
            }
        }
        assert(cnt > 0);
        const off: u32 = @intCast(self.packed_orb_fps.items.len);
        try ensure_len_uninit(gpa, &self.packed_orb_fps, @as(usize, off) + m);
        acc.finish_all(m, cnt, 11, 19, 31, self.packed_orb_fps.items[off..][0..m]);
        return .{ .src = .tmp_stk, .off = off };
    }

    fn packed_eval_bitset(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        node_idx: u16,
        slot_base: u16,
        slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbRes {
        const nd = schema.nodes[node_idx];
        assert(nd.kind == .bitset_set);
        assert(plan.active);
        const words = slots[slot_base..][0..nd.slot_count];
        var any_bit: packed_row.LeafId = 0;
        for (words) |w| any_bit |= w;
        if (any_bit == 0) return .{ .src = .const_fp, .const_fp = plan.empty_set_fp };
        const u_off = plan.univ_off[nd.key_start];
        var any_sym = false;
        if (plan.univ_has_sym[nd.key_start]) {
            outer: for (words, 0..) |w0, wi| {
                var w = w0;
                while (w != 0) {
                    const bit: usize = wi * 32 + @as(usize, @ctz(w));
                    if (plan.univ_is_sym[u_off + bit]) {
                        any_sym = true;
                        break :outer;
                    }
                    w &= w - 1;
                }
            }
        }
        if (!any_sym) return packed_eval_bitset_const(plan, u_off, words);
        return self.packed_eval_bitset_sym(gpa, plan, u_off, words);
    }

    fn packed_compute_ordered_const(
        schema: *const packed_row.PackedSchema,
        nd: packed_row.ShapeNode,
        kids: []const PackedOrbRes,
    ) value.Fp128 {
        assert(nd.kind == .fixed_tuple or nd.kind == .fixed_record);
        assert(kids.len == nd.len);
        assert(kids.len > 0);
        if (nd.kind == .fixed_tuple) {
            var lo = mix64(0x5455_504C_4500_0000 ^ @as(u64, kids.len));
            var hi = mix64_b(0x5455_504C_4511_1111 ^ (@as(u64, kids.len) << 7));
            for (kids, 0..) |kr, k| {
                assert(kr.src == .const_fp);
                lo = mix64(lo ^ kr.const_fp.lo ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15));
                hi = mix64_b(hi ^ kr.const_fp.hi ^ (@as(u64, k) *% 0x517C_C1B7_2722_0A95));
            }
            return .{ .lo = lo | 1, .hi = hi | 1 };
        }
        const fnames = schema.field_names[nd.key_start..][0..kids.len];
        var lo = mix64(0x5245_434F_5244_0000 ^ @as(u64, kids.len));
        var hi = mix64_b(0x5245_434F_5244_1111 ^ (@as(u64, kids.len) << 7));
        for (kids, fnames) |kr, fd| {
            assert(kr.src == .const_fp);
            lo = mix64(lo ^ kr.const_fp.lo ^ (@as(u64, fd) *% 0x9E37_79B9_7F4A_7C15));
            hi = mix64_b(hi ^ kr.const_fp.hi ^ (@as(u64, fd) *% 0xBF58_476D_1CE4_E5B9));
        }
        return .{ .lo = lo | 1, .hi = hi | 1 };
    }

    fn packed_compute_ordered(
        self: *const DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        nd: packed_row.ShapeNode,
        kids: []const PackedOrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        assert(nd.kind == .fixed_tuple or nd.kind == .fixed_record);
        const is_tup = nd.kind == .fixed_tuple;
        const fnames = if (is_tup) &.{} else schema.field_names[nd.key_start..][0..kids.len];
        self.compute_ordered_orbs(true, is_tup, fnames, kids, plan, lsym, out);
    }

    fn packed_compute_fcn_const(
        plan: *const PackedSymPlan,
        node_idx: u16,
        kids: []const PackedOrbRes,
    ) value.Fp128 {
        const m: usize = plan.m;
        const k_off = plan.node_meta_off[node_idx];
        assert(m >= 2);
        assert(kids.len > 0);
        var acc: UnorderedOrbAcc = .{};
        for (kids, 0..) |kr, c| {
            assert(!plan.key_is_sym[k_off + c]);
            assert(kr.src == .const_fp);
            const mx = mix_fcn_pair(plan.key_fps[(k_off + c) * m], kr.const_fp);
            acc.add_const(mx.lo, mx.hi);
        }
        return UnorderedOrbAcc.finish_one(
            acc.c_sum,
            acc.c_xlo,
            acc.c_xhi,
            @as(u64, kids.len),
            13,
            29,
            43,
        );
    }

    fn packed_compute_fcn(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        node_idx: u16,
        kids: []const PackedOrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        const k_off = plan.node_meta_off[node_idx];
        assert(m >= 2 and m <= max_small_group);
        assert(kids.len > 0);
        var acc: UnorderedOrbAcc = .{};
        for (kids, 0..) |vr, c| {
            const k_sym = plan.key_is_sym[k_off + c];
            const kb = (k_off + c) * m;
            if (!k_sym and vr.src == .const_fp) {
                const mx = mix_fcn_pair(plan.key_fps[kb], vr.const_fp);
                acc.add_const(mx.lo, mx.hi);
            } else {
                const vp = if (vr.src == .const_fp) null else self.packed_orb_slice(plan, lsym, vr);
                for (0..m) |p| {
                    const kf = if (k_sym) plan.key_fps[kb + p] else plan.key_fps[kb];
                    const vf = if (vp) |s| s[p] else vr.const_fp;
                    const mx = mix_fcn_pair(kf, vf);
                    acc.add_lane(p, mx.lo, mx.hi);
                }
            }
        }
        acc.finish_all(m, @as(u64, kids.len), 13, 29, 43, out[0..m]);
    }

    fn packed_eval_compound(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        node_idx: u16,
        kids: []const PackedOrbRes,
        fp_base: u32,
    ) BfsError!PackedOrbRes {
        const nd = schema.nodes[node_idx];
        assert(kids.len == nd.len);
        assert(kids.len > 0);
        assert(fp_base <= self.packed_orb_fps.items.len);
        var any_sym = false;
        for (kids) |kr| if (kr.src != .const_fp) {
            any_sym = true;
            break;
        };
        if (!any_sym and nd.kind == .fixed_fcn) {
            const k_off = plan.node_meta_off[node_idx];
            for (plan.key_is_sym[k_off..][0..kids.len]) |ks| if (ks) {
                any_sym = true;
                break;
            };
        }
        if (!any_sym) {
            const fp = if (nd.kind == .fixed_fcn)
                packed_compute_fcn_const(plan, node_idx, kids)
            else
                packed_compute_ordered_const(schema, nd, kids);
            value.truncate_list(&self.packed_orb_fps, fp_base);
            return .{ .src = .const_fp, .const_fp = fp };
        }
        var out: [max_small_group]value.Fp128 = undefined;
        if (nd.kind == .fixed_fcn) {
            self.packed_compute_fcn(plan, lsym, node_idx, kids, &out);
        } else {
            self.packed_compute_ordered(schema, plan, lsym, nd, kids, &out);
        }
        const m: usize = self.small_m;
        value.truncate_list(&self.packed_orb_fps, fp_base);
        const off: u32 = @intCast(self.packed_orb_fps.items.len);
        try self.packed_orb_fps.appendSlice(gpa, out[0..m]);
        return .{ .src = .tmp_stk, .off = off };
    }

    fn packed_eval_step_child(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        slots: []const packed_row.LeafId,
        stack: *[packed_row.max_shape_depth + 2]PackedOrbFrame,
        sp: *usize,
    ) BfsError!bool {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const fr = &stack[sp.* - 1];
        const nd = schema.nodes[fr.node_idx];
        assert(fr.next_child < nd.len);
        if (nd.uniform and schema.nodes[nd.child_node].kind == .leaf) {
            try self.packed_orb_res.ensureUnusedCapacity(gpa, nd.len);
            for (slots[fr.slot_base..][0..nd.len]) |lid| {
                self.packed_orb_res.appendAssumeCapacity(packed_leaf_orb(plan, lsym, lid));
            }
            fr.next_child = nd.len;
            return false;
        }
        const step = schema.child_at(fr.node_idx, fr.next_child);
        fr.next_child += 1;
        const cslot = fr.slot_base + step.rel_slot;
        const cnd = schema.nodes[step.child_node];
        if (cnd.kind == .leaf) {
            try self.packed_orb_res.append(gpa, packed_leaf_orb(plan, lsym, slots[cslot]));
            return true;
        }
        if (cnd.kind == .bitset_set) {
            const br = try self.packed_eval_bitset(
                gpa,
                schema,
                plan,
                step.child_node,
                cslot,
                slots,
            );
            try self.packed_orb_res.append(gpa, br);
            return true;
        }
        assert(sp.* < stack.len);
        stack[sp.*] = .{
            .node_idx = step.child_node,
            .slot_base = cslot,
            .res_base = @intCast(self.packed_orb_res.items.len),
            .fp_base = @intCast(self.packed_orb_fps.items.len),
        };
        sp.* += 1;
        return true;
    }

    fn packed_eval_node(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        root_idx: u16,
        slot_base: u16,
        slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbRes {
        assert(schema.active);
        assert(plan.active);
        assert(root_idx < schema.nodes.len);
        assert(slot_base < slots.len);
        const nd0 = schema.nodes[root_idx];
        if (nd0.kind == .leaf) return packed_leaf_orb(plan, lsym, slots[slot_base]);
        value.truncate_list(&self.packed_orb_res, 0);
        value.truncate_list(&self.packed_orb_fps, 0);
        if (nd0.kind == .bitset_set) {
            return self.packed_eval_bitset(gpa, schema, plan, root_idx, slot_base, slots);
        }
        var stack: [packed_row.max_shape_depth + 2]PackedOrbFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node_idx = root_idx, .slot_base = slot_base, .res_base = 0, .fp_base = 0 };
        while (sp > 0) {
            const fr = &stack[sp - 1];
            if (fr.next_child < schema.nodes[fr.node_idx].len) {
                if (try self.packed_eval_step_child(gpa, schema, plan, lsym, slots, &stack, &sp)) {
                    continue;
                }
            }
            const done = stack[sp - 1];
            sp -= 1;
            const res = try self.packed_eval_compound(
                gpa,
                schema,
                plan,
                lsym,
                done.node_idx,
                self.packed_orb_res.items[done.res_base..],
                done.fp_base,
            );
            value.truncate_list(&self.packed_orb_res, done.res_base);
            if (sp == 0) return res;
            try self.packed_orb_res.append(gpa, res);
        }
        unreachable;
    }

    const FlatV4 = @Vector(4, u64);

    pub const FlatAcc = struct {
        lo: [max_small_group]u64 = @splat(0),
        hi: [max_small_group]u64 = @splat(0),
    };

    inline fn mix64_v4(x0: FlatV4) FlatV4 {
        comptime assert(@bitSizeOf(FlatV4) == 256);
        var x = x0;
        x = (x ^ (x >> @as(FlatV4, @splat(30)))) *% @as(FlatV4, @splat(0xBF58_476D_1CE4_E5B9));
        x = (x ^ (x >> @as(FlatV4, @splat(27)))) *% @as(FlatV4, @splat(0x94D0_49BB_1331_11EB));
        return x ^ (x >> @as(FlatV4, @splat(31)));
    }

    inline fn mix64_b_v4(x0: FlatV4) FlatV4 {
        comptime assert(@bitSizeOf(FlatV4) == 256);
        var x = x0;
        x = (x ^ (x >> @as(FlatV4, @splat(32)))) *% @as(FlatV4, @splat(0xD6E8_FEB8_6659_FD93));
        x = (x ^ (x >> @as(FlatV4, @splat(29)))) *% @as(FlatV4, @splat(0xA076_1D64_78BD_642F));
        return x ^ (x >> @as(FlatV4, @splat(32)));
    }

    pub const flat_rot_a: u6 = 17;
    pub const flat_rot_b: u6 = 30;

    pub inline fn flat_premix(fp: value.Fp128) value.Fp128 {
        comptime {
            assert(((flat_rot_a + flat_rot_b) & 1) == 1);
            assert(flat_rot_a > 0 and flat_rot_b > 0);
            assert(flat_rot_a != flat_rot_b);
        }
        const u = fp.lo ^ std.math.rotl(u64, fp.hi, flat_rot_a);
        const v = fp.hi ^ std.math.rotl(u64, u, flat_rot_b);
        return .{ .lo = u, .hi = v };
    }

    inline fn flat_term_premixed(basis: value.Fp128, pm: value.Fp128) value.Fp128 {
        comptime assert(((flat_rot_a + flat_rot_b) & 1) == 1);
        assert(!basis.is_zero());
        return .{
            .lo = mix64(basis.lo ^ pm.lo),
            .hi = mix64_b(basis.hi ^ pm.hi),
        };
    }

    pub inline fn flat_term(basis: value.Fp128, fp: value.Fp128) value.Fp128 {
        comptime assert(((flat_rot_a + flat_rot_b) & 1) == 1);
        assert(!basis.is_zero());
        return flat_term_premixed(basis, flat_premix(fp));
    }

    const FlatV4Pair = struct { lo: FlatV4, hi: FlatV4 };

    inline fn flat_v4_add(alo: FlatV4, ahi: FlatV4, blo: FlatV4, bhi: FlatV4) FlatV4Pair {
        comptime assert(@sizeOf(FlatV4) == 32);
        comptime assert(@bitSizeOf(u64) == 64);
        const nlo = alo +% blo;
        const carry = @select(u64, nlo < alo, @as(FlatV4, @splat(1)), @as(FlatV4, @splat(0)));
        return .{ .lo = nlo, .hi = ahi +% bhi +% carry };
    }

    inline fn flat_v4_sub(alo: FlatV4, ahi: FlatV4, blo: FlatV4, bhi: FlatV4) FlatV4Pair {
        comptime assert(@sizeOf(FlatV4) == 32);
        comptime assert(@bitSizeOf(u64) == 64);
        const nlo = alo -% blo;
        const borrow = @select(u64, alo < blo, @as(FlatV4, @splat(1)), @as(FlatV4, @splat(0)));
        return .{ .lo = nlo, .hi = ahi -% bhi -% borrow };
    }

    inline fn flat_add_const_all_from(
        src: *const FlatAcc,
        dst: *FlatAcc,
        m_pad: usize,
        dlo: u64,
        dhi: u64,
    ) void {
        assert(m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        const vlo: FlatV4 = @splat(dlo);
        const vhi: FlatV4 = @splat(dhi);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const alo: FlatV4 = src.lo[p..][0..4].*;
            const ahi: FlatV4 = src.hi[p..][0..4].*;
            const sum = flat_v4_add(alo, ahi, vlo, vhi);
            dst.lo[p..][0..4].* = sum.lo;
            dst.hi[p..][0..4].* = sum.hi;
        }
    }

    inline fn flat_add_const_all(acc: *FlatAcc, m_pad: usize, dlo: u64, dhi: u64) void {
        assert(m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        flat_add_const_all_from(acc, acc, m_pad, dlo, dhi);
    }

    pub inline fn min_orbit_acc_flat_add(
        acc: *const FlatAcc,
        m: usize,
        add_fp: value.Fp128,
    ) value.Fp128 {
        assert(m >= 2);
        assert(m <= max_small_group);
        assert(acc.lo.len == max_small_group);
        assert(acc.hi.len == max_small_group);
        const alo_v: FlatV4 = @splat(add_fp.lo);
        const ahi_v: FlatV4 = @splat(add_fp.hi);
        var vmin: FlatV4 = @splat(std.math.maxInt(u64));
        var p: usize = 0;
        while (p + 4 <= m) : (p += 4) {
            const sum = flat_v4_add(
                acc.lo[p..][0..4].*,
                acc.hi[p..][0..4].*,
                alo_v,
                ahi_v,
            );
            vmin = @min(vmin, sum.hi);
        }
        var min_hi: u64 = @reduce(.Min, vmin);
        var t = p;
        while (t < m) : (t += 1) {
            const sum = fp128_add(.{ .lo = acc.lo[t], .hi = acc.hi[t] }, add_fp);
            if (sum.hi < min_hi) min_hi = sum.hi;
        }
        const mhi_v: FlatV4 = @splat(min_hi);
        var min_lo: u64 = std.math.maxInt(u64);
        p = 0;
        while (p + 4 <= m) : (p += 4) {
            const sum = flat_v4_add(
                acc.lo[p..][0..4].*,
                acc.hi[p..][0..4].*,
                alo_v,
                ahi_v,
            );
            var mask: u4 = @bitCast(sum.hi == mhi_v);
            while (mask != 0) {
                const lane: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const clo = acc.lo[p + lane] +% add_fp.lo;
                if (clo < min_lo) min_lo = clo;
            }
        }
        while (p < m) : (p += 1) {
            const sum = fp128_add(.{ .lo = acc.lo[p], .hi = acc.hi[p] }, add_fp);
            if (sum.hi == min_hi and sum.lo < min_lo) min_lo = sum.lo;
        }
        return mix128(.{ .lo = min_lo, .hi = min_hi });
    }

    inline fn min_orbit_acc_flat(acc: *const FlatAcc, m: usize) value.Fp128 {
        assert(m >= 2);
        assert(m <= max_small_group);
        assert(acc.lo.len == max_small_group);
        return min_orbit_acc_flat_add(acc, m, .zero);
    }

    inline fn flat_bitset_word_from(
        plan: *const PackedSymPlan,
        si: usize,
        bits: packed_row.LeafId,
        comptime is_sub: bool,
        src0: *const FlatAcc,
        dst: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4);
        assert((m_pad & 3) == 0);
        assert(si < packed_row.max_flat_slots);
        const uo = plan.univ_off[plan.raw_slot_ui[si]];
        const wbase: u32 = @as(u32, plan.raw_slot_word[si]) * 32;
        var src = src0;
        var w = bits;
        while (w != 0) {
            const bit: u32 = wbase + @ctz(w);
            w &= w - 1;
            const off = @as(usize, uo + bit) * m_pad;
            flat_add_one_slice(
                src,
                dst,
                m_pad,
                is_sub,
                plan.bit_perm_lo.ptr + off,
                plan.bit_perm_hi.ptr + off,
            );
            src = dst;
        }
    }

    inline fn flat_bitset_word(
        plan: *const PackedSymPlan,
        si: usize,
        bits: packed_row.LeafId,
        comptime is_sub: bool,
        acc: *FlatAcc,
    ) void {
        assert(plan.flat_active);
        assert(si < packed_row.max_flat_slots);
        flat_bitset_word_from(plan, si, bits, is_sub, acc, acc);
    }

    const FlatPmPtrs = struct {
        lo: [*]const u64,
        hi: [*]const u64,
    };

    inline fn packed_orb_pm_ptrs(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        r: PackedOrbRes,
    ) FlatPmPtrs {
        assert(plan.flat_active);
        assert(r.src != .const_fp);
        assert(self.small_m >= 2);
        assert(self.small_m == plan.m);
        return switch (r.src) {
            .sym_elem => .{
                .lo = &self.small_elem_pm_lo[r.off],
                .hi = &self.small_elem_pm_hi[r.off],
            },
            .global_leaf => .{
                .lo = plan.leaf_pm_lo.items.ptr + r.off,
                .hi = plan.leaf_pm_hi.items.ptr + r.off,
            },
            .local_leaf => if (lsym) |ls| .{
                .lo = ls.pm_lo.items.ptr + r.off,
                .hi = ls.pm_hi.items.ptr + r.off,
            } else unreachable,
            .ephem_leaf => if (lsym) |ls| .{
                .lo = ls.ephem_pm_lo.items.ptr + r.off,
                .hi = ls.ephem_pm_hi.items.ptr + r.off,
            } else unreachable,
            .const_fp, .tmp_stk => unreachable,
        };
    }

    fn ensure_term_cache(self: *DirectSym, gpa: std.mem.Allocator, m_pad: usize) BfsError!void {
        assert(m_pad >= 4 and m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        assert(self.small_m >= 2);
        if (self.term_cache_keys.len == term_cache_size and self.term_cache_m_pad == m_pad) return;
        const keys = try gpa.alloc(TermCacheKey, term_cache_size);
        errdefer gpa.free(keys);
        @memset(keys, .{});
        const clo = try gpa.alloc(u64, term_cache_size * m_pad);
        errdefer gpa.free(clo);
        const chi = try gpa.alloc(u64, term_cache_size * m_pad);
        errdefer gpa.free(chi);
        if (self.term_cache_keys.len > 0) gpa.free(self.term_cache_keys);
        if (self.term_cache_lo.len > 0) gpa.free(self.term_cache_lo);
        if (self.term_cache_hi.len > 0) gpa.free(self.term_cache_hi);
        self.term_cache_keys = keys;
        self.term_cache_lo = clo;
        self.term_cache_hi = chi;
        self.term_cache_m_pad = @intCast(m_pad);
    }

    inline fn term_cache_idx(si: usize, lid: packed_row.LeafId) usize {
        assert(si < packed_row.max_flat_slots);
        assert(lid != packed_row.leaf_none);
        const h: u32 = (@as(u32, @intCast(si)) *% 0x9E37_79B1) ^ (lid *% 0x85EB_CA6B);
        return @as(usize, h ^ (h >> 11)) & term_cache_mask;
    }

    inline fn term_leaf_epoch(self: *const DirectSym, lid: packed_row.LeafId) u16 {
        assert((lid & packed_row.ephem_leaf_bit) == 0);
        assert(self.term_local_epoch != 0);
        return if ((lid & packed_row.local_leaf_bit) == 0) 0 else self.term_local_epoch;
    }

    fn compute_flat_const_term(
        plan: *const PackedSymPlan,
        si: usize,
        const_fp: value.Fp128,
        out_lo: [*]u64,
        out_hi: [*]u64,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert(si < packed_row.max_flat_slots);
        const pm = flat_premix(const_fp);
        if (plan.slot_fixed[si]) {
            const t = flat_term_premixed(plan.slot_basis[si], pm);
            @memset(out_lo[0..m_pad], t.lo);
            @memset(out_hi[0..m_pad], t.hi);
            return;
        }
        const k: usize = plan.slot_orb_k[si];
        if (k >= 2) {
            var tlo: [PackedSymPlan.max_slot_orb]u64 = undefined;
            var thi: [PackedSymPlan.max_slot_orb]u64 = undefined;
            const bases = plan.slot_orb_basis[plan.slot_orb_off[si]..][0..k];
            for (bases, 0..) |b, j| {
                const t = flat_term_premixed(b, pm);
                tlo[j] = t.lo;
                thi[j] = t.hi;
            }
            const idx = plan.slot_orb_idx.ptr + si * m_pad;
            for (0..m_pad) |p| {
                const j = idx[p];
                out_lo[p] = tlo[j];
                out_hi[p] = thi[j];
            }
            return;
        }
        const blo = plan.slot_perm_lo.ptr + si * m_pad;
        const bhi = plan.slot_perm_hi.ptr + si * m_pad;
        const flo: FlatV4 = @splat(pm.lo);
        const fhi: FlatV4 = @splat(pm.hi);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            out_lo[p..][0..4].* = mix64_v4(@as(FlatV4, blo[p..][0..4].*) ^ flo);
            out_hi[p..][0..4].* = mix64_b_v4(@as(FlatV4, bhi[p..][0..4].*) ^ fhi);
        }
    }

    fn compute_flat_leaf_term(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        orb: PackedOrbRes,
        out_lo: [*]u64,
        out_hi: [*]u64,
    ) void {
        const m: usize = self.small_m;
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m >= 2);
        assert(m_pad == pad_group_m(m));
        assert(si < packed_row.max_flat_slots);
        if (orb.src == .const_fp) {
            compute_flat_const_term(plan, si, orb.const_fp, out_lo, out_hi);
            return;
        }
        if (orb.src == .sym_elem and plan.slot_fixed[si]) {
            const e = orb.off;
            const b = self.elem_block[e];
            const boff = self.block_off[b];
            const blen = self.block_len[b];
            assert(blen <= 4);
            var tlo: [4]u64 = undefined;
            var thi: [4]u64 = undefined;
            const sb = plan.slot_basis[si];
            for (0..blen) |j| {
                const t = flat_term(sb, self.elem_fps[boff + j]);
                tlo[j] = t.lo;
                thi[j] = t.hi;
            }
            const imgs = &self.small_elem_img[e];
            for (0..m_pad) |p| {
                const j = imgs[p];
                out_lo[p] = tlo[j];
                out_hi[p] = thi[j];
            }
            return;
        }
        const blo = plan.slot_perm_lo.ptr + si * m_pad;
        const bhi = plan.slot_perm_hi.ptr + si * m_pad;
        const pm = self.packed_orb_pm_ptrs(plan, lsym, orb);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const b_lo: FlatV4 = blo[p..][0..4].*;
            const b_hi: FlatV4 = bhi[p..][0..4].*;
            const f_lo: FlatV4 = pm.lo[p..][0..4].*;
            const f_hi: FlatV4 = pm.hi[p..][0..4].*;
            out_lo[p..][0..4].* = mix64_v4(b_lo ^ f_lo);
            out_hi[p..][0..4].* = mix64_b_v4(b_hi ^ f_hi);
        }
    }

    inline fn fill_term_cache_slot(
        self: *DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        lid: packed_row.LeafId,
        cidx: usize,
    ) usize {
        const m_pad: usize = plan.m_pad;
        assert(cidx < self.term_cache_keys.len);
        assert(self.term_cache_m_pad == m_pad);
        assert((lid & packed_row.ephem_leaf_bit) == 0);
        const ep = self.term_leaf_epoch(lid);
        const off = cidx * m_pad;
        const k = self.term_cache_keys[cidx];
        if (k.lid == lid and k.si == @as(u16, @intCast(si)) and k.epoch == ep) return off;
        const orb = packed_leaf_orb(plan, lsym, lid);
        self.compute_flat_leaf_term(
            plan,
            lsym,
            si,
            orb,
            self.term_cache_lo.ptr + off,
            self.term_cache_hi.ptr + off,
        );
        self.term_cache_keys[cidx] = .{ .lid = lid, .si = @intCast(si), .epoch = ep };
        return off;
    }

    inline fn flat_add_one_slice(
        src: *const FlatAcc,
        dst: *FlatAcc,
        m_pad: usize,
        comptime is_sub: bool,
        tlo: [*]const u64,
        thi: [*]const u64,
    ) void {
        assert(m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const alo: FlatV4 = src.lo[p..][0..4].*;
            const ahi: FlatV4 = src.hi[p..][0..4].*;
            const vlo: FlatV4 = tlo[p..][0..4].*;
            const vhi: FlatV4 = thi[p..][0..4].*;
            const res = if (is_sub)
                flat_v4_sub(alo, ahi, vlo, vhi)
            else
                flat_v4_add(alo, ahi, vlo, vhi);
            dst.lo[p..][0..4].* = res.lo;
            dst.hi[p..][0..4].* = res.hi;
        }
    }

    inline fn flat_delta_two_slices(
        src: *const FlatAcc,
        dst: *FlatAcc,
        m_pad: usize,
        otlo: [*]const u64,
        othi: [*]const u64,
        ntlo: [*]const u64,
        nthi: [*]const u64,
    ) void {
        assert(m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const alo: FlatV4 = src.lo[p..][0..4].*;
            const ahi: FlatV4 = src.hi[p..][0..4].*;
            const olo: FlatV4 = otlo[p..][0..4].*;
            const ohi: FlatV4 = othi[p..][0..4].*;
            const nlo: FlatV4 = ntlo[p..][0..4].*;
            const nhi: FlatV4 = nthi[p..][0..4].*;
            const sub = flat_v4_sub(alo, ahi, olo, ohi);
            const res = flat_v4_add(sub.lo, sub.hi, nlo, nhi);
            dst.lo[p..][0..4].* = res.lo;
            dst.hi[p..][0..4].* = res.hi;
        }
    }

    inline fn flat_add_leaf_one(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        lid: packed_row.LeafId,
        acc: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert(si < packed_row.max_flat_slots);
        const orb = packed_leaf_orb(plan, lsym, lid);
        if (orb.src == .const_fp and plan.slot_fixed[si]) {
            const t = flat_term(plan.slot_basis[si], orb.const_fp);
            flat_add_const_all(acc, m_pad, t.lo, t.hi);
            return;
        }
        var tlo: [max_small_group]u64 = undefined;
        var thi: [max_small_group]u64 = undefined;
        self.compute_flat_leaf_term(plan, lsym, si, orb, &tlo, &thi);
        flat_add_one_slice(acc, acc, m_pad, false, &tlo, &thi);
    }

    fn flat_delta_leaf_uncached(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        old_lid: packed_row.LeafId,
        new_lid: packed_row.LeafId,
        src: *const FlatAcc,
        dst: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert(si < packed_row.max_flat_slots);
        var olo: [max_small_group]u64 = undefined;
        var ohi: [max_small_group]u64 = undefined;
        var nlo: [max_small_group]u64 = undefined;
        var nhi: [max_small_group]u64 = undefined;
        self.compute_flat_leaf_term(
            plan,
            lsym,
            si,
            packed_leaf_orb(plan, lsym, old_lid),
            &olo,
            &ohi,
        );
        self.compute_flat_leaf_term(
            plan,
            lsym,
            si,
            packed_leaf_orb(plan, lsym, new_lid),
            &nlo,
            &nhi,
        );
        flat_delta_two_slices(src, dst, m_pad, &olo, &ohi, &nlo, &nhi);
    }

    inline fn flat_delta_leaf_cached(
        self: *DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        old_lid: packed_row.LeafId,
        new_lid: packed_row.LeafId,
        src: *const FlatAcc,
        dst: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4);
        assert(m_pad <= max_small_group);
        assert(self.term_cache_keys.len == term_cache_size);
        if (((old_lid | new_lid) & packed_row.ephem_leaf_bit) != 0) {
            self.flat_delta_leaf_uncached(plan, lsym, si, old_lid, new_lid, src, dst);
            return;
        }
        const idx0 = term_cache_idx(si, old_lid);
        const idx1 = term_cache_idx(si, new_lid);
        if (idx0 != idx1) {
            const o_off = self.fill_term_cache_slot(plan, lsym, si, old_lid, idx0);
            const n_off = self.fill_term_cache_slot(plan, lsym, si, new_lid, idx1);
            flat_delta_two_slices(
                src,
                dst,
                m_pad,
                self.term_cache_lo.ptr + o_off,
                self.term_cache_hi.ptr + o_off,
                self.term_cache_lo.ptr + n_off,
                self.term_cache_hi.ptr + n_off,
            );
            return;
        }
        const o_off = self.fill_term_cache_slot(plan, lsym, si, old_lid, idx0);
        flat_add_one_slice(
            src,
            dst,
            m_pad,
            true,
            self.term_cache_lo.ptr + o_off,
            self.term_cache_hi.ptr + o_off,
        );
        const n_off = self.fill_term_cache_slot(plan, lsym, si, new_lid, idx1);
        flat_add_one_slice(
            dst,
            dst,
            m_pad,
            false,
            self.term_cache_lo.ptr + n_off,
            self.term_cache_hi.ptr + n_off,
        );
    }

    fn flat_full_acc(
        self: *const DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        slots: []const packed_row.LeafId,
        acc: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4);
        assert(slots.len == schema.total_slots);
        assert(slots.len <= packed_row.max_flat_slots);
        var fixed: value.Fp128 = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        @memset(acc.lo[0..m_pad], 0);
        @memset(acc.hi[0..m_pad], 0);
        for (slots, 0..) |lid, si| {
            if (schema.slot_is_raw[si]) {
                if (lid != 0) flat_bitset_word(plan, si, lid, false, acc);
                continue;
            }
            const orb = packed_leaf_orb(plan, lsym, lid);
            if (orb.src == .const_fp and plan.slot_fixed[si]) {
                const t = flat_term(plan.slot_basis[si], orb.const_fp);
                fixed = fp128_add(fixed, t);
                continue;
            }
            self.flat_add_leaf_one(plan, lsym, si, lid, acc);
        }
        flat_add_const_all(acc, m_pad, fixed.lo, fixed.hi);
    }

    inline fn flat_apply_slot_delta_core(
        self: *DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        old_lid: packed_row.LeafId,
        new_lid: packed_row.LeafId,
        base_src: *const FlatAcc,
        dst: *FlatAcc,
        fixed_delta: *value.Fp128,
    ) bool {
        assert(plan.flat_active and si < schema.total_slots);
        assert(old_lid != new_lid);
        if (schema.slot_is_raw[si]) {
            const added = new_lid & ~old_lid;
            const removed = old_lid & ~new_lid;
            var src = base_src;
            var wrote = false;
            if (added != 0) {
                flat_bitset_word_from(plan, si, added, false, src, dst);
                src = dst;
                wrote = true;
            }
            if (removed != 0) {
                flat_bitset_word_from(plan, si, removed, true, src, dst);
                wrote = true;
            }
            return wrote;
        }
        if (plan.slot_fixed[si]) {
            const old_o = packed_leaf_orb(plan, lsym, old_lid);
            const new_o = packed_leaf_orb(plan, lsym, new_lid);
            if (old_o.src == .const_fp and new_o.src == .const_fp) {
                const b = plan.slot_basis[si];
                fixed_delta.* = fp128_delta(
                    fixed_delta.*,
                    flat_term(b, old_o.const_fp),
                    flat_term(b, new_o.const_fp),
                );
                return false;
            }
        }
        self.flat_delta_leaf_cached(plan, lsym, si, old_lid, new_lid, base_src, dst);
        return true;
    }

    fn flat_step_parent_slot(
        self: *DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        old_lid: packed_row.LeafId,
        new_lid: packed_row.LeafId,
        fixed_delta: *value.Fp128,
    ) void {
        _ = self.flat_apply_slot_delta_core(
            schema,
            plan,
            lsym,
            si,
            old_lid,
            new_lid,
            &self.orbit_parent_flat,
            &self.orbit_parent_flat,
            fixed_delta,
        );
    }

    fn flat_step_parent_acc(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        s_slots: []const packed_row.LeafId,
    ) BfsError!void {
        const m_pad: usize = plan.m_pad;
        const n = s_slots.len;
        assert(plan.flat_active and m_pad >= 4);
        assert(n == schema.total_slots);
        assert(n <= packed_row.max_flat_slots);
        try self.ensure_term_cache(gpa, m_pad);
        if (self.orbit_parent_sid != no_parent and
            self.orbit_parent_level == self.orbit_level_epoch and
            self.orbit_parent_slots_len == n)
        {
            var diff: usize = 0;
            for (0..n) |si| {
                if (s_slots[si] != self.orbit_parent_slots[si]) diff += 1;
            }
            if (diff * 2 < n) {
                var fixed_delta: value.Fp128 = .zero;
                for (0..n) |si| {
                    const old_lid = self.orbit_parent_slots[si];
                    const new_lid = s_slots[si];
                    if (old_lid == new_lid) continue;
                    self.orbit_parent_slots[si] = new_lid;
                    self.flat_step_parent_slot(
                        schema,
                        plan,
                        lsym,
                        si,
                        old_lid,
                        new_lid,
                        &fixed_delta,
                    );
                }
                if (fixed_delta.lo != 0 or fixed_delta.hi != 0) {
                    flat_add_const_all(
                        &self.orbit_parent_flat,
                        m_pad,
                        fixed_delta.lo,
                        fixed_delta.hi,
                    );
                }
                return;
            }
        }
        self.flat_full_acc(schema, plan, lsym, s_slots, &self.orbit_parent_flat);
        @memcpy(self.orbit_parent_slots[0..n], s_slots);
        self.orbit_parent_slots_len = @intCast(n);
    }

    fn seed_packed_orbit_var(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        vi: u16,
        s_slots: []const packed_row.LeafId,
        delta: bool,
    ) BfsError!void {
        const m: usize = self.small_m;
        assert(vi < schema.n_vars);
        assert(m >= 2);
        assert((@as(usize, vi) + 1) * m <= self.orbit_parent_vars.items.len);
        const st = schema.var_slot_start[vi];
        const orb = try self.packed_eval_node(
            gpa,
            schema,
            plan,
            lsym,
            schema.var_roots[vi],
            st,
            s_slots,
        );
        const dst = self.orbit_parent_vars.items[@as(usize, vi) * m ..][0..m];
        const vp = if (orb.src == .const_fp) null else self.packed_orb_slice(plan, lsym, orb);
        const c_term = if (orb.src == .const_fp)
            var_term128(vi, orb.const_fp)
        else
            value.Fp128.zero;
        for (0..m) |p| {
            const term = if (vp) |s| var_term128(vi, s[p]) else c_term;
            const prev = if (delta) dst[p] else value.Fp128.zero;
            dst[p] = term;
            self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
        }
    }

    fn seed_packed_orbit_parent(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        sid: u32,
        s_slots: []const packed_row.LeafId,
    ) BfsError!void {
        const m: usize = self.small_m;
        assert(m >= 2);
        assert(m == plan.m);
        assert(s_slots.len == schema.total_slots);
        if (plan.flat_active) {
            try self.flat_step_parent_acc(gpa, schema, plan, lsym, s_slots);
            self.orbit_parent_min_fp = min_orbit_acc_flat(&self.orbit_parent_flat, m);
            self.orbit_parent_sid = sid;
            self.orbit_parent_level = self.orbit_level_epoch;
            return;
        }
        const n = s_slots.len;
        if (self.orbit_parent_sid != no_parent and
            self.orbit_parent_level == self.orbit_level_epoch and
            self.orbit_parent_slots_len == n and
            self.orbit_parent_vars.items.len == @as(usize, schema.n_vars) * m)
        {
            var diff_vars: usize = 0;
            var vi: u16 = 0;
            while (vi < schema.n_vars) : (vi += 1) {
                const st = schema.var_slot_start[vi];
                const cnt = schema.var_slot_count[vi];
                if (!std.mem.eql(
                    packed_row.LeafId,
                    s_slots[st..][0..cnt],
                    self.orbit_parent_slots[st..][0..cnt],
                )) diff_vars += 1;
            }
            if (diff_vars * 2 < schema.n_vars) {
                vi = 0;
                while (vi < schema.n_vars) : (vi += 1) {
                    const st = schema.var_slot_start[vi];
                    const cnt = schema.var_slot_count[vi];
                    if (std.mem.eql(
                        packed_row.LeafId,
                        s_slots[st..][0..cnt],
                        self.orbit_parent_slots[st..][0..cnt],
                    )) continue;
                    try self.seed_packed_orbit_var(gpa, schema, plan, lsym, vi, s_slots, true);
                    @memcpy(self.orbit_parent_slots[st..][0..cnt], s_slots[st..][0..cnt]);
                }
                self.orbit_parent_min_fp = min_orbit_acc(&self.orbit_parent_acc, m);
                self.orbit_parent_sid = sid;
                return;
            }
        }
        try ensure_len_uninit(gpa, &self.orbit_parent_vars, @as(usize, schema.n_vars) * m);
        for (0..m) |p| {
            self.orbit_parent_acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        }
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            try self.seed_packed_orbit_var(gpa, schema, plan, lsym, vi, s_slots, false);
        }
        @memcpy(self.orbit_parent_slots[0..n], s_slots);
        self.orbit_parent_slots_len = @intCast(n);
        self.orbit_parent_min_fp = min_orbit_acc(&self.orbit_parent_acc, m);
        self.orbit_parent_sid = sid;
        self.orbit_parent_level = self.orbit_level_epoch;
    }

    const FlatDeltaState = struct {
        changed_mask: u64 = 0,
        dmask: packed_row.SlotMask = packed_row.slot_mask_empty,
        has_work: bool = false,
        fixed_delta: value.Fp128 = .zero,
    };

    inline fn flat_apply_delta_slot(
        self: *DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        sl: packed_row.LeafId,
        tl: packed_row.LeafId,
        st: *FlatDeltaState,
    ) void {
        assert(plan.flat_active);
        assert(si < schema.total_slots);
        assert(sl != tl);
        st.changed_mask |= @as(u64, 1) << @intCast(schema.slot_var_idx[si]);
        packed_row.slot_mask_set(&st.dmask, si);
        const src: *const FlatAcc = if (st.has_work)
            &self.orbit_work_flat
        else
            &self.orbit_parent_flat;
        if (self.flat_apply_slot_delta_core(
            schema,
            plan,
            lsym,
            si,
            sl,
            tl,
            src,
            &self.orbit_work_flat,
            &st.fixed_delta,
        )) st.has_work = true;
    }

    fn packed_orbit_delta_flat(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbitDelta {
        const m: usize = self.small_m;
        assert(plan.flat_active and m >= 2);
        assert(s_slots.len == schema.total_slots);
        assert(t_slots.len == s_slots.len);
        if (self.orbit_parent_sid != sid or self.orbit_parent_level != self.orbit_level_epoch) {
            try self.flat_step_parent_acc(gpa, schema, plan, lsym, s_slots);
            self.orbit_parent_min_fp = min_orbit_acc_flat(&self.orbit_parent_flat, m);
            self.orbit_parent_sid = sid;
            self.orbit_parent_level = self.orbit_level_epoch;
        } else {
            try self.ensure_term_cache(gpa, plan.m_pad);
        }
        var st: FlatDeltaState = .{};
        var s_base: usize = 0;
        while (s_base + 8 <= s_slots.len) : (s_base += 8) {
            const va: @Vector(8, u32) = s_slots[s_base..][0..8].*;
            const vb: @Vector(8, u32) = t_slots[s_base..][0..8].*;
            var diff: u8 = @bitCast(va != vb);
            while (diff != 0) {
                const si = s_base + @ctz(diff);
                diff &= diff - 1;
                self.flat_apply_delta_slot(schema, plan, lsym, si, s_slots[si], t_slots[si], &st);
            }
        }
        while (s_base < s_slots.len) : (s_base += 1) {
            const sl = s_slots[s_base];
            const tl = t_slots[s_base];
            if (sl != tl) {
                self.flat_apply_delta_slot(schema, plan, lsym, s_base, sl, tl, &st);
            }
        }
        if (st.changed_mask == 0) return .{ .fp = self.orbit_parent_min_fp, .changed_mask = 0 };
        const final_acc: *const FlatAcc = if (st.has_work)
            &self.orbit_work_flat
        else
            &self.orbit_parent_flat;
        return .{
            .fp = min_orbit_acc_flat_add(final_acc, m, st.fixed_delta),
            .changed_mask = st.changed_mask,
            .dirty_mask = st.dmask,
        };
    }

    pub fn packed_orbit_delta_fp(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbitDelta {
        const m: usize = self.small_m;
        assert(m >= 2);
        assert(m == plan.m);
        assert(s_slots.len == schema.total_slots);
        assert(t_slots.len == schema.total_slots);
        if (plan.flat_active) {
            return self.packed_orbit_delta_flat(gpa, schema, plan, lsym, sid, s_slots, t_slots);
        }
        if (self.orbit_parent_sid != sid or self.orbit_parent_level != self.orbit_level_epoch or
            self.orbit_parent_vars.items.len != @as(usize, schema.n_vars) * m)
        {
            try self.seed_packed_orbit_parent(gpa, schema, plan, lsym, sid, s_slots);
        }
        const acc = &self.orbit_work_acc;
        var changed_mask: u64 = 0;
        var dmask = packed_row.slot_mask_empty;
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            const st = schema.var_slot_start[vi];
            const cnt = schema.var_slot_count[vi];
            if (!mark_changed_var_slots(s_slots, t_slots, st, cnt, &dmask)) continue;
            if (changed_mask == 0) @memcpy(acc[0..m], self.orbit_parent_acc[0..m]);
            changed_mask |= @as(u64, 1) << @intCast(vi);
            const orb = try self.packed_eval_node(
                gpa,
                schema,
                plan,
                lsym,
                schema.var_roots[vi],
                st,
                t_slots,
            );
            const old = self.orbit_parent_vars.items[@as(usize, vi) * m ..][0..m];
            const vp = if (orb.src == .const_fp) null else self.packed_orb_slice(plan, lsym, orb);
            const c_nt = if (orb.src == .const_fp)
                var_term128(vi, orb.const_fp)
            else
                value.Fp128.zero;
            for (0..m) |p| {
                const nt = if (vp) |s| var_term128(vi, s[p]) else c_nt;
                acc[p] = fp128_delta(acc[p], old[p], nt);
            }
        }
        if (changed_mask == 0) return .{ .fp = self.orbit_parent_min_fp, .changed_mask = 0 };
        return .{
            .fp = min_orbit_acc(acc, m),
            .changed_mask = changed_mask,
            .dirty_mask = dmask,
        };
    }

    fn mark_changed_var_slots(
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        st: usize,
        cnt: usize,
        dmask: *packed_row.SlotMask,
    ) bool {
        assert(st + cnt <= s_slots.len);
        assert(s_slots.len == t_slots.len);
        assert(cnt > 0);
        if (cnt == 1) {
            if (s_slots[st] == t_slots[st]) return false;
            packed_row.slot_mask_set(dmask, st);
            return true;
        }
        var any = false;
        for (0..cnt) |off| {
            if (s_slots[st + off] != t_slots[st + off]) {
                packed_row.slot_mask_set(dmask, st + off);
                any = true;
            }
        }
        return any;
    }

    pub fn packed_orbit_full_fp(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        slots: []const packed_row.LeafId,
    ) BfsError!value.Fp128 {
        const m: usize = self.small_m;
        assert(m >= 2);
        assert(m == plan.m);
        assert(slots.len == schema.total_slots);
        if (plan.flat_active) {
            var facc: FlatAcc = undefined;
            self.flat_full_acc(schema, plan, null, slots, &facc);
            return min_orbit_acc_flat(&facc, m);
        }
        var acc: [max_small_group]value.Fp128 = undefined;
        for (0..m) |p| acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            const st = schema.var_slot_start[vi];
            const orb = try self.packed_eval_node(
                gpa,
                schema,
                plan,
                null,
                schema.var_roots[vi],
                st,
                slots,
            );
            if (orb.src == .const_fp) {
                const term = var_term128(vi, orb.const_fp);
                for (0..m) |p| {
                    acc[p] = fp128_add(acc[p], term);
                }
            } else {
                const vp = self.packed_orb_slice(plan, null, orb);
                for (0..m) |p| {
                    const term = var_term128(vi, vp[p]);
                    acc[p] = fp128_add(acc[p], term);
                }
            }
        }
        return min_orbit_acc(&acc, m);
    }

    pub fn canonical_fp(
        self: *DirectSym,
        checker: anytype,
        r: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(r.len == checker.n);
        assert(self.block_count > 0);
        if (self.small_m >= 2) return self.canonical_fp_small(checker, r);
        return self.canonical_fp_flat(checker, r);
    }

    fn flat_stationary_acc(self: *const DirectSym) value.Fp128 {
        assert(self.flat_roots.items.len > 0);
        assert(self.moving_flags.items.len == self.flat_nodes.items.len);
        var acc: value.Fp128 = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            if (self.moving_flags.items[root_idx] == 0) {
                const t = var_term128(@intCast(v_idx), self.fp_buf.items[root_idx]);
                acc = fp128_add(acc, t);
            }
        }
        return acc;
    }

    fn canonical_fp_flat(
        self: *DirectSym,
        checker: anytype,
        r: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(r.len == checker.n);
        assert(self.block_count > 0);
        const used_mask = (try self.flatten_row(checker, r)) orelse return null;
        const color = &self.color_buf;
        const order = &self.order_buf;
        try self.refine_colors(checker.gpa, used_mask, color, order);
        const fwd = &self.fwd_buf;
        @memset(fwd[0..self.elem_count], 0);
        const perm_cells = &self.perm_cells_buf;
        var n_perm: usize = 0;
        const p_used = self.build_perm_cells(
            used_mask,
            color,
            order,
            fwd,
            perm_cells,
            &n_perm,
        );
        if (p_used > 256) return null;
        try ensure_len_uninit(checker.gpa, &self.fp_buf, self.flat_nodes.items.len);
        var moving_mask: u64 = 0;
        if (p_used > 1) {
            for (perm_cells[0..n_perm]) |pc| {
                for (pc.src[0..pc.len]) |ei| moving_mask |= @as(u64, 1) << @intCast(ei);
            }
            if (moving_mask != 0) try self.build_moving_nodes(checker.gpa, moving_mask);
        }
        var best_acc: value.Fp128 = .{
            .lo = std.math.maxInt(u64),
            .hi = std.math.maxInt(u64),
        };
        var fixed_acc: value.Fp128 = .zero;
        var rank: u32 = 0;
        while (rank < p_used) : (rank += 1) {
            var rem = rank;
            for (perm_cells[0..n_perm]) |pc| {
                const fac: u32 = switch (pc.len) {
                    2 => 2,
                    3 => 6,
                    4 => 24,
                    5 => 120,
                    else => unreachable,
                };
                apply_cell_perm(pc.len, rem % fac, pc.src[0..pc.len], pc.dst_start, fwd);
                rem /= fac;
            }
            const cand = if (rank == 0 or moving_mask == 0) blk: {
                const acc0 = self.fp_flat_permuted(fwd);
                if (rank == 0 and p_used > 1 and moving_mask != 0) {
                    fixed_acc = self.flat_stationary_acc();
                }
                break :blk acc0;
            } else self.fp_flat_permuted_subset(fwd, fixed_acc);
            if (cand.hi < best_acc.hi or (cand.hi == best_acc.hi and cand.lo < best_acc.lo)) {
                best_acc = cand;
            }
        }
        return mix128(best_acc);
    }
};

const ValueArena = frontier_mod.ValueArena;
const StoredValue = frontier_mod.StoredValue;
const Frontier = frontier_mod.Frontier;

/// Content identity of a loaded model for checkpoint recovery, mirroring the result cache's
/// Stage 1 key (`cache.zig`): every interned string (so each `StrId` stands for its text),
/// the full AST of every loaded module (root, EXTENDS, INSTANCE and library modules, with
/// every definition body and ASSUME), and the parsed configuration (constant values and
/// overrides, INIT/NEXT/INVARIANT/PROPERTY/CONSTRAINT names). Editing an invariant body, a
/// constant value, or an imported operator changes it. The worker count and on-disk options
/// (`-workers`, `-store`, `-dfid`) never enter it, so a resume may use a different worker count.
fn content_signature(env: *const ModelEnv) u64 {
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
fn hash_struct_lists(h: *std.hash.Wyhash, comptime T: type, obj: *const T) void {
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

fn hash_list_items(h: *std.hash.Wyhash, items: anytype) void {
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
fn needs_retained_trace(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    if (env.compiled.parallel_safe and env.alias == null) return false;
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
const ReplayBindings = struct {
    cells: @FieldType(ModelEnv, "cells") = .empty,
    scopes: @FieldType(ModelEnv, "scopes") = .empty,
    lazy_fns: @FieldType(ModelEnv, "lazy_fns") = .empty,

    fn save(self: *ReplayBindings, gpa: std.mem.Allocator, env: *const ModelEnv) BfsError!void {
        assert(env.frozen);
        assert(env.frames.items.len == 0);
        try self.cells.appendSlice(gpa, env.cells.items[env.cells_frozen..]);
        try self.scopes.appendSlice(gpa, env.scopes.items[env.scopes_frozen..]);
        try self.lazy_fns.appendSlice(gpa, env.lazy_fns.items[env.lazy_frozen..]);
    }

    fn restore(self: *const ReplayBindings, env: *ModelEnv) void {
        assert(env.cells.items.len == env.cells_frozen);
        assert(env.scopes.items.len == env.scopes_frozen);
        assert(env.lazy_fns.items.len == env.lazy_frozen);
        env.cells.appendSliceAssumeCapacity(self.cells.items);
        env.scopes.appendSliceAssumeCapacity(self.scopes.items);
        env.lazy_fns.appendSliceAssumeCapacity(self.lazy_fns.items);
    }

    fn deinit(self: *ReplayBindings, gpa: std.mem.Allocator) void {
        assert(self.cells.items.len == 0 or self.cells.items[0].name != invalid);
        assert(self.scopes.items.len == 0 or self.scopes.items[0].root != invalid);
        self.cells.deinit(gpa);
        self.scopes.deinit(gpa);
        self.lazy_fns.deinit(gpa);
    }
};

const max_general_workers = fpset_mod.max_general_workers;
const worker_spin_limit: u32 = 64;
const parallel_frontier_min_default: u32 = 512;
const parallel_packed_level_min: u32 = 1024;
const parallel_packed_spawn_min: u32 = 4096;
const parallel_packed_large_frontier: u32 = 32_768;
const parallel_packed_large_level: u32 = 8_192;
const parallel_commit_min_staged: usize = 4096;

const ThreadGate = spin_barrier.ThreadGate;
const SpinBarrier = spin_barrier.SpinBarrier;

const AtomicLevelSet = frontier_mod.AtomicLevelSet;

const PendingSucc = struct {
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

const PackedPendingSucc = struct {
    ordinal: u32,
    ai: i32,
    old_id: u32 = no_parent,
    fp_slot: u32,
    row_start: u32,
    has_local_leaf: bool,
    fp: value.Fp128,
    acc: value.Fp128,
};

const PackedOldEdge = struct {
    to: u32,
    ai: i32,
};

const PendingParent = struct {
    sid: u32,
    gen_count: u32,
    succ_start: u32,
    succ_len: u32,
    old_start: u32 = 0,
    old_len: u32 = 0,
    por_ample: bool = false,
};

const ChunkMeta = struct {
    worker_id: u16 = 0,
    parent_start: u32 = 0,
    parent_count: u32 = 0,
    won_count: u32 = 0,
    gen_count: u64 = 0,
    dst_offset: u32 = 0,
    edge_count: u32 = 0,
    edge_offset: usize = 0,
};

const StageSlot = struct {
    val: ValueId = none,
    epoch: u32 = 0,
};

const StageFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

const PermFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

const max_flat_curr_stage: u32 = 4_000_000;

/// Evaluation, action-expansion and symmetry-permutation methods whose bodies are identical for
/// the serial `Checker` and the parallel `GeneralWorker`; each struct re-exports them as methods.
const SharedEval = struct {
    inline fn perm_maps(self: anytype) []const PermMap {
        const maps = if (comptime @TypeOf(self.perms) == []const PermMap)
            self.perms
        else
            self.perms.items;
        assert(maps.len <= sym_group_max);
        assert(self.env.frozen);
        return maps;
    }

    inline fn flat_perm_list(self: anytype) []const FlatPerm {
        const list = if (comptime @TypeOf(self.flat_perms) == []const FlatPerm)
            self.flat_perms
        else
            self.flat_perms.items;
        assert(list.len <= perm_maps(self).len);
        assert(self.env.frozen);
        return list;
    }

    /// Incremental clause evaluation is skipped under `continue_on_error`; workers never run
    /// in that mode (`parallel_ok` rejects it), so they always allow it.
    inline fn inc_eval_allowed(self: anytype) bool {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        if (comptime @hasField(Self, "opts")) return !self.opts.continue_on_error;
        return true;
    }

    fn eval_view(self: anytype, v: Pred, input: []const ValueId) value.Error!ValueId {
        assert(input.len == self.n);
        assert(v.node != invalid);
        const cm = &self.env.compiled;
        if (cm.view) |cv| {
            if (cv.entry != general_ir.invalid_pc and cv.source_node == v.node) {
                const res = try self.vm.eval_val(cm, cv.entry, self.env, input, null);
                switch (res) {
                    .ok => |val| return val,
                    .fallback, .eval_failed => {},
                }
            }
        }
        self.eval_fallbacks += 1;
        return self.env.eval_value(v, input, null);
    }

    fn eval_compiled_pred(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(cur.len == self.n);
        if (cp) |c| {
            const cm = &self.env.compiled;
            const can_memo = nxt == null and c.source_node == p.node and
                c.masks_closed and c.is_pure_total and c.read_cur_mask != 0;
            if (c.entry != general_ir.invalid_pc and c.source_node == p.node) {
                const res = if (can_memo)
                    try self.vm.eval_bool_memo(cm, c.entry, self.env, cur, c.read_cur_mask)
                else
                    try self.vm.eval_bool(cm, c.entry, self.env, cur, nxt);
                switch (res) {
                    .ok => |b| return b,
                    .fallback, .eval_failed => {},
                }
            }
            if (can_memo) {
                const pr = try self.vm.probe_ast_inv_memo(
                    cm,
                    p.node,
                    &self.env.pool,
                    cur,
                    c.read_cur_mask,
                );
                if (pr.hit) |b| return b;
                self.eval_fallbacks += 1;
                const b = try self.env.eval_pred(p, cur, null);
                if (pr.active) self.vm.store_ast_inv_memo(cm, p.node, pr, b);
                return b;
            }
        }
        self.eval_fallbacks += 1;
        return self.env.eval_pred(p, cur, nxt);
    }

    fn eval_pred_unpacked_inc(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
        dirty: u64,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(cur.len == self.n);
        if (nxt == null and s_row != null and inc_eval_allowed(self)) {
            if (cp) |ci| {
                if (ci.source_node == p.node and ci.masks_closed and ci.is_pure_total) {
                    if (ci.all_covered) return true;
                    if ((dirty & ci.read_cur_mask) == 0) return true;
                    if (ci.clause_len > 0) {
                        const r = try eval_clauses_unpacked(
                            &self.vm,
                            self.env,
                            ci,
                            s_row.?,
                            cur,
                            dirty,
                        );
                        if (r == .hold) return true;
                        if (r == .violated) return false;
                    }
                }
            }
        }
        return self.eval_compiled_pred(p, cp, cur, nxt);
    }

    fn all_hold_compiled(
        self: anytype,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        const dirty: u64 = if (nxt == null and s_row != null and inc_eval_allowed(self))
            unpacked_dirty_mask(s_row.?, cur, null)
        else
            std.math.maxInt(u64);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (!try self.eval_pred_unpacked_inc(p, cp, cur, nxt, s_row, dirty)) return false;
        }
        return true;
    }

    inline fn expand_action_into(
        self: anytype,
        ai: u32,
        cur: []const ValueId,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
        count_fallback: bool,
    ) value.Error!void {
        assert(cur.len == self.n);
        assert(ai < self.env.actions.items.len);
        const env = self.env;
        const cm = &env.compiled;
        const ca = cm.actions[ai];
        if (ca.index_var != general_ir.invalid_u16) {
            if (try general_ir.VmExec.dispatch_skip(ca, &env.pool, cur)) return;
        }
        var handled = false;
        if (ca.fast_body_entry != general_ir.invalid_pc) {
            const ar = try self.vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                cur,
                self.n,
                rows,
                acts,
                ai,
            );
            handled = ar == .done;
        } else if (ca.guard_entry != general_ir.invalid_pc) {
            const gr = try self.vm.eval_bool(cm, ca.guard_entry, env, cur, null);
            if (gr == .ok and !gr.ok) return;
        }
        if (!handled) {
            if (count_fallback) self.eval_fallbacks += 1;
            try env.eval_next_one(ai, cur, rows, acts);
        }
    }

    fn expand_one_action(
        self: anytype,
        ai: u32,
        cur: []const ValueId,
        record_ords: bool,
    ) value.Error!void {
        const before = self.acts.items.len;
        try expand_action_into(self, ai, cur, &self.rows, &self.acts, true);
        if (record_ords) {
            const added = self.acts.items.len - before;
            try self.por_ords.ensureUnusedCapacity(self.gpa, added);
            for (0..added) |ord| self.por_ords.appendAssumeCapacity(@intCast(ord));
        }
    }

    fn fingerprint_full_with(
        self: anytype,
        ck: *const Checker,
        r: []const ValueId,
        seed_perm: u32,
    ) value.Error!Checker.StateKey {
        assert(r.len == self.n);
        assert(r.len <= std.math.maxInt(u32));
        if (self.direct_sym.active() and !ck.exact_keys_active() and
            self.env.view == null and !ck.opts.force_zero_fp)
        {
            if (try self.direct_sym.canonical_fp(self, r)) |fp| {
                return .{ .fp = fp };
            }
        }
        var best_perm: u32 = 0;
        const input = if (self.direct_sym.active())
            try self.direct_sym.canonicalize(self, r)
        else if (perm_maps(self).len > 0)
            try self.canonical(r, seed_perm, &best_perm)
        else
            r;
        if (self.env.view) |v| {
            const vv = try self.eval_view(v, input);
            const term = var_term128(0, try Checker.fingerprint_value(&self.env.pool, vv));
            const fp = if (ck.opts.force_zero_fp) value.Fp128.zero else mix128(term);
            return .{ .fp = fp, .best_perm = best_perm, .view_val = vv };
        }
        var acc: value.Fp128 = .zero;
        for (input, 0..) |x, i| {
            const term = var_term128(@intCast(i), try Checker.fingerprint_value(&self.env.pool, x));
            acc = fp128_add(acc, term);
        }
        const fp = if (ck.opts.force_zero_fp) value.Fp128.zero else mix128(acc);
        return .{
            .fp = fp,
            .acc = acc,
            .best_perm = best_perm,
            .canon_row = if (ck.has_symmetry()) input else &.{},
        };
    }

    fn fingerprint_succ_with(
        self: anytype,
        ck: *const Checker,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
    ) value.Error!Checker.StateKey {
        assert(s.len == self.n);
        assert(t.len == self.n);
        assert(sid < ck.count());
        if (ck.can_delta_fp() and !ck.opts.force_zero_fp) {
            var changed: u32 = 0;
            for (s, t) |sv, tv| {
                if (sv != tv) changed += 1;
            }
            if (changed == 0) {
                const acc = ck.state_acc(sid);
                return .{ .fp = mix128(acc), .acc = acc };
            }
            if (changed * 2 < self.n) {
                var acc = ck.state_acc(sid);
                for (s, t, 0..) |sv, tv, idx| {
                    if (sv == tv) continue;
                    const i: u32 = @intCast(idx);
                    const old_t = var_term128(i, try Checker.fingerprint_value(&self.env.pool, sv));
                    const new_t = var_term128(i, try Checker.fingerprint_value(&self.env.pool, tv));
                    acc = fp128_delta(acc, old_t, new_t);
                }
                return .{ .fp = mix128(acc), .acc = acc };
            }
        }
        if (self.direct_sym.small_m >= 2 and !ck.exact_keys_active() and
            self.env.view == null and !ck.opts.force_zero_fp)
        {
            if (try self.direct_sym.canonical_fp_small_delta(self, sid, s, t)) |fp| {
                return .{ .fp = fp };
            }
        }
        const seed_perm: u32 = if (ck.state_perm.items.len > 0) ck.state_perm.items[sid] else 0;
        return fingerprint_full_with(self, ck, t, seed_perm);
    }

    fn expand_actions(self: anytype, cur: []const ValueId) value.Error!void {
        assert(cur.len == self.n);
        const env = self.env;
        assert(env.compiled.actions.len == env.actions.items.len);
        for (env.actions.items, 0..) |_, ai| {
            try self.expand_one_action(@intCast(ai), cur, false);
        }
    }

    inline fn permuted(self: anytype, id: ValueId, permutation: u32) value.Error!?ValueId {
        assert(id != none);
        assert(permutation < perm_maps(self).len);
        const pool = &self.env.pool;
        const e = pool.get(id);
        return switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => id,
            .tuple, .record, .fcn, .set_enum => if (e.n == 0)
                id
            else
                self.perm_memo.get((@as(u64, permutation) << 32) | id),
            .model_v => blk: {
                if (flat_perm_list(self).len > 0 and !value.ValuePool.is_scratch(id)) {
                    const fp = &flat_perm_list(self)[permutation];
                    for (fp.from_id[0..fp.len], 0..) |fid, idx| {
                        if (fid == id) break :blk fp.to_id[idx];
                    }
                    break :blk id;
                }
                break :blk try self.permuted_model_slow(id, permutation);
            },
            else => self.perm_memo.get((@as(u64, permutation) << 32) | id),
        };
    }

    noinline fn permuted_model_slow(
        self: anytype,
        id: ValueId,
        permutation: u32,
    ) value.Error!ValueId {
        assert(id != none);
        assert(permutation < perm_maps(self).len);
        const pool = &self.env.pool;
        return if (perm_maps(self)[permutation].get(pool.str_of(id))) |to|
            try pool.mk_model(to)
        else
            id;
    }

    fn permute(self: anytype, root: ValueId, permutation: u32) value.Error!ValueId {
        assert(root != none);
        assert(permutation < perm_maps(self).len);
        if (try self.permuted(root, permutation)) |id| return id;
        assert(self.perm_work.items.len == 0);
        try self.perm_work.append(self.gpa, .{ .id = root });
        defer value.truncate_list(&self.perm_work, 0);
        while (self.perm_work.items.len > 0) {
            const top = self.perm_work.items.len - 1;
            const fr = self.perm_work.items[top];
            if (!fr.expanded) {
                if (try self.permuted(fr.id, permutation) != null) {
                    value.truncate_list(&self.perm_work, top);
                    continue;
                }
                const src = if (self.env.pool.is_fcn_like(fr.id))
                    fr.id
                else
                    try self.env.pool.elems(fr.id);
                self.perm_work.items[top].src = src;
                self.perm_work.items[top].expanded = true;
                if (try self.permute_push_children(src, permutation)) continue;
            }
            const cur = self.perm_work.items[top];
            const image = try self.permute_build(cur.src, permutation);
            const key = (@as(u64, permutation) << 32) | cur.id;
            try self.perm_memo.put(self.gpa, key, image);
            value.truncate_list(&self.perm_work, top);
        }
        return (try self.permuted(root, permutation)).?;
    }

    inline fn perm_idx_lookup(
        self: anytype,
        _: *const value.ValuePool,
        id: ValueId,
        permutation: u32,
    ) value.Error!?ValueId {
        return self.permuted(id, permutation);
    }

    inline fn permute_push_kids(
        target: anytype,
        src: ValueId,
        ctx: anytype,
        arg: anytype,
        comptime lookup: anytype,
    ) value.Error!bool {
        const pool = &target.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        const kids = StoredValue.kid_count(e);
        const first = if (e.tag == .record) e.n else 0;
        assert(first <= kids);
        const before = target.perm_work.items.len;
        for (pool.kids_slice(src)[first..kids]) |child| {
            switch (pool.tag(child)) {
                .bool_v, .int_v, .str_v, .interval, .model_v => continue,
                else => {},
            }
            if (try lookup(ctx, pool, child, arg) == null) {
                try target.perm_work.append(target.gpa, .{ .id = child });
            }
        }
        return target.perm_work.items.len != before;
    }

    inline fn permute_build_with(
        target: anytype,
        src: ValueId,
        ctx: anytype,
        arg: anytype,
        comptime sort_model_sets: bool,
        comptime lookup: anytype,
    ) value.Error!ValueId {
        const pool = &target.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        var unchanged = true;
        try target.perm_values.resize(target.gpa, e.n);
        const values = target.perm_values.items;
        const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        const src_vals = pool.kids_slice(src)[start .. start + e.n];
        for (values, src_vals) |*item, orig| {
            item.* = (try lookup(ctx, pool, orig, arg)).?;
            unchanged = unchanged and item.* == orig;
        }
        if (e.tag == .fcn) {
            try target.perm_keys.resize(target.gpa, e.n);
            var same_keys = true;
            for (target.perm_keys.items, pool.kids_slice(src)[0..e.n]) |*key, orig| {
                key.* = (try lookup(ctx, pool, orig, arg)).?;
                same_keys = same_keys and key.* == orig;
            }
            if (same_keys and unchanged) return src;
            const keys = target.perm_keys.items;
            if (same_keys or (sort_model_sets and try_sort_model_pairs(pool, keys, values))) {
                return pool.mk_fcn_sorted(.scratch, keys, values);
            }
            return pool.mk_fcn_pairs(keys, values);
        }
        if (unchanged) return src;
        return switch (e.tag) {
            .tuple => pool.mk_tuple(values),
            .set_enum => if (sort_model_sets and e.b == 0 and
                try_sort_model_pairs(pool, values, null))
                pool.mk_set_sorted(.scratch, values)
            else
                pool.mk_set(values),
            .record => blk: {
                try target.perm_keys.resize(target.gpa, e.n);
                @memcpy(target.perm_keys.items, pool.kids_slice(src)[0..e.n]);
                break :blk pool.mk_record_sorted(.scratch, target.perm_keys.items, values);
            },
            else => unreachable,
        };
    }

    fn permute_push_children(self: anytype, src: ValueId, permutation: u32) value.Error!bool {
        return permute_push_kids(self, src, self, permutation, perm_idx_lookup);
    }

    fn permute_build(self: anytype, src: ValueId, permutation: u32) value.Error!ValueId {
        assert(permutation < perm_maps(self).len);
        return permute_build_with(self, src, self, permutation, true, perm_idx_lookup);
    }

    fn permute_build_fcn(
        self: anytype,
        src: ValueId,
        permutation: u32,
        same_values: bool,
    ) value.Error!ValueId {
        _ = same_values;
        return permute_build(self, src, permutation);
    }

    fn try_perm_lazy(self: anytype, base: []const ValueId, perm_idx: u32) value.Error!bool {
        assert(base.len == self.n);
        assert(perm_idx < perm_maps(self).len);
        const order = self.perm_order.items;
        const pool = &self.env.pool;
        for (order, 0..) |slot, k| {
            const v = try self.permute(base[slot], perm_idx);
            self.perm_candidate.items[slot] = v;
            const b = self.perm_best.items[slot];
            if (v == b and pool.get(v).deep) continue;
            const cmp = try pool.value_cmp(v, b);
            if (cmp == .gt) return false;
            if (cmp == .lt) {
                for (order[k + 1 ..]) |rem| {
                    self.perm_candidate.items[rem] = try self.permute(base[rem], perm_idx);
                }
                std.mem.swap(std.ArrayList(ValueId), &self.perm_best, &self.perm_candidate);
                return true;
            }
        }
        return false;
    }

    fn canonical(
        self: anytype,
        base: []const ValueId,
        seed_perm: u32,
        out_perm: *u32,
    ) value.Error![]const ValueId {
        assert(base.len == self.n);
        assert(perm_maps(self).len > 0);
        try self.perm_best.resize(self.gpa, base.len);
        @memcpy(self.perm_best.items, base);
        try self.perm_candidate.resize(self.gpa, base.len);
        try self.perm_order.resize(self.gpa, base.len);
        for (self.perm_order.items, 0..) |*i, k| i.* = @intCast(k);
        self.canonical_order(base);
        var best_p: u32 = 0;
        if (seed_perm > 0 and seed_perm - 1 < perm_maps(self).len) {
            if (try self.try_perm_lazy(base, seed_perm - 1)) best_p = seed_perm;
        }
        for (0..perm_maps(self).len) |i| {
            if (i + 1 == seed_perm) continue;
            if (try self.try_perm_lazy(base, @intCast(i))) best_p = @intCast(i + 1);
        }
        out_perm.* = best_p;
        return self.perm_best.items;
    }

    fn canonical_order(self: anytype, base: []const ValueId) void {
        const order = self.perm_order.items;
        assert(order.len == base.len);
        assert(base.len == self.n);
        if (order.len <= 64) {
            var weights: [64]u64 = undefined;
            for (base, 0..) |v, idx| weights[idx] = self.weight(v);
            var i: usize = 1;
            while (i < order.len) : (i += 1) {
                const slot = order[i];
                const cost = weights[slot];
                var j = i;
                while (j > 0 and weights[order[j - 1]] > cost) : (j -= 1) {
                    order[j] = order[j - 1];
                }
                order[j] = slot;
            }
            return;
        }
        var i: usize = 1;
        while (i < order.len) : (i += 1) {
            const slot = order[i];
            const cost = self.weight(base[slot]);
            var j = i;
            while (j > 0 and self.weight(base[order[j - 1]]) > cost) : (j -= 1) {
                order[j] = order[j - 1];
            }
            order[j] = slot;
        }
    }

    /// Runs the compiled predicate on packed slots; null means the AST fallback must decide.
    inline fn first_false_compiled_idx(
        self: anytype,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
        pins_action: ?general_ir.CompiledAction,
        allow_dirty_skip: bool,
        which: ?*usize,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        const dirty: u64 = if (nxt == null and s_row != null and allow_dirty_skip)
            unpacked_dirty_mask(s_row.?, cur, pins_action)
        else
            std.math.maxInt(u64);
        for (preds, 0..) |p, k| {
            if (which) |wp| wp.* = k;
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (!try self.eval_pred_unpacked_inc(p, cp, cur, nxt, s_row, dirty)) return true;
        }
        return false;
    }

    inline fn eval_pred_packed_with(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
        cur_buf: *[packed_row.max_vars]ValueId,
        nxt_buf: *[packed_row.max_vars]ValueId,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(pctx.schema.active);
        if (try self.eval_packed_compiled(p, cp, packed_entry, pctx)) |b| return b;
        const cur_row = try materialize_row_buf(
            pctx.schema,
            pctx.leaves,
            pctx.wbuf,
            &self.env.pool,
            pctx.cur_slots,
            cur_buf,
        );
        const nxt_row: ?[]const ValueId = if (pctx.nxt_slots) |ns|
            try materialize_row_buf(
                pctx.schema,
                pctx.leaves,
                pctx.wbuf,
                &self.env.pool,
                ns,
                nxt_buf,
            )
        else
            null;
        self.eval_fallbacks += 1;
        return self.env.eval_pred(p, cur_row, nxt_row);
    }

    inline fn first_false_packed_idx(
        self: anytype,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        packed_entries: []const u32,
        pred_slot_masks: []const packed_row.SlotMask,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        range_cache: ?*const packed_row.LeafRangeCache,
        pred_cache: ?*const LeafPredCache,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
    ) value.Error!?usize {
        assert(preds.len <= std.math.maxInt(u32));
        assert(pctx.schema.active);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            const pe = if (k < packed_entries.len) packed_entries[k] else general_ir.invalid_pc;
            const pm: ?packed_row.SlotMask = if (k < pred_slot_masks.len)
                pred_slot_masks[k]
            else
                null;
            if (try eval_pred_packed_inc_fast(
                self,
                p,
                cp,
                pctx,
                s_slots,
                pm,
                range_cache,
                pred_cache,
                changed_mask,
                dirty_mask,
            )) |ok| {
                if (!ok) return k;
                continue;
            }
            if (@TypeOf(self) == *GeneralWorker) {
                if (!try self.eval_compiled_pred_packed(p, cp, pe, pctx)) return k;
            } else {
                if (!try self.eval_pred_packed_master(p, cp, pe, pctx)) return k;
            }
        }
        return null;
    }

    inline fn compute_packed_delta_key(
        self: anytype,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        sym_plan: *const PackedSymPlan,
        wbuf: ?*const packed_row.WorkerLeafBuf,
        lsym: ?*const WorkerLocalSym,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
    ) BfsError!struct { key: PackedFpKey, cm: u64, dmask: packed_row.SlotMask } {
        assert(s_slots.len == schema.total_slots);
        assert(t_slots.len == s_slots.len);
        if (sym_plan.active) {
            const od = try self.direct_sym.packed_orbit_delta_fp(
                self.gpa,
                schema,
                sym_plan,
                lsym,
                sid,
                s_slots,
                t_slots,
            );
            return .{
                .key = .{ .fp = od.fp, .acc = .zero },
                .cm = od.changed_mask,
                .dmask = od.dirty_mask,
            };
        }
        const sf = packed_row.slot_fp_delta(schema, leaves, wbuf, s_slots, t_slots, cur_acc);
        return .{
            .key = .{ .fp = mix128(sf.acc), .acc = sf.acc },
            .cm = sf.changed_mask,
            .dmask = sf.dirty_mask,
        };
    }

    inline fn packed_exp_res(comptime is_master: bool) type {
        return if (is_master) Checker.MasterExpRes else bool;
    }

    inline fn packed_exp_err(comptime is_master: bool) type {
        return if (is_master) BfsError else value.Error;
    }

    inline fn packed_exp_ok(comptime is_master: bool) packed_exp_res(is_master) {
        return if (is_master) .ok else true;
    }

    inline fn packed_exp_mismatch(comptime is_master: bool) packed_exp_res(is_master) {
        return if (is_master) .shape_mismatch else false;
    }

    inline fn record_packed_mismatch(self: anytype, mask: u64) void {
        if (@TypeOf(self) != *Checker) self.packed_shape_mismatch = true;
        self.packed_mismatch_mask |= mask;
    }

    const PackedExpCtx = struct {
        ck: *const Checker,
        cm: *const general_ir.CompiledModel,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        stutter_out: *u32,
    };

    inline fn run_actions_packed_loop(
        self: anytype,
        ex: PackedExpCtx,
        p_entries: []const u32,
        n_acts: usize,
        bp: ?*general_ir.VmExec.PackedActionBatch,
    ) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
        const is_master = @TypeOf(self) == *Checker;
        if (n_acts <= 64) {
            var active = ex.ck.packed_dispatch.compute_active_mask(ex.cur_slots, n_acts);
            if (bp) |b| if (general_ir.VmExec.batch_has_native_loop(b) and p_entries.len > 0) {
                return run_native_action_batch_core(self, ex, p_entries, b, &active);
            };
            while (active != 0) {
                const ai: usize = @intCast(@ctz(active));
                active &= active - 1;
                const r = try run_one_action_packed_core(self, ex, p_entries, ai, bp);
                if (if (is_master) r != .ok else !r) return r;
            }
            return packed_exp_ok(is_master);
        }
        for (0..n_acts) |ai| {
            if (ex.ck.packed_dispatch.should_skip(ai, ex.cur_slots)) continue;
            const r = try run_one_action_packed_core(self, ex, p_entries, ai, bp);
            if (if (is_master) r != .ok else !r) return r;
        }
        return packed_exp_ok(is_master);
    }

    fn expand_actions_packed_core(
        self: anytype,
        ex: PackedExpCtx,
    ) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
        assert(ex.ck.packed_active);
        assert(ex.cur_slots.len == ex.ck.packed_schema.total_slots);
        var batch_opt = self.vm.prepare_action_batch(
            ex.cm,
            self.env,
            ex.pctx,
            self.n,
            &self.acts,
            ex.ck.can_fast_stutter(),
        );
        const bp: ?*general_ir.VmExec.PackedActionBatch = if (batch_opt != null)
            &batch_opt.?
        else
            null;
        return run_actions_packed_loop(
            self,
            ex,
            ex.ck.packed_code.action_entries,
            self.env.actions.items.len,
            bp,
        );
    }

    fn run_native_action_batch_core(
        self: anytype,
        ex: PackedExpCtx,
        p_entries: []const u32,
        bp: *general_ir.VmExec.PackedActionBatch,
        active: *u64,
    ) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
        const is_master = @TypeOf(self) == *Checker;
        assert(ex.ck.packed_active);
        assert(p_entries.len > 0);
        while (active.* != 0) {
            const res = try general_ir.VmExec.exec_action_batch_mask(
                bp,
                p_entries,
                active,
                ex.stutter_out,
            );
            const r = switch (res) {
                .done => return packed_exp_ok(is_master),
                .uncompiled_ai => |ai| try run_one_action_packed_core(self, ex, p_entries, ai, bp),
                .fallback_ai => |ai| blk: {
                    if (ex.pctx.shape_mismatch) {
                        record_packed_mismatch(self, ex.pctx.mismatch_var_mask);
                        return packed_exp_mismatch(is_master);
                    }
                    break :blk try expand_action_packed_fb_core(self, ex, ai);
                },
                .eval_failed => try expand_action_packed_fb_core(self, ex, bp.vm.jit_ctx.action_id),
            };
            if (if (is_master) r != .ok else !r) return r;
        }
        return packed_exp_ok(is_master);
    }

    inline fn run_one_action_packed_core(
        self: anytype,
        ex: PackedExpCtx,
        p_entries: []const u32,
        ai: usize,
        bp_opt: ?*general_ir.VmExec.PackedActionBatch,
    ) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
        const is_master = @TypeOf(self) == *Checker;
        assert(ai < ex.cm.actions.len);
        assert(ex.ck.packed_active);
        const entry = if (ai < p_entries.len) p_entries[ai] else ex.cm.actions[ai].fast_body_entry;
        if (entry != general_ir.invalid_pc) {
            const ar = if (bp_opt) |bp|
                try general_ir.VmExec.exec_action_batch_one(bp, entry, @intCast(ai), ex.stutter_out)
            else
                try self.vm.exec_action_packed(
                    ex.cm,
                    entry,
                    self.env,
                    ex.pctx,
                    self.n,
                    &self.acts,
                    @intCast(ai),
                );
            if (ex.pctx.shape_mismatch) {
                record_packed_mismatch(self, ex.pctx.mismatch_var_mask);
                return packed_exp_mismatch(is_master);
            }
            if (ar == .done) return packed_exp_ok(is_master);
        }
        return expand_action_packed_fb_core(self, ex, @intCast(ai));
    }

    noinline fn expand_action_packed_fb_core(
        self: anytype,
        ex: PackedExpCtx,
        ai: u32,
    ) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
        if (@TypeOf(self) == *Checker) {
            return self.expand_action_packed_master_fb(ex.sid, ai, ex.cur_slots, ex.interner);
        }
        return self.expand_action_packed_fallback(ex.ck, ai, ex.cur_slots, ex.interner);
    }

    fn pack_fb_rows_core(
        self: anytype,
        ck: *const Checker,
        sid: u32,
        acts_before: usize,
        interner: packed_row.LeafInterner,
    ) packed_exp_err(@TypeOf(self) == *Checker)!packed_exp_res(@TypeOf(self) == *Checker) {
        const is_master = @TypeOf(self) == *Checker;
        assert(ck.packed_active);
        assert(self.acts.items.len >= acts_before);
        const added = self.acts.items.len - acts_before;
        const stride: usize = ck.packed_schema.total_slots;
        const n = self.n;
        var k: usize = 0;
        while (k < added) : (k += 1) {
            const dst_start = self.packed_rows.items.len;
            try self.packed_rows.resize(self.gpa, dst_start + stride);
            const dst = self.packed_rows.items[dst_start..][0..stride];
            const r = self.rows.items[k * n .. (k + 1) * n];
            var vi: u16 = 0;
            while (vi < n) : (vi += 1) {
                const st = ck.packed_schema.var_slot_start[vi];
                const cnt = ck.packed_schema.var_slot_count[vi];
                packed_row.pack_node(
                    &ck.packed_schema,
                    interner,
                    &self.env.pool,
                    ck.packed_schema.var_roots[vi],
                    r[vi],
                    dst[st..][0..cnt],
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ShapeMismatch => {
                        record_packed_mismatch(self, @as(u64, 1) << @intCast(vi));
                        return packed_exp_mismatch(is_master);
                    },
                    error.LeafTableFull => {
                        if (!is_master) self.packed_shape_mismatch = true;
                        return packed_exp_mismatch(is_master);
                    },
                    error.EvalFailed => {
                        if (is_master) {
                            return .{
                                .eval_err = try self.spec_eval_failure(
                                    error.EvalFailed,
                                    "",
                                    sid,
                                    null,
                                    -1,
                                ),
                            };
                        }
                        return error.EvalFailed;
                    },
                };
            }
        }
        return packed_exp_ok(is_master);
    }

    inline fn eval_pred_packed_inc_fast(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        pred_slot_mask: ?packed_row.SlotMask,
        range_cache: ?*const packed_row.LeafRangeCache,
        pred_cache: ?*const LeafPredCache,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
    ) value.Error!?bool {
        const ss = s_slots orelse return null;
        const ci = cp orelse return null;
        if (ci.source_node != p.node or !ci.masks_closed or !ci.is_pure_total) return null;
        if (ci.all_covered or (changed_mask & ci.read_cur_mask) == 0) return true;
        if (pred_slot_mask) |psm| {
            if (packed_row.slot_mask_disjoint(dirty_mask, psm)) return true;
        }
        if (ci.clause_len == 0) return null;
        const r = try eval_clauses_packed(
            &self.vm,
            self.env,
            ci,
            pctx,
            ss,
            range_cache,
            pred_cache,
            changed_mask,
            dirty_mask,
        );
        return switch (r) {
            .hold => true,
            .violated => false,
            .fallback => null,
        };
    }

    inline fn eval_packed_compiled(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
    ) value.Error!?bool {
        assert(p.node != invalid);
        assert(pctx.schema.active);
        if (cp) |ci| {
            const entry = if (pctx.code != null and packed_entry != general_ir.invalid_pc)
                packed_entry
            else
                ci.entry;
            if (ci.source_node == p.node and entry != general_ir.invalid_pc) {
                var saved_code: ?[]const general_ir.Inst = null;
                var saved_spans: ?[]const ast.NodeId = null;
                if (pctx.code != null and packed_entry == general_ir.invalid_pc) {
                    saved_code = pctx.code;
                    saved_spans = pctx.spans;
                    pctx.code = null;
                    pctx.spans = null;
                }
                defer if (saved_code != null) {
                    pctx.code = saved_code;
                    pctx.spans = saved_spans;
                };
                const res = try self.vm.eval_pred_packed_auto(
                    &self.env.compiled,
                    ci,
                    entry,
                    self.env,
                    pctx,
                );
                switch (res) {
                    .ok => |b| return b,
                    .fallback, .eval_failed => {},
                }
            }
        }
        return null;
    }
};

const GeneralWorker = struct {
    gpa: std.mem.Allocator,
    env_storage: ModelEnv,
    env: *ModelEnv,
    n: u32,
    vm: general_ir.VmExec = .{},
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    stutter_count: u32 = 0,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(Checker.StateKey) = .empty,
    perms: []const PermMap = &.{},
    flat_perms: []const FlatPerm = &.{},
    direct_sym: DirectSym = .{},
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    kept_arena: ValueArena = .{},
    staged_rows: std.ArrayList(ValueId) = .empty,
    parents: std.ArrayList(PendingParent) = .empty,
    succs: std.ArrayList(PendingSucc) = .empty,
    stage_work: std.ArrayList(StageFrame) = .empty,
    temp_stage: std.ArrayList(StageSlot) = .empty,
    temp_epoch: u32 = 1,
    curr_stage: std.ArrayList(StageSlot) = .empty,
    curr_epoch: u32 = 1,
    curr_stage_flat: bool = true,
    curr_stage_remap: value.EpochMap(u32, ValueId) = .empty,
    dedup_scratch: ?disk_store.LookupScratch = null,
    packed_rows: std.ArrayList(packed_row.LeafId) = .empty,
    staged_packed: std.ArrayList(packed_row.LeafId) = .empty,
    packed_succs: std.ArrayList(PackedPendingSucc) = .empty,
    packed_old_edges: std.ArrayList(PackedOldEdge) = .empty,
    outdeg: std.ArrayList(u32) = .empty,
    outdeg_count: u32 = 0,
    outdeg_sum: u64 = 0,
    packed_batch: [16]PackedBatchItem = @splat(PackedBatchItem{
        .key = .{ .fp = .zero, .acc = .zero },
        .cm = 0,
        .dmask = packed_row.slot_mask_empty,
    }),
    seen_fp_cache: []value.Fp128 = &.{},
    seen_probes: u32 = 0,
    seen_hits: u32 = 0,
    seen_disabled: bool = false,
    leaf_buf: packed_row.WorkerLeafBuf = .empty,
    local_sym: WorkerLocalSym = .{},
    op_cache: packed_row.WorkerOpCache = .{},
    packed_shape_mismatch: bool = false,
    packed_mismatch_mask: u64 = 0,
    had_table_full: bool = false,
    had_high_deg: bool = false,
    has_shallow: bool = false,
    local_atomic_ins: u32 = 0,
    eval_fallbacks: u64 = 0,
    initialized: bool = false,
    cur_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    mat_cur_buf: [packed_row.max_vars]ValueId = undefined,
    mat_nxt_buf: [packed_row.max_vars]ValueId = undefined,

    const eval_view = SharedEval.eval_view;
    const eval_packed_compiled = SharedEval.eval_packed_compiled;
    const eval_compiled_pred = SharedEval.eval_compiled_pred;
    const eval_pred_unpacked_inc = SharedEval.eval_pred_unpacked_inc;
    const all_hold_compiled = SharedEval.all_hold_compiled;
    const expand_one_action = SharedEval.expand_one_action;
    const expand_actions = SharedEval.expand_actions;
    const permuted = SharedEval.permuted;
    const permuted_model_slow = SharedEval.permuted_model_slow;
    const permute = SharedEval.permute;
    const permute_push_children = SharedEval.permute_push_children;
    const permute_build = SharedEval.permute_build;
    const permute_build_fcn = SharedEval.permute_build_fcn;
    const try_perm_lazy = SharedEval.try_perm_lazy;
    const canonical = SharedEval.canonical;
    pub const canonical_order = SharedEval.canonical_order;

    fn init_in_place(
        self: *GeneralWorker,
        gpa: std.mem.Allocator,
        ck: *const Checker,
    ) BfsError!void {
        assert(ck.env.frozen);
        assert(ck.n == ck.env.var_count());
        self.* = .{
            .gpa = gpa,
            .env_storage = undefined,
            .env = undefined,
            .n = ck.n,
            .perms = ck.perms.items,
            .flat_perms = ck.flat_perms.items,
        };
        self.env = &self.env_storage;
        try ModelEnv.init_worker(&self.env_storage, gpa, ck.env);
        errdefer self.env_storage.deinit_worker();
        if (ck.direct_sym.active()) {
            self.direct_sym = try DirectSym.clone_config(&ck.direct_sym, gpa);
        }
        self.local_sym.flat_mode = ck.packed_sym.flat_active;
        self.initialized = true;
    }

    fn deinit(self: *GeneralWorker) void {
        if (!self.initialized) return;
        assert(self.env == &self.env_storage);
        assert(self.env_storage.is_worker);
        const gpa = self.gpa;
        if (self.dedup_scratch) |*ds| {
            ds.deinit(gpa);
            self.dedup_scratch = null;
        }
        self.kept_arena.deinit(gpa);
        self.leaf_buf.deinit(gpa);
        self.local_sym.deinit(gpa);
        self.direct_sym.deinit(gpa);
        self.vm.deinit(gpa);
        if (self.seen_fp_cache.len > 0) gpa.free(self.seen_fp_cache);
        self.seen_fp_cache = &.{};
        self.perm_memo.deinit(gpa);
        self.curr_stage_remap.deinit(gpa);
        mem_util.deinit_fields(self, gpa);
        self.env_storage.deinit_worker();
        self.initialized = false;
    }

    fn reset_temp_stage(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.temp_epoch != 0);
        self.temp_epoch +%= 1;
        if (self.temp_epoch == 0) {
            @memset(self.temp_stage.items, .{});
            self.temp_epoch = 1;
        }
    }

    fn reserve_packed_level(
        self: *GeneralWorker,
        per_w: usize,
        total_slots: usize,
    ) error{OutOfMemory}!void {
        assert(self.initialized);
        assert(total_slots > 0);
        const want_p = per_w + per_w / 8 + 16;
        if (self.parents.capacity < want_p) {
            try self.parents.ensureTotalCapacityPrecise(self.gpa, want_p);
        }
    }

    fn reset_level(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.env == &self.env_storage);
        self.kept_arena.reset();
        self.leaf_buf.reset();
        self.local_sym.reset();
        self.packed_shape_mismatch = false;
        self.packed_mismatch_mask = 0;
        self.had_table_full = false;
        self.had_high_deg = false;
        self.has_shallow = false;
        self.local_atomic_ins = 0;
        self.outdeg_count = 0;
        self.outdeg_sum = 0;
        if (self.outdeg.items.len > 0) @memset(self.outdeg.items, 0);
        value.truncate_list(&self.staged_rows, 0);
        value.truncate_list(&self.staged_packed, 0);
        value.truncate_list(&self.packed_succs, 0);
        value.truncate_list(&self.packed_old_edges, 0);
        value.truncate_list(&self.parents, 0);
        value.truncate_list(&self.succs, 0);
        value.truncate_list(&self.por_ords, 0);
        value.truncate_list(&self.por_keys, 0);
        value.truncate_list(&self.stage_work, 0);
        self.reset_temp_stage();
        self.direct_sym.begin_level();
        self.curr_epoch +%= 1;
        if (self.curr_epoch == 0) {
            @memset(self.curr_stage.items, .{});
            self.curr_epoch = 1;
        }
        self.curr_stage_remap.clear();
        self.perm_memo.clear();
        self.env.reset_scratch();
    }

    fn weight(self: *const GeneralWorker, v: ValueId) u64 {
        assert(self.initialized);
        assert(v != none);
        return sym_order_weight(&self.env.pool, v);
    }

    inline fn stage_resolved(self: *const GeneralWorker, id: ValueId) ValueId {
        assert(id != none);
        if (!value.ValuePool.is_scratch(id)) return id;
        const slot = id & ~value.scratch_bit;
        const curr_entries = self.env.pool.curr_entries;
        if (slot < curr_entries) {
            if (self.curr_stage_flat) {
                if (slot < self.curr_stage.items.len and
                    self.curr_stage.items[slot].epoch == self.curr_epoch)
                {
                    return self.curr_stage.items[slot].val;
                }
                return none;
            }
            return self.curr_stage_remap.get(slot) orelse none;
        }
        const local = slot - curr_entries;
        if (local < self.temp_stage.items.len and
            self.temp_stage.items[local].epoch == self.temp_epoch)
        {
            return self.temp_stage.items[local].val;
        }
        return none;
    }

    fn stage_put(self: *GeneralWorker, id: ValueId, copy: ValueId) BfsError!void {
        assert(value.ValuePool.is_scratch(id));
        assert(copy != none);
        const slot = id & ~value.scratch_bit;
        const curr_entries = self.env.pool.curr_entries;
        if (slot < curr_entries) {
            if (self.curr_stage_flat) {
                if (slot >= self.curr_stage.items.len) {
                    const old_len = self.curr_stage.items.len;
                    const want = @min(
                        @as(usize, curr_entries),
                        @max(@as(usize, slot) + 1, old_len * 2 + 256),
                    );
                    try self.curr_stage.resize(self.gpa, want);
                    @memset(self.curr_stage.items[old_len..], .{});
                }
                self.curr_stage.items[slot] = .{ .val = copy, .epoch = self.curr_epoch };
                return;
            }
            try self.curr_stage_remap.put(self.gpa, slot, copy);
            return;
        }
        const local = slot - curr_entries;
        if (local >= self.temp_stage.items.len) {
            const old_len = self.temp_stage.items.len;
            const want = @max(@as(usize, local) + 1, old_len * 2 + 256);
            try self.temp_stage.resize(self.gpa, want);
            @memset(self.temp_stage.items[old_len..], .{});
        }
        self.temp_stage.items[local] = .{ .val = copy, .epoch = self.temp_epoch };
    }

    fn stage_source(self: *GeneralWorker, id: ValueId) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(id));
        const pool = &self.env.pool;
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .lazy_fcn, .filter_set => blk: {
                pool.need_serial = true;
                break :blk error.EvalFailed;
            },
            .set_enum => if (e.b != 0) pool.elems(id) else id,
            .cup, .cap, .diff, .union_set => if (e.fin) pool.elems(id) else id,
            else => id,
        };
    }

    inline fn stage_copy_kids(
        self: *const GeneralWorker,
        src_kids: []const ValueId,
        dst_kids: []ValueId,
        comptime allow_missing: bool,
    ) ?bool {
        const pool = &self.env.pool;
        const ar = &self.kept_arena;
        var all_deep = true;
        for (src_kids, dst_kids) |kid_id, *out| {
            const res = self.stage_resolved(kid_id);
            if (allow_missing) {
                if (res == none) return null;
            } else {
                assert(res != none);
            }
            out.* = res;
            const kdeep = if (value.ValuePool.is_scratch(res))
                ar.entries.items[res & ~value.scratch_bit].deep
            else
                pool.get(res).deep;
            all_deep = all_deep and kdeep;
        }
        return all_deep;
    }

    fn stage_try_direct(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
        assert(value.ValuePool.is_scratch(root));
        const pool = &self.env.pool;
        const e0 = pool.get(root);
        if (e0.tag != .tuple and e0.tag != .record and e0.tag != .fcn and
            !(e0.tag == .set_enum and e0.b == 0)) return null;
        const ar = &self.kept_arena;
        assert(ar.entries.items.len == ar.fps.items.len);
        const count = StoredValue.kid_count(e0);
        const first: u32 = if (e0.tag == .record) e0.n else 0;
        const src_kids = pool.kids_slice(root)[0..count];
        if (count > first and self.stage_resolved(src_kids[first]) == none) return null;
        if (ar.entries.items.len >= value.arena_entries_max or
            ar.ids.items.len + count > std.math.maxInt(u32))
        {
            pool.need_serial = true;
            return error.EvalFailed;
        }
        try ar.reserve_one(self.gpa, count);
        const dst_start: u32 = @intCast(ar.ids.items.len);
        const dst = ar.ids.allocatedSlice()[dst_start..][0..count];
        if (first > 0) @memcpy(dst[0..first], src_kids[0..first]);
        const all_deep = self.stage_copy_kids(
            src_kids[first..count],
            dst[first..count],
            true,
        ) orelse return null;
        ar.ids.items.len = dst_start + count;
        var e = e0;
        e.a = dst_start;
        e.deep = all_deep;
        e.prep = true;
        if (!all_deep) self.has_shallow = true;
        const local_idx: u32 = @intCast(ar.entries.items.len);
        ar.entries.appendAssumeCapacity(e);
        ar.fps.appendAssumeCapacity(pool.fp_cached(root));
        ar.enums.appendAssumeCapacity(none);
        const copy: ValueId = local_idx | value.scratch_bit;
        try self.stage_put(root, copy);
        return copy;
    }

    fn stage_value(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
        assert(root != none);
        assert(self.stage_work.items.len == 0);
        if (!value.ValuePool.is_scratch(root)) return root;
        const existing = self.stage_resolved(root);
        if (existing != none) return existing;
        if (try self.stage_try_direct(root)) |direct| return direct;
        if (try self.stage_value_nested(root)) |nested| return nested;
        return self.stage_value_slow(root);
    }

    noinline fn stage_value_nested(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
        assert(value.ValuePool.is_scratch(root));
        assert(self.initialized);
        var work: [16]StageFrame = undefined;
        var wp: usize = 1;
        work[0] = .{ .id = root };
        while (wp > 0) {
            const top = wp - 1;
            const fr = work[top];
            if (!fr.expanded) {
                if (self.stage_resolved(fr.id) != none) {
                    wp = top;
                    continue;
                }
                const src = try self.stage_source(fr.id);
                work[top].src = src;
                work[top].expanded = true;
                if (self.stage_resolved(src) == none) {
                    const pushed = self.stage_push_fixed(src, &work, &wp) orelse return null;
                    if (pushed) continue;
                }
            }
            const cur = work[top];
            const copy = blk: {
                const res = self.stage_resolved(cur.src);
                if (res != none) break :blk res;
                break :blk try self.stage_copy_entry(cur.src);
            };
            try self.stage_put(cur.id, copy);
            if (cur.src != cur.id and value.ValuePool.is_scratch(cur.src)) {
                try self.stage_put(cur.src, copy);
            }
            wp = top;
        }
        return self.stage_resolved(root);
    }

    inline fn stage_push_one_fixed(
        self: *const GeneralWorker,
        id: ValueId,
        work: *[16]StageFrame,
        wp: *usize,
    ) bool {
        if (self.stage_resolved(id) != none) return true;
        if (wp.* >= work.len) return false;
        work[wp.*] = .{ .id = id };
        wp.* += 1;
        return true;
    }

    inline fn stage_push_fixed(
        self: *const GeneralWorker,
        src: ValueId,
        work: *[16]StageFrame,
        wp: *usize,
    ) ?bool {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = wp.*;
        if (count > first) {
            for (pool.kids_slice(src)[first..count]) |c| {
                if (!self.stage_push_one_fixed(c, work, wp)) return null;
            }
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => {
                if (!self.stage_push_one_fixed(e.a, work, wp)) return null;
            },
            .fcn_set, .cup, .cap, .diff => {
                if (!self.stage_push_one_fixed(e.a, work, wp)) return null;
                if (!self.stage_push_one_fixed(e.b, work, wp)) return null;
            },
            else => {},
        }
        return wp.* != before;
    }

    noinline fn stage_value_slow(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(root));
        assert(self.stage_work.items.len == 0);
        try self.stage_work.append(self.gpa, .{ .id = root });
        defer value.truncate_list(&self.stage_work, 0);
        while (self.stage_work.items.len > 0) {
            const top = self.stage_work.items.len - 1;
            const fr = self.stage_work.items[top];
            if (!fr.expanded) {
                if (self.stage_resolved(fr.id) != none) {
                    value.truncate_list(&self.stage_work, top);
                    continue;
                }
                const src = try self.stage_source(fr.id);
                self.stage_work.items[top].src = src;
                self.stage_work.items[top].expanded = true;
                if (self.stage_resolved(src) == none and try self.stage_push_children(src)) {
                    continue;
                }
            }
            const cur = self.stage_work.items[top];
            const copy = blk: {
                const res = self.stage_resolved(cur.src);
                if (res != none) break :blk res;
                break :blk try self.stage_copy_entry(cur.src);
            };
            try self.stage_put(cur.id, copy);
            if (cur.src != cur.id and value.ValuePool.is_scratch(cur.src)) {
                try self.stage_put(cur.src, copy);
            }
            value.truncate_list(&self.stage_work, top);
        }
        return self.stage_resolved(root);
    }

    inline fn stage_push_one_dyn(self: *GeneralWorker, id: ValueId) BfsError!void {
        if (self.stage_resolved(id) == none) try self.stage_work.append(self.gpa, .{ .id = id });
    }

    fn stage_push_children(self: *GeneralWorker, src: ValueId) BfsError!bool {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = self.stage_work.items.len;
        if (count > first) {
            for (pool.kids_slice(src)[first..count]) |c| try self.stage_push_one_dyn(c);
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => try self.stage_push_one_dyn(e.a),
            .fcn_set, .cup, .cap, .diff => {
                try self.stage_push_one_dyn(e.a);
                try self.stage_push_one_dyn(e.b);
            },
            else => {},
        }
        return self.stage_work.items.len != before;
    }

    fn stage_copy_entry(self: *GeneralWorker, src: ValueId) value.Error!ValueId {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const ar = &self.kept_arena;
        assert(ar.entries.items.len == ar.fps.items.len);
        var e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first: u32 = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        if (ar.entries.items.len >= value.arena_entries_max or
            ar.ids.items.len + count > std.math.maxInt(u32))
        {
            pool.need_serial = true;
            return error.EvalFailed;
        }
        try ar.reserve_one(self.gpa, count);
        var all_deep = true;
        if (value.ValuePool.has_kids(e.tag)) {
            const dst_start: u32 = @intCast(ar.ids.items.len);
            const src_kids = pool.kids_slice(src)[0..count];
            const dst = ar.ids.allocatedSlice()[dst_start..][0..count];
            if (first > 0) @memcpy(dst[0..first], src_kids[0..first]);
            all_deep = self.stage_copy_kids(src_kids[first..count], dst[first..count], false).?;
            e.a = dst_start;
            ar.ids.items.len = dst_start + count;
        } else {
            switch (e.tag) {
                .subset, .seq_set, .k_subset => e.a = self.stage_resolved(e.a),
                .fcn_set, .cup, .cap, .diff => {
                    e.a = self.stage_resolved(e.a);
                    e.b = self.stage_resolved(e.b);
                },
                else => {},
            }
        }
        stage_set_flags(&e, all_deep);
        if (!e.deep or !e.prep) self.has_shallow = true;
        const local_idx: u32 = @intCast(ar.entries.items.len);
        ar.entries.appendAssumeCapacity(e);
        ar.fps.appendAssumeCapacity(pool.fp_cached(src));
        ar.enums.appendAssumeCapacity(none);
        return local_idx | value.scratch_bit;
    }

    fn stage_set_flags(e: *value.Entry, all_deep: bool) void {
        assert(e.tag != .lazy_fcn);
        assert(e.tag != .filter_set);
        assert(e.n <= std.math.maxInt(u32) / 2);
        switch (e.tag) {
            .tuple, .record, .fcn, .set_enum => {
                if (e.tag == .set_enum and e.b != 0) {
                    e.deep = false;
                    e.prep = true;
                } else {
                    e.deep = all_deep;
                    e.prep = true;
                }
            },
            .interval,
            .subset,
            .seq_set,
            .k_subset,
            .fcn_set,
            .rec_set,
            .cross,
            .cup,
            .cap,
            .diff,
            .union_set,
            => {
                e.deep = false;
                e.prep = false;
            },
            else => {},
        }
    }

    fn stage_row(self: *GeneralWorker, r: []const ValueId) value.Error!u32 {
        assert(r.len == self.n);
        assert(self.stage_work.items.len == 0);
        const start: u32 = @intCast(self.staged_rows.items.len);
        try self.staged_rows.ensureUnusedCapacity(self.gpa, r.len);
        for (r) |v| {
            const sv = if (value.ValuePool.is_scratch(v)) try self.stage_value(v) else v;
            self.staged_rows.appendAssumeCapacity(sv);
        }
        return start;
    }

    fn any_false_compiled(
        self: *GeneralWorker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
        pins_action: ?general_ir.CompiledAction,
    ) value.Error!bool {
        return SharedEval.first_false_compiled_idx(
            self,
            preds,
            compiled,
            cur,
            nxt,
            s_row,
            pins_action,
            true,
            null,
        );
    }

    inline fn fingerprint_full(
        self: *GeneralWorker,
        ck: *const Checker,
        r: []const ValueId,
        seed_perm: u32,
    ) value.Error!Checker.StateKey {
        assert(self.initialized);
        return SharedEval.fingerprint_full_with(self, ck, r, seed_perm);
    }

    inline fn fingerprint_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    ) value.Error!Checker.StateKey {
        _ = ai;
        return SharedEval.fingerprint_succ_with(self, ck, sid, s, t);
    }

    fn probe_frozen(
        self: *GeneralWorker,
        ck: *const Checker,
        r: []const ValueId,
        key: Checker.StateKey,
    ) value.Error!?u32 {
        assert(r.len == self.n);
        assert(self.initialized);
        if (!ck.exact_keys_active()) return ck.fps.get(key.fp);
        var it = ck.fps.probe(key.fp);
        while (it.next()) |stored_id| {
            const eq = if (self.env.view != null)
                try self.env.pool.value_eq(key.view_val, ck.view_keys.items[stored_id])
            else if (ck.has_symmetry())
                try Checker.rows_equal(
                    &self.env.pool,
                    key.canon_row,
                    ck.canon_keys.items[@as(usize, stored_id) * self.n ..][0..self.n],
                )
            else
                try Checker.rows_equal(&self.env.pool, r, ck.row(stored_id));
            if (eq) return stored_id;
        }
        return null;
    }

    const WorkerPorAttempt = enum(u8) { empty_or_c3_fail, committed, failed_parent };

    fn try_worker_por_component(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        full_level_end: u32,
        cur: []const ValueId,
        comp_idx: u16,
    ) value.Error!WorkerPorAttempt {
        assert(cur.len == self.n);
        assert(ck.por_plan.active());
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        value.truncate_list(&self.por_keys, 0);
        for (ck.por_plan.component_actions(comp_idx)) |ai| {
            self.expand_one_action(ai, cur, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .failed_parent,
            };
        }
        if (self.acts.items.len == 0) return .empty_or_c3_fail;
        const n = self.n;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const key = self.fingerprint_succ(ck, sid, cur, t, ai) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
            };
            const hit = self.probe_frozen(ck, t, key) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
            };
            if (hit != null and hit.? < full_level_end) return .empty_or_c3_fail;
            try self.por_keys.append(self.gpa, key);
        }
        const succ_start: u32 = @intCast(self.succs.items.len);
        k = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            if (!try self.check_succ_preds(cur, t, ai, true)) return .failed_parent;
            const ok = try self.stage_pending_succ(
                ck,
                t,
                ai,
                self.por_ords.items[k],
                no_parent,
                no_parent,
                self.por_keys.items[k],
            );
            if (!ok) return .failed_parent;
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @intCast(self.acts.items.len),
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
            .por_ample = true,
        });
        return .committed;
    }

    inline fn process_staged_succs(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        lset: ?*AtomicLevelSet,
        sid: u32,
        cur: []const ValueId,
        comptime use_por_ords: bool,
        extra_gen: u32,
    ) value.Error!bool {
        const succ_start: u32 = @intCast(self.succs.items.len);
        const n = self.n;
        var self_staged = false;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const ord: u32 = if (use_por_ords) self.por_ords.items[k] else @intCast(k);
            if (!try self.process_succ(
                ck,
                afps,
                lset,
                sid,
                cur,
                t,
                ai,
                ord,
                succ_start,
                &self_staged,
            )) {
                return false;
            }
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @as(u32, @intCast(self.acts.items.len)) + extra_gen,
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
            .por_ample = false,
        });
        return true;
    }

    fn process_parent_por(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        full_level_end: u32,
        cur: []const ValueId,
        deadlock: bool,
    ) value.Error!bool {
        assert(cur.len == self.n);
        assert(ck.por_plan.active());
        for (ck.por_plan.ample_order) |comp_idx| {
            switch (try self.try_worker_por_component(ck, sid, full_level_end, cur, comp_idx)) {
                .empty_or_c3_fail => {},
                .committed => return true,
                .failed_parent => return false,
            }
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        for (self.env.actions.items, 0..) |_, ai| {
            self.expand_one_action(@intCast(ai), cur, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
        }
        if (self.acts.items.len == 0 and deadlock) return false;
        return self.process_staged_succs(ck, null, null, sid, cur, true, 0);
    }

    fn process_parent(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        lset: ?*AtomicLevelSet,
        sid: u32,
        full_level_end: u32,
        deadlock: bool,
    ) value.Error!bool {
        assert(sid < ck.count());
        assert(self.initialized);
        defer {
            self.perm_memo.clear();
            self.reset_temp_stage();
            self.env.reset_scratch();
        }
        const cur = ck.row(sid);
        if (ck.por_plan.active()) {
            return self.process_parent_por(ck, sid, full_level_end, cur, deadlock);
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        self.expand_actions(cur) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (self.acts.items.len == 0 and deadlock) return false;
        return self.process_staged_succs(
            ck,
            afps,
            lset,
            sid,
            cur,
            false,
            self.env.cdot_extra_generated,
        );
    }

    fn parent_has_staged(
        self: *const GeneralWorker,
        succ_start: u32,
        old_id: u32,
        fp: value.Fp128,
    ) bool {
        assert(succ_start <= self.succs.items.len);
        const slice = self.succs.items[succ_start..];
        if (slice.len > 32) return false;
        if (old_id != no_parent) {
            for (slice) |ps| if (ps.old_id == old_id) return true;
        } else {
            for (slice) |ps| if (ps.old_id == no_parent and ps.fp.eql(fp)) return true;
        }
        return false;
    }

    fn process_self_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        self_staged: *bool,
    ) value.Error!bool {
        assert(s.len == self.n);
        assert(t.len == self.n);
        assert(sid < ck.count());
        const env = self.env;
        if (env.action_constraints.items.len > 0) {
            const in_model = self.all_hold_compiled(
                env.action_constraints.items,
                env.compiled.action_constraints,
                s,
                t,
                null,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
            if (!in_model) return true;
        }
        if (env.implied_actions.items.len > 0) {
            if (!try self.check_succ_preds(s, t, ai, false)) return false;
        }
        if (!ck.record) return true;
        if (!ck.opts.wants_exact_graph()) {
            if (self_staged.*) return true;
            self_staged.* = true;
        }
        try self.succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = sid,
            .fp = .zero,
            .acc = .zero,
            .best_perm = 0,
            .row_start = 0,
            .view_val = none,
            .canon_start = 0,
        });
        return true;
    }

    fn check_succ_constraints(
        self: *GeneralWorker,
        s: []const ValueId,
        t: []const ValueId,
        in_model: *bool,
    ) value.Error!bool {
        assert(s.len == self.n);
        assert(t.len == self.n);
        assert(in_model.*);
        const env = self.env;
        if (env.constraints.items.len > 0) {
            in_model.* = self.all_hold_compiled(
                env.constraints.items,
                env.compiled.constraints,
                t,
                null,
                s,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        }
        if (in_model.* and env.action_constraints.items.len > 0) {
            in_model.* = self.all_hold_compiled(
                env.action_constraints.items,
                env.compiled.action_constraints,
                s,
                t,
                null,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        }
        return true;
    }

    fn process_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        lset: ?*AtomicLevelSet,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        self_staged: *bool,
    ) value.Error!bool {
        assert(s.len == self.n);
        assert(t.len == self.n);
        assert(sid < ck.count());
        if ((!ck.has_symmetry() or (ck.direct_sym.active() and !ck.record)) and
            ck.env.view == null and !ck.exact_keys_active() and ck.hooks == null and
            std.mem.eql(ValueId, s, t))
        {
            return self.process_self_succ(ck, sid, s, t, ai, ordinal, self_staged);
        }
        var in_model = true;
        if (!try self.check_succ_constraints(s, t, &in_model)) return false;
        var old_id: u32 = no_parent;
        var key: Checker.StateKey = .{ .fp = .zero };
        if (in_model) {
            key = self.fingerprint_succ(ck, sid, s, t, ai) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            if (afps) |af| {
                return self.process_succ_atomic_fp(ck, af, sid, s, t, ai, ordinal, key);
            }
            const hit = self.probe_frozen(ck, t, key) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            old_id = hit orelse no_parent;
        }
        if (in_model and old_id == no_parent) {
            if (lset) |ls| {
                if (ls.active) {
                    return self.process_succ_level_set(
                        ck,
                        ls,
                        sid,
                        s,
                        t,
                        ai,
                        ordinal,
                        succ_start,
                        key,
                    );
                }
            }
        }
        const unseen = !in_model or old_id == no_parent;
        if (!try self.check_succ_preds(s, t, ai, unseen)) return false;
        if (!in_model) return true;
        if (!ck.record and old_id != no_parent) return true;
        if (ck.record and !ck.has_symmetry() and !ck.opts.wants_exact_graph() and
            ck.env.view == null and !ck.exact_keys_active() and old_id != no_parent and
            self.parent_has_staged(succ_start, old_id, key.fp))
        {
            return true;
        }
        return self.stage_pending_succ(ck, t, ai, ordinal, old_id, no_parent, key);
    }

    fn process_succ_atomic_fp(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(!ck.record);
        assert(!ck.exact_keys_active());
        assert(s.len == self.n);
        assert(t.len == self.n);
        switch (afps.atomic_lookup(key.fp, sid)) {
            .old_level => return self.check_succ_preds(s, t, ai, false),
            .cur_level => |cl| {
                if (!try self.check_succ_preds(s, t, ai, false)) return false;
                if (!cl.need_stage) return true;
                return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, cl.slot, key);
            },
            .miss => {},
        }
        if (!try self.check_succ_preds(s, t, ai, true)) return false;
        return switch (afps.atomic_insert_level(key.fp, sid, &self.local_atomic_ins)) {
            .old_level => true,
            .cur_level => |cl| if (!cl.need_stage)
                true
            else
                self.stage_pending_succ(ck, t, ai, ordinal, no_parent, cl.slot, key),
            .inserted => |slot| self.stage_pending_succ(ck, t, ai, ordinal, no_parent, slot, key),
            .table_full => self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key),
        };
    }

    fn process_succ_level_set(
        self: *GeneralWorker,
        ck: *const Checker,
        ls: *AtomicLevelSet,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(ls.active and s.len == self.n);
        assert(t.len == self.n);
        assert((!ck.has_symmetry() or ck.direct_sym.active()));
        assert(self.env.view == null);
        const lh = ls.lookup(key.fp, sid);
        if (lh.hit) {
            if (!try self.check_succ_preds(s, t, ai, false)) return false;
            if (!lh.need_stage) {
                try self.note_seen_succ(ck, key, ai, ordinal, succ_start);
                return true;
            }
            return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key);
        }
        if (!try self.check_succ_preds(s, t, ai, true)) return false;
        if (!ls.insert_ok(key.fp, sid)) {
            try self.note_seen_succ(ck, key, ai, ordinal, succ_start);
            return true;
        }
        return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key);
    }

    /// A successor already in the level set: record its graph edge once per parent, if kept.
    inline fn note_seen_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        key: Checker.StateKey,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
    ) value.Error!void {
        assert(succ_start <= self.succs.items.len);
        assert(self.succs.items.len < no_parent);
        if (!ck.record) return;
        if (!ck.opts.wants_exact_graph() and
            self.parent_has_staged(succ_start, no_parent, key.fp)) return;
        try self.succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = no_parent,
            .fp = key.fp,
            .acc = key.acc,
            .best_perm = key.best_perm,
            .row_start = invalid,
            .view_val = none,
            .canon_start = 0,
        });
    }

    fn check_succ_preds(
        self: *GeneralWorker,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        unseen: bool,
    ) value.Error!bool {
        assert(s.len == self.n);
        assert(t.len == self.n);
        const env = self.env;
        if (unseen) {
            const pins_act: ?general_ir.CompiledAction = if (ai >= 0 and
                @as(usize, @intCast(ai)) < env.compiled.actions.len)
                env.compiled.actions[@intCast(ai)]
            else
                null;
            const bad = self.any_false_compiled(
                env.invariants.items,
                env.compiled.invariants,
                t,
                null,
                s,
                pins_act,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
            if (bad) return false;
        }
        if (env.implied_actions.items.len == 0) return true;
        const bad_act = self.any_false_compiled(
            env.implied_actions.items,
            env.compiled.implied_actions,
            s,
            t,
            null,
            null,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        return !bad_act;
    }

    fn stage_pending_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        old_id: u32,
        fp_slot: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(t.len == self.n);
        assert(old_id == no_parent or ck.record);
        const need_row = old_id == no_parent or (ck.record and ck.has_symmetry());
        const row_start: u32 = if (need_row)
            self.stage_row(t) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            }
        else
            0;
        var view_val: ValueId = none;
        var canon_start: u32 = 0;
        if (old_id == no_parent and ck.exact_keys_active()) {
            if (self.env.view != null) {
                view_val = self.stage_value(key.view_val) catch |err| {
                    return if (err == error.OutOfMemory) error.OutOfMemory else false;
                };
            } else if (ck.has_symmetry()) {
                canon_start = self.stage_row(key.canon_row) catch |err| {
                    return if (err == error.OutOfMemory) error.OutOfMemory else false;
                };
            }
        }
        try self.succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = old_id,
            .fp_slot = fp_slot,
            .fp = key.fp,
            .acc = key.acc,
            .best_perm = key.best_perm,
            .row_start = row_start,
            .view_val = view_val,
            .canon_start = canon_start,
        });
        return true;
    }

    const WorkerInternCtx = struct {
        w: *GeneralWorker,
        leaves: *const packed_row.PackedLeafPool,
    };

    inline fn append_worker_sym_orbit(
        ctx: *WorkerInternCtx,
        comptime ephem: bool,
        pool: *value.ValuePool,
        vid: ValueId,
    ) packed_row.PackError!void {
        if (ctx.w.direct_sym.small_m < 2) return;
        const ok = ctx.w.local_sym.append_orbit(
            ephem,
            ctx.w.gpa,
            &ctx.w.direct_sym,
            pool,
            vid,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.ShapeMismatch,
        };
        if (!ok) return error.ShapeMismatch;
        if (ephem) {
            assert(ctx.w.local_sym.ephem_orbs.items.len == ctx.w.leaf_buf.ephem_fps.items.len);
        } else {
            assert(ctx.w.local_sym.orbs.items.len == ctx.w.leaf_buf.vals.items.len);
        }
    }

    fn intern_leaf_worker_cb(
        ctx_ptr: *anyopaque,
        pool: *value.ValuePool,
        vid: ValueId,
    ) packed_row.PackError!packed_row.LeafId {
        const ctx: *WorkerInternCtx = @ptrCast(@alignCast(ctx_ptr));
        assert(vid != none);
        assert(ctx.w.initialized);
        if (!value.ValuePool.is_scratch(vid) and vid < ctx.leaves.perm_to_leaf.items.len) {
            const lid = ctx.leaves.perm_to_leaf.items[vid];
            if (lid != packed_row.leaf_none) return lid;
        }
        const ev = pool.get(vid);
        if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
            return error.ShapeMismatch;
        }
        const vfp = try pool.value_fp(vid);
        if (try ctx.leaves.lookup_frozen_fp(pool, vid, vfp)) |lid| return lid;
        if (try ctx.w.leaf_buf.find_local(pool, &ctx.w.kept_arena, vid, vfp)) |lid| return lid;
        if (try ctx.w.leaf_buf.find_ephem(pool, vid, vfp)) |lid| return lid;
        if (value.ValuePool.is_scratch(vid) and ctx.w.leaf_buf.ephem_fps.items.len < 256) {
            const lid = try ctx.w.leaf_buf.append_ephem(ctx.w.gpa, vid, vfp);
            try append_worker_sym_orbit(ctx, true, pool, vid);
            return lid;
        }
        const staged = if (value.ValuePool.is_scratch(vid))
            try ctx.w.stage_value(vid)
        else
            vid;
        const lid = try ctx.w.leaf_buf.append_local(ctx.w.gpa, staged, vid, vfp);
        try append_worker_sym_orbit(ctx, false, pool, vid);
        return lid;
    }

    fn eval_compiled_pred_packed(
        self: *GeneralWorker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
    ) value.Error!bool {
        return SharedEval.eval_pred_packed_with(
            self,
            p,
            cp,
            packed_entry,
            pctx,
            &self.mat_cur_buf,
            &self.mat_nxt_buf,
        );
    }

    fn any_false_packed(
        self: *GeneralWorker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        packed_entries: []const u32,
        pred_slot_masks: []const packed_row.SlotMask,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        ck: ?*const Checker,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
    ) value.Error!bool {
        const rc = if (ck) |c| &c.leaf_range_cache else null;
        const pc = if (ck) |c| &c.leaf_pred_cache else null;
        return (try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            pred_slot_masks,
            pctx,
            s_slots,
            rc,
            pc,
            changed_mask,
            dirty_mask,
        )) != null;
    }

    fn expand_actions_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        cur_slots: []const packed_row.LeafId,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(cur_slots.len == ck.packed_schema.total_slots);
        const env = self.env;
        const cm = &env.compiled;
        var ictx: WorkerInternCtx = .{ .w = self, .leaves = &ck.packed_leaves };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&ictx),
            .leaves = &ck.packed_leaves,
            .intern_fn = intern_leaf_worker_cb,
        };
        var pctx = ck.make_pred_pctx(cur_slots, null, &self.leaf_buf, &self.op_cache);
        pctx.interner = interner;
        pctx.out_packed_rows = &self.packed_rows;
        pctx.out_packed_gpa = self.gpa;
        return SharedEval.expand_actions_packed_core(self, .{
            .ck = ck,
            .cm = cm,
            .sid = 0,
            .cur_slots = cur_slots,
            .interner = interner,
            .pctx = &pctx,
            .stutter_out = &self.stutter_count,
        });
    }

    noinline fn expand_action_packed_fallback(
        self: *GeneralWorker,
        ck: *const Checker,
        ai: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(ai < self.env.actions.items.len);
        const cur_row = try materialize_row_buf(
            &ck.packed_schema,
            &ck.packed_leaves,
            &self.leaf_buf,
            &self.env.pool,
            cur_slots,
            &self.mat_cur_buf,
        );
        value.truncate_list(&self.rows, 0);
        const acts_before = self.acts.items.len;
        self.eval_fallbacks += 1;
        try self.env.eval_next_one(ai, cur_row, &self.rows, &self.acts);
        return SharedEval.pack_fb_rows_core(self, ck, 0, acts_before, interner);
    }

    const seen_cache_len: usize = 4096;

    fn ensure_seen_fp_cache(self: *GeneralWorker) BfsError!void {
        assert(self.initialized);
        assert(seen_cache_len & (seen_cache_len - 1) == 0);
        if (self.seen_fp_cache.len != 0) return;
        const buf = try self.gpa.alloc(value.Fp128, seen_cache_len);
        @memset(buf, .zero);
        self.seen_fp_cache = buf;
    }

    inline fn seen_cache_hit(self: *GeneralWorker, fp: value.Fp128) bool {
        assert(self.initialized);
        if (self.seen_disabled or self.seen_fp_cache.len == 0 or fp.is_zero()) return false;
        self.seen_probes += 1;
        const idx = @as(usize, @truncate(fp.lo)) & (seen_cache_len - 1);
        const hit = self.seen_fp_cache[idx].eql(fp);
        if (hit) self.seen_hits += 1;
        if (self.seen_probes >= 2048) {
            if (self.seen_hits * 7 < self.seen_probes) self.seen_disabled = true;
            self.seen_probes = 0;
            self.seen_hits = 0;
        }
        return hit;
    }

    inline fn seen_cache_put(self: *GeneralWorker, fp: value.Fp128) void {
        assert(self.initialized);
        if (self.seen_disabled or self.seen_fp_cache.len == 0 or fp.is_zero()) return;
        const idx = @as(usize, @truncate(fp.lo)) & (seen_cache_len - 1);
        self.seen_fp_cache[idx] = fp;
    }

    fn invalidate_seen_cache(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.seen_fp_cache.len == 0 or self.seen_fp_cache.len == seen_cache_len);
        if (self.seen_fp_cache.len > 0) @memset(self.seen_fp_cache, .zero);
        self.seen_probes = 0;
        self.seen_hits = 0;
        self.seen_disabled = false;
    }

    const PackedBatchItem = struct {
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        seen_cached: bool = false,
    };

    inline fn compute_packed_succ_key(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
    ) BfsError!PackedBatchItem {
        const r = try SharedEval.compute_packed_delta_key(
            self,
            &ck.packed_schema,
            &ck.packed_leaves,
            &ck.packed_sym,
            &self.leaf_buf,
            &self.local_sym,
            sid,
            s_slots,
            t_slots,
            cur_acc,
        );
        return .{ .key = r.key, .cm = r.cm, .dmask = r.dmask };
    }

    fn process_one_batch_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        ls: *AtomicLevelSet,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        item: PackedBatchItem,
        k: usize,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        const stride: usize = ck.packed_schema.total_slots;
        assert(cur_slots.len == stride);
        assert(k < self.acts.items.len);
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        const ai: i32 = @intCast(self.acts.items[k]);
        if (afps) |a| {
            if (ck.record) {
                return self.process_succ_packed_record_atomic(
                    ck,
                    a,
                    sid,
                    cur_slots,
                    t_slots,
                    item.key,
                    item.cm,
                    item.dmask,
                    ai,
                    @intCast(k),
                    succ_start,
                    old_start,
                );
            }
            return self.process_succ_packed(
                ck,
                a,
                sid,
                cur_slots,
                t_slots,
                item.key,
                item.cm,
                item.dmask,
                ai,
                @intCast(k),
                item.seen_cached,
            );
        }
        return self.process_succ_packed_record(
            ck,
            ls,
            sid,
            cur_slots,
            t_slots,
            item.key,
            item.cm,
            item.dmask,
            ai,
            @intCast(k),
            succ_start,
            old_start,
        );
    }

    fn prefetch_fp_lanes(
        self: *const GeneralWorker,
        pf_set: *const FpSet128,
        count: usize,
    ) void {
        assert(count <= self.packed_batch.len);
        assert(pf_set.groups.len == pf_set.group_mask + 1);
        for (self.packed_batch[0..count]) |item| {
            if (item.seen_cached) continue;
            const g: usize = @intCast(item.key.fp.lo & pf_set.group_mask);
            const grp = &pf_set.groups[g];
            const ctrl = load_ctrl(grp, .monotonic);
            const hits = match_tag_any_level(ctrl, tag_byte(item.key.fp));
            if (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                @prefetch(&grp.fps[lane], .{ .rw = .read, .locality = 1, .cache = .data });
            }
        }
    }

    fn process_parent_packed_batch(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        ls: *AtomicLevelSet,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(cur_slots.len == ck.packed_schema.total_slots);
        const stride: usize = ck.packed_schema.total_slots;
        const total = self.acts.items.len;
        const batch_cap: usize = self.packed_batch.len;
        const pf_set: *const FpSet128 = afps orelse &ck.fps;
        const fast_safety = !ck.record and afps != null and ck.pure_state_constraints_only and
            !self.had_table_full;
        const use_seen = fast_safety and !self.seen_disabled;
        if (use_seen and self.seen_fp_cache.len == 0) try self.ensure_seen_fp_cache();
        var base: usize = 0;
        while (base < total) : (base += batch_cap) {
            const count = @min(batch_cap, total - base);
            var n_pf: usize = 0;
            for (0..count) |j| {
                const t_slots = self.packed_rows.items[(base + j) * stride ..][0..stride];
                var item = try self.compute_packed_succ_key(ck, sid, cur_slots, t_slots, cur_acc);
                const is_dup = fast_safety and
                    (item.cm == 0 or (use_seen and self.seen_cache_hit(item.key.fp)));
                if (is_dup) {
                    item.seen_cached = true;
                } else if (count > 1) {
                    const g: usize = @intCast(item.key.fp.lo & pf_set.group_mask);
                    @prefetch(&pf_set.groups[g], .{ .rw = .read, .locality = 0, .cache = .data });
                    n_pf += 1;
                }
                self.packed_batch[j] = item;
            }
            if (n_pf >= 2) self.prefetch_fp_lanes(pf_set, count);
            for (0..count) |j| {
                const ok = try self.process_one_batch_succ(
                    ck,
                    afps,
                    ls,
                    sid,
                    cur_slots,
                    self.packed_batch[j],
                    base + j,
                    succ_start,
                    old_start,
                );
                if (!ok) return false;
            }
        }
        return true;
    }

    fn process_parent_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        ls: *AtomicLevelSet,
        sid: u32,
        deadlock: bool,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(sid < ck.count());
        self.leaf_buf.next_parent();
        var clean_ok = false;
        defer {
            self.leaf_buf.clear_ephem();
            self.local_sym.clear_ephem();
            self.reset_temp_stage();
            if (clean_ok) {
                maybe_reset_packed_scratch_env(self.env);
            } else {
                self.env.reset_scratch();
            }
        }
        const cur_slots = ck.read_packed_row(sid, &self.cur_slots_buf);
        value.truncate_list(&self.packed_rows, 0);
        value.truncate_list(&self.acts, 0);
        self.stutter_count = 0;
        const exp_ok = self.expand_actions_packed(ck, cur_slots) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!exp_ok) return false;
        if (self.acts.items.len + self.stutter_count == 0 and deadlock) return false;
        const succ_start: u32 = @intCast(self.packed_succs.items.len);
        const old_start: u32 = @intCast(self.packed_old_edges.items.len);
        const cur_acc: value.Fp128 = if (ck.packed_sym.active) .zero else ck.state_acc(sid);
        if (!try self.process_parent_packed_batch(
            ck,
            afps,
            ls,
            sid,
            cur_slots,
            cur_acc,
            succ_start,
            old_start,
        )) return false;
        const slen: u32 = @as(u32, @intCast(self.packed_succs.items.len)) - succ_start;
        const olen: u32 = @as(u32, @intCast(self.packed_old_edges.items.len)) - old_start;
        if (olen > 64 or slen > 64) self.had_high_deg = true;
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @as(u32, @intCast(self.acts.items.len)) + self.stutter_count +
                self.env.cdot_extra_generated,
            .succ_start = succ_start,
            .succ_len = slen,
            .old_start = old_start,
            .old_len = olen,
        });
        clean_ok = true;
        return true;
    }

    fn parent_has_old_edge(self: *const GeneralWorker, old_start: u32, old_id: u32) bool {
        assert(old_start <= self.packed_old_edges.items.len);
        const existing = self.packed_old_edges.items[old_start..];
        if (existing.len > 64) return false;
        for (existing) |oe| {
            if (oe.to == old_id) return true;
        }
        return false;
    }

    fn parent_has_staged_fp(self: *const GeneralWorker, succ_start: u32, fp: value.Fp128) bool {
        assert(succ_start <= self.packed_succs.items.len);
        const existing = self.packed_succs.items[succ_start..];
        if (existing.len > 64) return false;
        for (existing) |ps| {
            if (ps.fp.eql(fp)) return true;
        }
        return false;
    }

    fn stage_packed_edge_only(
        self: *GeneralWorker,
        ordinal: u32,
        ai: i32,
        succ_start: u32,
        fp_slot: u32,
        key: PackedFpKey,
    ) BfsError!bool {
        assert(self.initialized);
        assert(succ_start <= self.packed_succs.items.len);
        if (self.parent_has_staged_fp(succ_start, key.fp)) return true;
        try self.packed_succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = no_parent,
            .fp_slot = fp_slot,
            .row_start = invalid,
            .has_local_leaf = false,
            .fp = key.fp,
            .acc = key.acc,
        });
        return true;
    }

    inline fn finish_atomic_succ_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        comptime record: bool,
        afps: *FpSet128,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        const res = afps.atomic_insert_level(key.fp, sid, &self.local_atomic_ins);
        const unseen = res == .inserted or res == .table_full;
        if (res == .table_full) self.had_table_full = true;
        if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, unseen)) {
            return false;
        }
        if (!record and res != .table_full and ck.pure_state_constraints_only) {
            self.seen_cache_put(key.fp);
        }
        return switch (res) {
            .old_level => |old_id| blk: {
                if (record and !self.parent_has_old_edge(old_start, old_id)) {
                    try self.packed_old_edges.append(self.gpa, .{ .to = old_id, .ai = ai });
                }
                break :blk true;
            },
            .cur_level => |cl| if (!cl.need_stage)
                (if (record)
                    self.stage_packed_edge_only(ordinal, ai, succ_start, cl.slot, key)
                else
                    true)
            else
                self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, cl.slot, key),
            .inserted => |slot| self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, slot, key),
            .table_full => self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key),
        };
    }

    fn process_succ_packed_record_atomic(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        assert(ck.record and !ck.packed_sym.active);
        assert(afps.ids.len == afps.capacity());
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == s_slots.len);
        const in_model = (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
            return false;
        if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true);
        return self.finish_atomic_succ_packed(
            ck,
            true,
            afps,
            sid,
            s_slots,
            t_slots,
            key,
            cm,
            dmask,
            ai,
            ordinal,
            succ_start,
            old_start,
        );
    }

    fn process_succ_packed_record(
        self: *GeneralWorker,
        ck: *const Checker,
        ls: *AtomicLevelSet,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        assert(ck.record and ls.active);
        assert(!ck.packed_sym.active);
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == s_slots.len);
        const in_model = (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
            return false;
        if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true);
        if (ck.fps.get(key.fp)) |old_id| {
            if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false)) {
                return false;
            }
            if (!self.parent_has_old_edge(old_start, old_id)) {
                try self.packed_old_edges.append(self.gpa, .{ .to = old_id, .ai = ai });
            }
            return true;
        }
        const lh = ls.lookup(key.fp, sid);
        if (lh.hit) {
            if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false)) {
                return false;
            }
            if (!lh.need_stage) {
                return self.stage_packed_edge_only(ordinal, ai, succ_start, no_parent, key);
            }
            return self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
        }
        if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true)) return false;
        if (!ls.insert_ok(key.fp, sid)) {
            return self.stage_packed_edge_only(ordinal, ai, succ_start, no_parent, key);
        }
        return self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
    }

    const PackedPredGroup = struct {
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        entries: []const u32,
        masks: []const packed_row.SlotMask = &.{},
    };

    inline fn eval_packed_pred_pair_ok(
        self: *GeneralWorker,
        ck: *const Checker,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
        state: PackedPredGroup,
        act: PackedPredGroup,
        comptime err_as_null: bool,
    ) if (err_as_null) BfsError!?bool else value.Error!bool {
        if (state.preds.len > 0) {
            var sctx = ck.make_pred_pctx(t_slots, null, &self.leaf_buf, &self.op_cache);
            const bad = self.any_false_packed(
                state.preds,
                state.compiled,
                state.entries,
                state.masks,
                &sctx,
                s_slots,
                ck,
                changed_mask,
                dirty_mask,
            ) catch |err| return if (err == error.OutOfMemory)
                error.OutOfMemory
            else if (err_as_null)
                null
            else
                false;
            if (bad) return false;
        }
        if (act.preds.len == 0) return true;
        var actx = ck.make_pred_pctx(s_slots, t_slots, &self.leaf_buf, &self.op_cache);
        const bad_act = self.any_false_packed(
            act.preds,
            act.compiled,
            act.entries,
            &.{},
            &actx,
            null,
            null,
            std.math.maxInt(u64),
            packed_row.slot_mask_all,
        ) catch |err| return if (err == error.OutOfMemory)
            error.OutOfMemory
        else if (err_as_null)
            null
        else
            false;
        return !bad_act;
    }

    fn check_constraints_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
    ) BfsError!?bool {
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == ck.packed_schema.total_slots);
        const env = self.env;
        return self.eval_packed_pred_pair_ok(
            ck,
            s_slots,
            t_slots,
            changed_mask,
            dirty_mask,
            .{
                .preds = env.constraints.items,
                .compiled = env.compiled.constraints,
                .entries = ck.packed_code.con_entries,
                .masks = ck.packed_code.con_slot_masks,
            },
            .{
                .preds = env.action_constraints.items,
                .compiled = env.compiled.action_constraints,
                .entries = ck.packed_code.acon_entries,
            },
            true,
        );
    }

    fn try_lookup_seen_before_constraints(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
    ) value.Error!?bool {
        assert(ck.pure_state_constraints_only);
        assert(t_slots.len == ck.packed_schema.total_slots);
        return switch (afps.atomic_lookup(key.fp, sid)) {
            .old_level => blk: {
                self.seen_cache_put(key.fp);
                break :blk true;
            },
            .cur_level => |cl| blk: {
                if (!cl.need_stage) {
                    self.seen_cache_put(key.fp);
                    break :blk true;
                }
                const ok = try self.stage_packed_succ(
                    ck,
                    t_slots,
                    dmask,
                    ai,
                    ordinal,
                    cl.slot,
                    key,
                );
                if (ok) self.seen_cache_put(key.fp);
                break :blk ok;
            },
            .miss => null,
        };
    }

    inline fn check_fast_constraints(
        ck: *const Checker,
        t_slots: []const packed_row.LeafId,
        dmask: packed_row.SlotMask,
    ) ?bool {
        assert(ck.fast_constraints_only);
        assert(t_slots.len == ck.packed_schema.total_slots);
        if (packed_row.slot_mask_disjoint(dmask, ck.fast_con_mask)) return true;
        for (ck.fast_con_slots) |fc| {
            if (!packed_row.slot_mask_has(dmask, fc.slot)) continue;
            const st = LeafPredCache.query(
                &ck.leaf_pred_cache.entries[fc.pred_row],
                t_slots[fc.slot],
            );
            if (st == LeafPredCache.violated) return false;
            if (st != LeafPredCache.hold) return null;
        }
        return true;
    }

    fn process_succ_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        seen_cached: bool,
    ) value.Error!bool {
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == ck.packed_schema.total_slots);
        if (seen_cached) return true;
        if (ck.env.constraints.items.len > 0 and ck.pure_state_constraints_only and
            !ck.fast_constraints_only)
        {
            if (try self.try_lookup_seen_before_constraints(
                ck,
                afps,
                sid,
                t_slots,
                key,
                dmask,
                ai,
                ordinal,
            )) |done| return done;
        }
        const in_model: bool = if (ck.fast_constraints_only)
            check_fast_constraints(ck, t_slots, dmask) orelse
                ((try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
                    return false)
        else
            (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
                return false;
        if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true);
        return self.finish_atomic_succ_packed(
            ck,
            false,
            afps,
            sid,
            s_slots,
            t_slots,
            key,
            cm,
            dmask,
            ai,
            ordinal,
            0,
            0,
        );
    }

    fn check_succ_preds_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
        unseen: bool,
    ) value.Error!bool {
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == ck.packed_schema.total_slots);
        const env = self.env;
        const invs: []const Pred = if (unseen) env.invariants.items else &.{};
        return self.eval_packed_pred_pair_ok(
            ck,
            s_slots,
            t_slots,
            changed_mask,
            dirty_mask,
            .{
                .preds = invs,
                .compiled = env.compiled.invariants,
                .entries = ck.packed_code.inv_entries,
                .masks = ck.packed_code.inv_slot_masks,
            },
            .{
                .preds = env.implied_actions.items,
                .compiled = env.compiled.implied_actions,
                .entries = ck.packed_code.imp_entries,
            },
            false,
        );
    }

    fn promote_ephem_leaf(
        self: *GeneralWorker,
        lid: packed_row.LeafId,
    ) BfsError!?packed_row.LeafId {
        assert((lid & packed_row.ephem_leaf_bit) != 0);
        const ei: usize = lid & packed_row.leaf_idx_mask;
        assert(ei < self.leaf_buf.ephem_live_vals.items.len);
        const prev = self.leaf_buf.ephem_promoted.items[ei];
        if (prev != packed_row.leaf_none) return prev;
        const live = self.leaf_buf.ephem_live_vals.items[ei];
        const vfp = self.leaf_buf.ephem_fps.items[ei];
        const staged = self.stage_value(live) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        };
        const committed = self.leaf_buf.append_local(self.gpa, staged, live, vfp) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        };
        if (self.direct_sym.small_m >= 2) {
            try self.local_sym.promote_ephem(self.gpa, ei, self.direct_sym.small_m);
            assert(self.local_sym.orbs.items.len == self.leaf_buf.vals.items.len);
        }
        self.leaf_buf.ephem_promoted.items[ei] = committed;
        return committed;
    }

    fn stage_packed_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        t_slots: []const packed_row.LeafId,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        fp_slot: u32,
        key: PackedFpKey,
    ) BfsError!bool {
        assert(t_slots.len <= packed_row.max_flat_slots);
        assert(self.initialized);
        const row_start: u32 = @intCast(self.staged_packed.items.len);
        try self.staged_packed.appendSlice(self.gpa, t_slots);
        const dst = self.staged_packed.items[row_start..][0..t_slots.len];
        const raw = &ck.packed_schema.slot_is_raw;
        var has_local = false;
        if (self.leaf_buf.vals.items.len > 0 or self.leaf_buf.ephem_fps.items.len > 0) {
            for (0..4) |wi| {
                var w = dmask[wi];
                while (w != 0) {
                    const si = wi * 64 + @as(usize, @ctz(w));
                    w &= w - 1;
                    const lid = dst[si];
                    if (raw[si] or (lid & packed_row.local_leaf_bit) == 0) continue;
                    has_local = true;
                    if ((lid & packed_row.ephem_leaf_bit) != 0) {
                        dst[si] = (try self.promote_ephem_leaf(lid)) orelse {
                            self.staged_packed.shrinkRetainingCapacity(row_start);
                            return false;
                        };
                    }
                }
            }
        }
        try self.packed_succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .fp_slot = fp_slot,
            .row_start = row_start,
            .has_local_leaf = has_local,
            .fp = key.fp,
            .acc = key.acc,
        });
        return true;
    }

    fn record_outdeg_local(self: *GeneralWorker, fresh: u32) BfsError!void {
        assert(self.initialized);
        assert(fresh <= std.math.maxInt(u32));
        const out = &self.outdeg;
        try tally_outdegree(self.gpa, out, &self.outdeg_count, &self.outdeg_sum, fresh);
    }
};

const tally_outdegree = dispatch_mod.tally_outdegree;
const materialize_row_buf = dispatch_mod.materialize_row_buf;
const PackedFpKey = dispatch_mod.PackedFpKey;
const PackedDispatchTable = dispatch_mod.PackedDispatchTable;
const node_all_direct_leaves = dispatch_mod.node_all_direct_leaves;
const LeafPredCache = dispatch_mod.LeafPredCache;
const eval_clauses_packed = inc_packed_mod.eval_clauses_packed;
const unpacked_dirty_mask = inc_unpacked_mod.unpacked_dirty_mask;
const eval_clauses_unpacked = inc_unpacked_mod.eval_clauses_unpacked;

const WorkerThread = if (builtin.target.os.tag == .freestanding) void else std.Thread;

const PoolTask = enum(u8) {
    expand,
    dedup_disk,
    commit_count_packed,
    commit_scatter_packed,
    commit_count_packed_record,
    commit_scatter_record_states,
    commit_scatter_record_edges,
};

fn encode_store_err(err: disk_store.StoreError) u8 {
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

fn decode_store_err(code: u8) disk_store.StoreError {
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

pub const GeneralWorkerPool = struct {
    gpa: std.mem.Allocator,
    workers: []GeneralWorker,
    threads: [max_general_workers - 1]WorkerThread = undefined,
    thread_count: u32 = 0,
    thread_gate: std.atomic.Value(ThreadGate) = .init(.pending),
    start: SpinBarrier,
    done: SpinBarrier,
    stopping: bool = false,
    task: PoolTask = .expand,
    checker: *const Checker = undefined,
    atomic_fps: ?*FpSet128 = null,
    packed_mode: bool = false,
    shape_mismatch_flag: std.atomic.Value(bool) = .init(false),
    mismatch_var_lo: std.atomic.Value(u32) = .init(0),
    mismatch_var_hi: std.atomic.Value(u32) = .init(0),
    level_start: u32 = 0,
    level_end: u32 = 0,
    full_level_end: u32 = 0,
    chunk_size: u32 = 32,
    num_chunks: u32 = 0,
    deadlock: bool = false,
    chunks: std.ArrayList(ChunkMeta) = .empty,
    level_set: AtomicLevelSet = .{},
    next_chunk: std.atomic.Value(u32) = .init(0),
    min_fail_parent: std.atomic.Value(u32) = .init(no_parent),
    need_serial_flag: std.atomic.Value(bool) = .init(false),
    oom_flag: std.atomic.Value(bool) = .init(false),
    dedup_store: ?*const disk_store.DiskFpStore = null,
    dedup_queries: []const disk_store.BatchQuery = &.{},
    dedup_starts: [disk_store.fp_num_partitions + 1]usize = @splat(0),
    dedup_hits: []bool = &.{},
    next_part: std.atomic.Value(u32) = .init(0),
    dedup_err: std.atomic.Value(u8) = .init(0),
    commit_next_packed: []packed_row.LeafId = &.{},
    commit_next_accs: []value.Fp128 = &.{},
    commit_parent: []u32 = &.{},
    commit_step: []u32 = &.{},
    commit_packed_all: ?*packed_row.PackedRowStore = null,
    commit_state_base: u32 = 0,
    commit_lvl: u32 = 0,
    commit_level: []u32 = &.{},
    commit_act: []i32 = &.{},
    commit_edge_to: []u32 = &.{},
    commit_edge_act: []i32 = &.{},
    commit_edge_deg: []u32 = &.{},

    pub fn create(
        gpa: std.mem.Allocator,
        ck: *const Checker,
        count: u32,
    ) BfsError!*GeneralWorkerPool {
        assert(count >= 1);
        assert(count <= max_general_workers);
        assert(ck.env.frozen);
        const pool = try gpa.create(GeneralWorkerPool);
        errdefer gpa.destroy(pool);
        const workers = try gpa.alloc(GeneralWorker, count);
        errdefer gpa.free(workers);
        for (workers) |*w| w.initialized = false;
        pool.* = .{
            .gpa = gpa,
            .workers = workers,
            .start = SpinBarrier.init(count, ck.env.ctx.io),
            .done = SpinBarrier.init(count, ck.env.ctx.io),
        };
        pool.start.spin_limit = worker_spin_limit;
        pool.done.spin_limit = worker_spin_limit;
        errdefer pool.deinit();
        for (pool.workers) |*w| try w.init_in_place(gpa, ck);
        return pool;
    }

    pub fn ensure_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.workers.len >= 1);
        assert(self.workers.len <= max_general_workers);
        assert(!self.stopping);
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.workers.len <= 1 or self.thread_count > 0) return;
        try self.start_threads();
    }

    pub fn deinit(self: *GeneralWorkerPool) void {
        assert(self.workers.len >= 1);
        assert(self.workers.len <= max_general_workers);
        self.stop_threads();
        for (self.workers) |*w| w.deinit();
        const gpa = self.gpa;
        self.level_set.deinit(gpa);
        self.chunks.deinit(gpa);
        gpa.free(self.workers);
        gpa.destroy(self);
    }

    fn start_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.thread_count == 0);
        assert(self.workers.len >= 1);
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.workers.len == 1) return;
        self.stopping = false;
        self.thread_gate.store(.pending, .monotonic);
        errdefer {
            self.thread_gate.store(.cancelled, .release);
            for (self.threads[0..self.thread_count]) |t| t.join();
            self.thread_count = 0;
        }
        while (self.thread_count + 1 < self.workers.len) : (self.thread_count += 1) {
            const id: u32 = self.thread_count + 1;
            self.threads[self.thread_count] = std.Thread.spawn(
                .{},
                thread_main,
                .{ self, id },
            ) catch return error.OutOfMemory;
        }
        self.thread_gate.store(.running, .release);
    }

    fn stop_threads(self: *GeneralWorkerPool) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.thread_count == 0) return;
        assert(self.thread_count + 1 == self.workers.len);
        assert(!self.stopping);
        self.stopping = true;
        self.start.wait();
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
    }

    fn dispatch(self: *GeneralWorkerPool, task: PoolTask) void {
        assert(self.workers.len >= 1);
        assert(!self.stopping);
        if (comptime builtin.target.os.tag != .freestanding) {
            assert(self.workers.len == 1 or self.thread_count + 1 == self.workers.len);
        }
        self.task = task;
        if (self.workers.len > 1) {
            self.start.wait();
            self.run_task(0);
            self.done.wait();
        } else {
            self.run_task(0);
        }
    }

    fn thread_main(self: *GeneralWorkerPool, id: u32) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        assert(id > 0);
        assert(id < self.workers.len);
        while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
        if (self.thread_gate.load(.acquire) == .cancelled) return;
        while (true) {
            self.start.wait();
            if (self.stopping) return;
            self.run_task(id);
            self.done.wait();
        }
    }

    fn run_task(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.workers.len <= max_general_workers);
        switch (self.task) {
            .expand => self.run_worker(id),
            .dedup_disk => self.run_dedup_worker(id),
            .commit_count_packed => self.run_commit_count_packed(id),
            .commit_scatter_packed => self.run_commit_scatter_packed(id),
            .commit_count_packed_record => self.run_commit_count_packed_record(id),
            .commit_scatter_record_states => self.run_commit_scatter_record_states(id),
            .commit_scatter_record_edges => self.run_commit_scatter_record_edges(id),
        }
    }

    fn run_dedup_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const store = self.dedup_store.?;
        const w = &self.workers[id];
        if (w.dedup_scratch == null) {
            w.dedup_scratch = disk_store.LookupScratch.init(w.gpa) catch {
                self.oom_flag.store(true, .release);
                return;
            };
        }
        while (true) {
            if (self.oom_flag.load(.acquire) or self.dedup_err.load(.acquire) != 0) break;
            const pid = self.next_part.fetchAdd(1, .monotonic);
            if (pid >= disk_store.fp_num_partitions) break;
            const s = self.dedup_starts[pid];
            const e = self.dedup_starts[pid + 1];
            if (s == e) continue;
            store.lookup_partition_queries(
                w.gpa,
                @intCast(pid),
                self.dedup_queries[s..e],
                self.dedup_hits,
                &w.dedup_scratch.?,
            ) catch |err| {
                if (err == error.OutOfMemory) {
                    self.oom_flag.store(true, .release);
                } else {
                    _ = self.dedup_err.cmpxchgStrong(0, encode_store_err(err), .acq_rel, .acquire);
                }
                return;
            };
        }
    }

    fn commit_chunk_range(self: *const GeneralWorkerPool, id: u32) struct { s: usize, e: usize } {
        const wcount: usize = self.workers.len;
        const nc: usize = self.chunks.items.len;
        assert(wcount > 0);
        assert(id < wcount);
        const s = (nc * id) / wcount;
        const e = (nc * (id + 1)) / wcount;
        return .{ .s = s, .e = e };
    }

    inline fn run_commit_count_mode(
        self: *GeneralWorkerPool,
        id: u32,
        comptime record: bool,
    ) void {
        assert(id < self.workers.len);
        const afps = self.atomic_fps.?;
        const rng = self.commit_chunk_range(id);
        const my_w = &self.workers[id];
        for (self.chunks.items[rng.s..rng.e]) |*cm| {
            if (cm.parent_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            var chunk_won: u32 = 0;
            var chunk_gen: u64 = 0;
            var chunk_edges: u32 = 0;
            for (ps_slice) |pp| {
                chunk_gen += pp.gen_count;
                if (record) chunk_edges += pp.old_len + pp.succ_len;
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |*ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s) {
                        const pf = w.packed_succs.items[pf_idx];
                        const ok_pf = (!record or pf.row_start != invalid) and
                            pf.fp_slot != no_parent;
                        if (ok_pf) {
                            @prefetch(&afps.owner_sids[pf.fp_slot], .{
                                .rw = .read,
                                .locality = 1,
                                .cache = .data,
                            });
                            @prefetch(&afps.groups[pf.fp_slot / fpset_mod.group_width], .{
                                .rw = .write,
                                .locality = 1,
                                .cache = .data,
                            });
                        }
                    }
                    assert(ps.fp_slot != no_parent);
                    const won = (!record or ps.row_start != invalid) and
                        afps.commit_slot_parallel(ps.fp_slot, pp.sid);
                    if (won) {
                        if (record) ps.old_id = 1;
                        fresh += 1;
                    } else if (!record) {
                        ps.fp_slot = no_parent;
                    }
                }
                chunk_won += fresh;
                my_w.record_outdeg_local(fresh) catch {
                    self.oom_flag.store(true, .release);
                    return;
                };
            }
            cm.won_count = chunk_won;
            cm.gen_count = chunk_gen;
            if (record) cm.edge_count = chunk_edges;
        }
    }

    fn run_commit_count_packed(self: *GeneralWorkerPool, id: u32) void {
        self.run_commit_count_mode(id, false);
    }

    inline fn copy_remapped_packed(
        dst: []packed_row.LeafId,
        src: []const packed_row.LeafId,
        raw: *const [packed_row.max_flat_slots]bool,
        remap: []const packed_row.LeafId,
        has_local: bool,
    ) void {
        if (!has_local) {
            @memcpy(dst, src);
            return;
        }
        for (src, 0..) |lid, si| {
            dst[si] = if (!raw[si] and (lid & packed_row.local_leaf_bit) != 0)
                remap[lid & ~packed_row.local_leaf_bit]
            else
                lid;
        }
    }

    fn run_commit_scatter_packed(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const ck = self.checker;
        const stride: usize = ck.packed_schema.total_slots;
        const raw = &ck.packed_schema.slot_is_raw;
        const save_accs = !ck.packed_sym.active;
        const rng = self.commit_chunk_range(id);
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.won_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            var out_idx: usize = cm.dst_offset;
            for (ps_slice) |pp| {
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss) |ps| {
                    if (ps.fp_slot == no_parent) continue;
                    const src = w.staged_packed.items[ps.row_start..][0..stride];
                    const dst = self.commit_next_packed[out_idx * stride ..][0..stride];
                    copy_remapped_packed(dst, src, raw, w.leaf_buf.remap.items, ps.has_local_leaf);
                    if (save_accs) self.commit_next_accs[out_idx] = ps.acc;
                    self.commit_parent[out_idx] = pp.sid;
                    self.commit_step[out_idx] = ps.ordinal;
                    out_idx += 1;
                }
            }
            assert(out_idx == cm.dst_offset + cm.won_count);
        }
    }

    fn run_commit_count_packed_record(self: *GeneralWorkerPool, id: u32) void {
        self.run_commit_count_mode(id, true);
    }

    fn run_commit_scatter_record_states(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const ck = self.checker;
        const afps = self.atomic_fps.?;
        const store = self.commit_packed_all.?;
        const stride: usize = ck.packed_schema.total_slots;
        const raw = &ck.packed_schema.slot_is_raw;
        const rng = self.commit_chunk_range(id);
        var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.won_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            var out_idx: u32 = cm.dst_offset;
            for (ps_slice) |pp| {
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss) |ps| {
                    if (ps.old_id != 1) continue;
                    const new_id = self.commit_state_base + out_idx;
                    const src = w.staged_packed.items[ps.row_start..][0..stride];
                    const row = if (!ps.has_local_leaf) src else blk: {
                        copy_remapped_packed(
                            tmp[0..stride],
                            src,
                            raw,
                            w.leaf_buf.remap.items,
                            true,
                        );
                        break :blk tmp[0..stride];
                    };
                    store.write_row(new_id, row);
                    self.commit_next_accs[out_idx] = ps.acc;
                    self.commit_parent[out_idx] = pp.sid;
                    self.commit_level[out_idx] = self.commit_lvl;
                    self.commit_act[out_idx] = ps.ai;
                    afps.ids[ps.fp_slot] = new_id;
                    out_idx += 1;
                }
            }
            assert(out_idx == cm.dst_offset + cm.won_count);
        }
    }

    fn run_commit_scatter_record_edges(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const afps = self.atomic_fps.?;
        const rng = self.commit_chunk_range(id);
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const end_s = ps_slice[ps_slice.len - 1].succ_start +
                ps_slice[ps_slice.len - 1].succ_len;
            var e_idx: usize = cm.edge_offset;
            for (ps_slice) |pp| {
                const olds = w.packed_old_edges.items[pp.old_start..][0..pp.old_len];
                for (olds) |oe| {
                    self.commit_edge_to[e_idx] = oe.to;
                    self.commit_edge_act[e_idx] = oe.ai;
                    e_idx += 1;
                }
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s) {
                        const pf_slot = w.packed_succs.items[pf_idx].fp_slot;
                        @prefetch(&afps.ids[pf_slot], .{ .rw = .read, .locality = 1 });
                    }
                    const dst_id = afps.ids[ps.fp_slot];
                    assert(dst_id >= self.commit_state_base);
                    self.commit_edge_to[e_idx] = dst_id;
                    self.commit_edge_act[e_idx] = ps.ai;
                    e_idx += 1;
                }
                self.commit_edge_deg[pp.sid] = pp.old_len + pp.succ_len;
            }
            assert(e_idx == cm.edge_offset + cm.edge_count);
        }
    }

    fn run_worker_chunk(
        self: *GeneralWorkerPool,
        w: *GeneralWorker,
        ck: *const Checker,
        p_start: u32,
        p_end: u32,
    ) bool {
        assert(p_start <= p_end);
        assert(w.initialized);
        var sid = p_start;
        while (sid < p_end) : (sid += 1) {
            if (sid >= self.min_fail_parent.load(.acquire)) break;
            const ok = (if (self.packed_mode)
                w.process_parent_packed(ck, self.atomic_fps, &self.level_set, sid, self.deadlock)
            else
                w.process_parent(
                    ck,
                    self.atomic_fps,
                    &self.level_set,
                    sid,
                    self.full_level_end,
                    self.deadlock,
                )) catch {
                self.oom_flag.store(true, .release);
                return false;
            };
            if (w.packed_shape_mismatch) {
                const lo: u32 = @truncate(w.packed_mismatch_mask);
                const hi: u32 = @truncate(w.packed_mismatch_mask >> 32);
                _ = self.mismatch_var_lo.fetchOr(lo, .acq_rel);
                _ = self.mismatch_var_hi.fetchOr(hi, .acq_rel);
                self.shape_mismatch_flag.store(true, .release);
                return false;
            }
            if (w.env.pool.need_serial) {
                self.need_serial_flag.store(true, .release);
                return false;
            }
            if (!ok) {
                _ = self.min_fail_parent.fetchMin(sid, .acq_rel);
                break;
            }
        }
        return true;
    }

    fn run_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.chunk_size > 0);
        const w = &self.workers[id];
        defer w.env.reset_scratch();
        const ck = self.checker;
        while (true) {
            if (self.oom_flag.load(.acquire) or self.need_serial_flag.load(.acquire) or
                self.shape_mismatch_flag.load(.acquire)) break;
            const cid = self.next_chunk.fetchAdd(1, .monotonic);
            if (cid >= self.num_chunks) break;
            const p_start = self.level_start + cid * self.chunk_size;
            const p_end = @min(self.level_end, p_start + self.chunk_size);
            if (p_start >= self.min_fail_parent.load(.acquire)) break;
            const parent_start: u32 = @intCast(w.parents.items.len);
            if (!self.run_worker_chunk(w, ck, p_start, p_end)) return;
            const p_count: u32 = @as(u32, @intCast(w.parents.items.len)) - parent_start;
            self.chunks.items[cid] = .{
                .worker_id = @intCast(id),
                .parent_start = parent_start,
                .parent_count = p_count,
            };
        }
        if (self.atomic_fps) |afps| {
            if (w.local_atomic_ins > 0) {
                _ = afps.atomic_size.fetchAdd(w.local_atomic_ins, .monotonic);
                w.local_atomic_ins = 0;
            }
        }
    }
};

fn maybe_reset_packed_scratch_env(env: *ModelEnv) void {
    assert(env.frozen);
    assert(env.pool.empty_set != none);
    if (env.pool.scratch_count() >= 4096 or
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

const FastConSlot = struct {
    slot: u16,
    pred_row: u16,
};

pub const Checker = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    n: u32,
    states: std.ArrayList(ValueId),
    parent: std.ArrayList(u32),
    level: std.ArrayList(u32),
    act: std.ArrayList(i32),
    step: std.ArrayList(u32),
    step_act: std.ArrayList(u16) = .empty,
    frontier: ?Frontier,
    packed_active: bool = false,
    packed_disabled: bool = false,
    allow_packed_record: bool = false,
    pure_state_constraints_only: bool = false,
    fast_constraints_only: bool = false,
    fast_con_slots: []FastConSlot = &.{},
    fast_con_mask: packed_row.SlotMask = packed_row.slot_mask_empty,
    seed_rows: ?[]const ValueId = null,
    max_distinct_cap: u64 = 0,
    hit_distinct_cap: bool = false,
    cancelled: bool = false,
    need_restart_unpacked: bool = false,
    packed_var_max_depth: [packed_row.max_vars]u8 = @splat(packed_row.max_shape_depth),
    packed_mismatch_mask: u64 = 0,
    packed_restarts: u8 = 0,
    packed_schema: packed_row.PackedSchema = .empty,
    packed_leaves: packed_row.PackedLeafPool = .empty,
    packed_all: packed_row.PackedRowStore = .empty,
    record_curr_accs: std.ArrayList(value.Fp128) = .empty,
    record_next_accs: std.ArrayList(value.Fp128) = .empty,
    record_accs_first: u32 = 0,
    packed_rows: std.ArrayList(packed_row.LeafId) = .empty,
    packed_op_cache: packed_row.WorkerOpCache = .{},
    leaf_range_cache: packed_row.LeafRangeCache = .empty,
    packed_type_cache: packed_row.LeafRangeCache = .empty,
    packed_dispatch: PackedDispatchTable = .{},
    packed_code: general_ir.PackedCode = .empty,
    packed_sym: PackedSymPlan = .{},
    leaf_pred_cache: LeafPredCache = .{},
    leaf_range_synced: u32 = 0,
    inits: std.ArrayList(u32),
    fps: FpSet128,
    state_accs: std.ArrayList(value.Fp128) = .empty,
    view_keys: std.ArrayList(ValueId) = .empty,
    canon_keys: std.ArrayList(ValueId) = .empty,
    generated: u64,
    init_generated: u64,
    init_distinct: u64,
    depth: u32,
    head: u32,
    outdeg: std.ArrayList(u32),
    outdeg_count: u32,
    outdeg_sum: u64,
    expand_row: std.ArrayList(ValueId),
    record: bool,
    edge_deg: std.ArrayList(u32),
    edge_to: std.ArrayList(u32),
    edge_act: std.ArrayList(i32),
    last_edge_from: u32 = no_parent,
    last_edge_start: usize = 0,
    edge_raw_rows: std.ArrayList(ValueId) = .empty,
    perms: std.ArrayList(PermMap),
    flat_perms: std.ArrayList(FlatPerm) = .empty,
    state_perm: std.ArrayList(u32) = .empty,
    direct_sym: DirectSym = .{},
    rows: std.ArrayList(ValueId),
    acts: std.ArrayList(u32),
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    possible_hits: std.ArrayList(u64) = .empty,
    hooks: ?TemporalHooks = null,
    skip_step_hooks: bool = false,
    next_live_check: u64 = 16384,
    next_live_gen: u64 = 262144,
    cached_level: u32 = 0,
    cached_level_end: u32 = 0,
    last_live_ms: i64 = 0,
    live_interval_ms: i64 = 5_000,
    vm: general_ir.VmExec = .{},
    eval_fallbacks: u64 = 0,
    worker_pool: ?*GeneralWorkerPool = null,
    parallel_disabled: bool = false,
    parallel_min_frontier: u32 = parallel_frontier_min_default,
    por_plan: por.PorPlan = .empty,
    por_ample_commits: u64 = 0,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(StateKey) = .empty,
    disk_writer: ?disk_store.DiskLevelWriter = null,
    disk_reader: ?disk_store.DiskLevelReader = null,
    disk_batch_first: u32 = 0,
    disk_batch_end: u32 = 0,
    disk_written_lvl: u32 = 0,
    disk_reading_lvl: u32 = 0,
    last_ckpt_ms: i64 = 0,
    /// Full model content identity (`content_signature`), set only when checkpointing or
    /// recovering. Part of `model_signature`; never depends on the worker count.
    content_sig: u64 = 0,
    total_distinct: u32 = 0,
    disk_fp: ?disk_store.DiskFpStore = null,
    fp_budget: ?disk_store.FpBudget = null,
    fp_spill_limit: u32 = 0,
    disk_fp_dir: ?[]const u8 = null,
    trace_log: ?disk_store.DiskTraceLog = null,
    dedup_queries: std.ArrayList(disk_store.BatchQuery) = .empty,
    dedup_refs: std.ArrayList(DedupRef) = .empty,
    dedup_hits: std.ArrayList(bool) = .empty,
    spill_buf: std.ArrayList(value.Fp128) = .empty,
    recent_fps: []value.Fp128 = &.{},
    fast_fps: FastFpSet128 = .{},
    fast_fps_active: bool = false,
    fast_fps_blocked: bool = false,
    packed_cur_buf: [packed_row.max_flat_slots]packed_row.LeafId = @splat(0),
    fast_cands: [64]FastPackedCand = undefined,
    dense_cands: [32]DenseCand = undefined,
    batch_sids: [16]u32 = @splat(0),
    batch_accs: [16]value.Fp128 = @splat(value.Fp128.zero),
    batch_succ_start: [16]u32 = @splat(0),
    batch_succ_end: [16]u32 = @splat(0),
    batch_fresh: [16]u32 = @splat(0),
    batch_stutters: [16]u32 = @splat(0),
    packed_inv_read_mask: u64 = std.math.maxInt(u64),
    dense_active: bool = false,
    dense_bits: []u64 = &.{},
    dense_flat_table: []u32 = &.{},
    dense_slot_radix: [64]u16 = @splat(0),
    dense_slot_weight: [64]u32 = @splat(0),
    dense_slot_rc: [64]u16 = @splat(general_ir.invalid_u16),
    dense_rc_elems: [packed_row.max_range_caches][]ValueId = @splat(&.{}),
    dense_ord_rows: [packed_row.max_range_caches]std.ArrayList(u16) = @splat(.empty),

    const DedupRef = struct { worker_id: u16, succ_idx: u32 };
    const recent_fp_len: usize = 2048;
    const recent_fp_mask: usize = recent_fp_len - 1;
    const recent_fp_min_states: u32 = 2048;
    const fast_fp_min_states: u32 = 4096;
    const dense_max_states: u64 = @as(u64, 1) << 28;
    const dense_min_states: u64 = 4096;
    const FastPackedCand = struct {
        k: usize,
        fp: value.Fp128,
        acc: value.Fp128,
        changed_mask: u64,
        parent_idx: u8 = 0,
    };
    const DenseCand = struct {
        k: usize,
        idx: u32,
    };
    const ckpt_format_version: u32 = 2;
    const ckpt_flag_frontier: u8 = 0x01;
    const ckpt_flag_disk_fp: u8 = 0x02;
    const ckpt_flag_trace_log: u8 = 0x04;

    const CkptHeader = struct {
        version: u32,
        sig: u64,
        n_vars: u32,
        flags: u8,
        generated: u64,
        init_generated: u64,
        init_distinct: u64,
        depth: u32,
        head: u32,
        total: u32,
        outdeg_count: u32,
        outdeg_sum: u64,
        fl: u32,
        ff: u32,
        fe: u32,
    };

    const disk_batch_max: u32 = 512;
    const disk_parallel_batch_max: u32 = 4096;
    const disk_parallel_batch_tight: u32 = 2048;
    const disk_batch_arena_cap: usize = 65536;

    const InitFpCfg = struct {
        budget: ?disk_store.FpBudget = null,
        spill_limit: u32 = 0,
        init_cap: u64 = 1 << 12,
        fp_dir: ?[]const u8 = null,
        trace_log: ?disk_store.DiskTraceLog = null,
    };

    fn init_fp_cfg(
        gpa: std.mem.Allocator,
        env: *const ModelEnv,
        opts: types.CheckOptions,
        retain_rows: bool,
        save_ids: bool,
    ) BfsError!InitFpCfg {
        assert(env.frozen);
        const want = !disk_store.is_wasm and opts.store_dir != null and !retain_rows and
            !save_ids and env.ctx.io != null and
            (opts.fp_mem_mib > 0 or opts.fp_spill_threshold > 0);
        if (!want) return .{};
        const budget = disk_store.compute_fp_budget(opts.fp_mem_mib, opts.fp_spill_threshold);
        const init_cap = @max(@as(u64, 64), @min(@as(u64, 1 << 12), budget.hot_cap));
        const tl = disk_store.DiskTraceLog.init(
            gpa,
            env.ctx.io,
            opts.store_dir.?,
            "trace.tgrd",
        ) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else unreachable;
        assert(budget.hot_limit > 0);
        return .{
            .budget = budget,
            .spill_limit = budget.hot_limit,
            .init_cap = init_cap,
            .fp_dir = opts.store_dir,
            .trace_log = tl,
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
        var por_plan: por.PorPlan = .empty;
        if (opts.por) por_plan = try por.PorPlan.build(gpa, env, opts);
        errdefer por_plan.deinit(gpa);
        const exact = opts.exact_keys;
        const save_ids = record or exact or hooks != null or por_plan.active();
        const retain_rows = record or keep_rows or exact or hooks != null or
            needs_retained_trace(env);
        var fp_cfg = try init_fp_cfg(gpa, env, opts, retain_rows, save_ids);
        errdefer if (fp_cfg.trace_log) |*tl| tl.deinit(gpa);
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
            .fps = try FpSet128.init_mode(gpa, fp_cfg.init_cap, save_ids),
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
            .por_plan = por_plan,
            .fp_budget = fp_cfg.budget,
            .fp_spill_limit = fp_cfg.spill_limit,
            .disk_fp_dir = fp_cfg.fp_dir,
            .trace_log = fp_cfg.trace_log,
            .content_sig = if (opts.checkpoint_dir != null or opts.recover_dir != null)
                content_signature(env)
            else
                0,
        };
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
        self.rows.deinit(self.env.gpa);
        self.acts.deinit(self.env.gpa);
        for (self.perms.items) |*m| m.deinit(gpa);
        self.perms.deinit(gpa);
        self.leaf_pred_cache.deinit(gpa);
        if (self.fast_con_slots.len > 0) gpa.free(self.fast_con_slots);
        self.packed_sym.deinit(gpa);
        self.packed_code.deinit(gpa);
        self.packed_dispatch.deinit(gpa);
        self.packed_type_cache.deinit(gpa);
        self.leaf_range_cache.deinit(gpa);
        self.packed_schema.deinit(gpa);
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

    const eval_view = SharedEval.eval_view;
    const eval_packed_compiled = SharedEval.eval_packed_compiled;
    const eval_compiled_pred = SharedEval.eval_compiled_pred;
    const eval_pred_unpacked_inc = SharedEval.eval_pred_unpacked_inc;
    const all_hold_compiled = SharedEval.all_hold_compiled;
    const expand_one_action = SharedEval.expand_one_action;
    const expand_actions = SharedEval.expand_actions;
    const permuted = SharedEval.permuted;
    const permuted_model_slow = SharedEval.permuted_model_slow;
    const permute = SharedEval.permute;
    const permute_push_children = SharedEval.permute_push_children;
    const permute_build = SharedEval.permute_build;
    const permute_build_fcn = SharedEval.permute_build_fcn;
    const try_perm_lazy = SharedEval.try_perm_lazy;
    const canonical = SharedEval.canonical;
    pub const canonical_order = SharedEval.canonical_order;

    inline fn metadata_valid(self: *const Checker) bool {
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
        return self.level.items.len == self.parent.items.len and
            self.states.items.len == self.parent.items.len * self.n;
    }

    pub fn count(self: *const Checker) u32 {
        assert(self.metadata_valid());
        assert(self.init_distinct <= self.total_distinct);
        return self.total_distinct;
    }

    fn has_spilled_fps(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        const dfp = self.disk_fp orelse return false;
        return dfp.on_disk_count > 0;
    }

    fn spill_hot_fps(self: *Checker) disk_store.StoreError!void {
        assert(self.fp_spill_limit > 0);
        assert(self.fp_budget != null);
        assert(self.disk_fp_dir != null);
        if (self.fps.size == 0) return;
        if (self.disk_fp == null) {
            self.disk_fp = try disk_store.DiskFpStore.init(
                self.gpa,
                self.env.ctx.io,
                self.disk_fp_dir.?,
                self.fp_budget.?,
            );
        }
        self.spill_buf.clearRetainingCapacity();
        try self.fps.collect_all(self.gpa, &self.spill_buf);
        try self.disk_fp.?.spill_unsorted(self.gpa, self.spill_buf.items);
        self.spill_buf.clearRetainingCapacity();
        self.fps.clear();
        assert(self.fps.size == 0);
    }

    fn put_fp(
        self: *Checker,
        fp: value.Fp128,
        id: u32,
        check_disk: bool,
    ) disk_store.StoreError!?u32 {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        assert(id < disk_seen_id);
        if (self.disk_fp == null) {
            const hit = try self.fps.put(self.gpa, fp, id);
            if (hit != null) return hit;
            if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
                try self.spill_hot_fps();
            }
            return null;
        }
        if (self.fps.get(fp)) |eid| return eid;
        if (check_disk and try self.disk_fp.?.contains(self.gpa, fp)) return 0;
        const dup = try self.fps.put(self.gpa, fp, id);
        assert(dup == null);
        if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
            try self.spill_hot_fps();
        }
        return null;
    }

    fn append_trace_rec(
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

    fn get_trace_rec(self: *const Checker, sid: u32) disk_store.StoreError!disk_store.TraceRec {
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

    fn row(self: *const Checker, id: u32) []const ValueId {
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

    fn sync_stats(self: *Checker, lvl: u32) void {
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

    fn perm_key(gpa: std.mem.Allocator, m: *const PermMap) error{OutOfMemory}![]u8 {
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

    fn compose_perm(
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

    fn load_perm(gpa: std.mem.Allocator, env: *ModelEnv, f: ValueId) value.Error!PermMap {
        assert(f != none);
        if (!env.pool.is_fcn_like(f)) return env.pool.fail_value(
            "A symmetry permutation is not a function: ",
            f,
            "",
        );
        var m: PermMap = .empty;
        errdefer m.deinit(gpa);
        var j: u32 = 0;
        while (j < env.pool.fcn_len(f)) : (j += 1) {
            const from = try env.pool.fcn_dom_at(f, j);
            const to = env.pool.fcn_val_at(f, j);
            if (env.pool.tag(from) != .model_v or env.pool.tag(to) != .model_v) continue;
            const a = env.pool.str_of(from);
            const b = env.pool.str_of(to);
            if (a != b) try m.put(gpa, a, b);
        }
        assert(m.count() <= env.pool.fcn_len(f));
        return m;
    }

    fn add_unique_perm(
        self: *Checker,
        seen: *std.StringHashMapUnmanaged(void),
        m0: PermMap,
    ) error{OutOfMemory}!void {
        var m = m0;
        assert(self.perms.items.len <= sym_group_max);
        if (m.count() == 0 or self.perms.items.len >= sym_group_max) {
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

    fn has_symmetry(self: *const Checker) bool {
        assert(self.perms.items.len <= sym_group_max);
        assert(self.direct_sym.block_count <= max_sym_blocks);
        return self.perms.items.len > 0 or self.direct_sym.active();
    }

    const SymSetNode = struct {
        node: ast.NodeId,
        env: u32,
    };

    fn push_sym_nodes_rev(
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

    fn extract_direct_perm_sets(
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
                const cond = env.eval_value(
                    .{ .name = root.name, .node = e.if_expr.cond, .env = cur.env },
                    null,
                    null,
                ) catch return null;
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
                const res = env.resolve_ref(
                    e.apply.op_name,
                    e.apply.module_alias,
                    cur.env,
                    args,
                ) catch return null;
                if (res.kind == .builtin and stdlib.table[res.builtin].info.id == .permutations) {
                    if (args.len != 1 or count_sets >= out.len) return null;
                    out[count_sets] = .{ .node = args[0], .env = cur.env };
                    count_sets += 1;
                    continue;
                }
            }
            if (e == .ident or e == .apply) {
                const maybe = env.expand_goal(cur.node, cur.env) catch return null;
                const exp = maybe orelse return null;
                if (!push_sym_nodes_rev(&stack, &sp, &.{exp.node}, exp.env)) return null;
                continue;
            }
            return null;
        }
        return if (sp == 0 and count_sets > 0) count_sets else null;
    }

    fn try_load_direct_sym_ast(self: *Checker, p: Pred) value.Error!bool {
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
            const sv = env.eval_value(pred, null, null) catch return false;
            if (!env.pool.is_set(sv)) return false;
            const c = env.pool.elems(sv) catch return false;
            const cnt = env.pool.elem_count(c);
            if (cnt <= 1) continue;
            if (cnt > max_sym_elems or total_elems + cnt > max_sym_elems) return false;
            const first_v = env.pool.elem_at(c, 0);
            for (0..cnt) |k| {
                const elem = env.pool.elem_at(c, @intCast(k));
                if (env.pool.tag(elem) != .model_v) return false;
                if (k > 0) _ = env.pool.value_cmp(first_v, elem) catch return false;
                const sid = env.pool.str_of(elem);
                const gop = try seen_strs.getOrPut(self.gpa, sid);
                if (gop.found_existing) return false;
                block_buf[k] = sid;
            }
            std.mem.sort(intern.StrId, block_buf[0..cnt], {}, std.sort.asc(intern.StrId));
            try self.direct_sym.add_block(self.gpa, block_buf[0..cnt]);
            total_elems += cnt;
            total_order = total_order *| sat_factorial(cnt);
        }
        if (total_order <= direct_sym_threshold or !self.direct_sym.active()) return false;
        ok = true;
        return true;
    }

    fn try_init_direct_from_gens(self: *Checker) value.Error!bool {
        assert(self.perms.items.len > 0);
        assert(!self.direct_sym.active());
        var moved: [max_sym_elems]intern.StrId = undefined;
        var moved_map: std.AutoHashMapUnmanaged(intern.StrId, u8) = .empty;
        defer moved_map.deinit(self.gpa);
        var n_moved: usize = 0;
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            while (it.next()) |e| {
                for ([2]u32{ e.key_ptr.*, e.value_ptr.* }) |s| {
                    if (moved_map.contains(s)) continue;
                    if (n_moved >= max_sym_elems) return false;
                    moved[n_moved] = s;
                    try moved_map.put(self.gpa, s, @intCast(n_moved));
                    n_moved += 1;
                }
            }
        }
        if (n_moved < 2) return false;
        var parent_uf: [max_sym_elems]u8 = undefined;
        for (0..n_moved) |i| parent_uf[i] = @intCast(i);
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            while (it.next()) |e| {
                var a = moved_map.get(e.key_ptr.*).?;
                var b = moved_map.get(e.value_ptr.*).?;
                while (parent_uf[a] != a) a = parent_uf[a];
                while (parent_uf[b] != b) b = parent_uf[b];
                if (a != b) parent_uf[b] = a;
            }
        }
        return self.build_direct_from_orbits(moved[0..n_moved], &moved_map, &parent_uf);
    }

    fn build_direct_from_orbits(
        self: *Checker,
        moved: []const intern.StrId,
        moved_map: *const std.AutoHashMapUnmanaged(intern.StrId, u8),
        parent_uf: *const [max_sym_elems]u8,
    ) value.Error!bool {
        assert(moved.len >= 2);
        assert(moved.len <= max_sym_elems);
        assert(!self.direct_sym.active());
        var roots: [max_sym_blocks]u8 = undefined;
        var comp_of: [max_sym_elems]u8 = undefined;
        var comp_sz: [max_sym_blocks]u8 = @splat(0);
        var n_comp: usize = 0;
        for (0..moved.len) |i| {
            var r: u8 = @intCast(i);
            while (parent_uf[r] != r) r = parent_uf[r];
            var found: ?u8 = null;
            for (0..n_comp) |c| if (roots[c] == r) {
                found = @intCast(c);
                break;
            };
            const ci = found orelse blk: {
                if (n_comp >= max_sym_blocks) return false;
                roots[n_comp] = r;
                n_comp += 1;
                break :blk @as(u8, @intCast(n_comp - 1));
            };
            comp_of[i] = ci;
            comp_sz[ci] += 1;
        }
        var comp_gens: [max_sym_blocks]u64 = @splat(0);
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            const first_c = comp_of[moved_map.get(it.next().?.key_ptr.*).?];
            while (it.next()) |e| {
                if (comp_of[moved_map.get(e.key_ptr.*).?] != first_c) return false;
            }
            comp_gens[first_c] += 1;
        }
        var total_order: u64 = 1;
        for (0..n_comp) |c| {
            if (comp_sz[c] > 10) return false;
            const fac = sat_factorial(comp_sz[c]);
            if (comp_gens[c] != fac - 1) return false;
            total_order = total_order *| fac;
        }
        if (total_order <= direct_sym_threshold) return false;
        errdefer self.direct_sym.reset();
        var buf: [max_sym_elems]intern.StrId = undefined;
        for (0..n_comp) |c| {
            var k: usize = 0;
            for (moved, 0..) |s, i| if (comp_of[i] == c) {
                buf[k] = s;
                k += 1;
            };
            std.mem.sort(intern.StrId, buf[0..k], {}, std.sort.asc(intern.StrId));
            const mv0 = try self.env.pool.mk_model(buf[0]);
            for (buf[1..k]) |s| {
                _ = self.env.pool.value_cmp(mv0, try self.env.pool.mk_model(s)) catch {
                    self.direct_sym.reset();
                    return false;
                };
            }
            try self.direct_sym.add_block(self.gpa, buf[0..k]);
        }
        return true;
    }

    /// SYMMETRY: closes the generator permutations under composition into the symmetry group,
    /// or installs the direct-product stabilizer-chain fast path when `|G| >= 2`.
    pub fn load_symmetry(self: *Checker) value.Error!void {
        assert(self.metadata_valid());
        const p = self.env.symmetry orelse return;
        const env = self.env;
        if (try self.try_load_direct_sym_ast(p)) {
            env.reset_scratch();
            return;
        }
        env.reset_scratch();
        const set = try env.eval_value(p, null, null);
        const c = try env.pool.elems(set);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = seen.keyIterator();
            while (it.next()) |kp| self.gpa.free(kp.*);
            seen.deinit(self.gpa);
        }
        var k: u32 = 0;
        while (k < env.pool.elem_count(c)) : (k += 1) {
            const m = try load_perm(self.gpa, env, env.pool.elem_at(c, k));
            try self.add_unique_perm(&seen, m);
        }
        if (self.perms.items.len > 0 and try self.try_init_direct_from_gens()) {
            for (self.perms.items) |*m| m.deinit(self.gpa);
            self.perms.clearRetainingCapacity();
            env.reset_scratch();
            return;
        }
        const gen_count = self.perms.items.len;
        var i: usize = 0;
        while (i < self.perms.items.len and self.perms.items.len < sym_group_max) : (i += 1) {
            for (0..gen_count) |j| {
                const comp = try compose_perm(
                    self.gpa,
                    &self.perms.items[i],
                    &self.perms.items[j],
                );
                try self.add_unique_perm(&seen, comp);
                if (self.perms.items.len >= sym_group_max) break;
            }
        }
        assert(self.perms.items.len <= sym_group_max);
        try self.build_flat_perms();
    }

    fn build_flat_perms(self: *Checker) value.Error!void {
        assert(self.perms.items.len <= sym_group_max);
        assert(self.flat_perms.items.len == 0);
        if (self.perms.items.len == 0) return;
        for (self.perms.items) |*m| {
            if (m.count() > max_flat_sym) return;
        }
        try self.flat_perms.ensureTotalCapacity(self.gpa, self.perms.items.len);
        for (self.perms.items) |*m| {
            var fp: FlatPerm = .{};
            var it = m.iterator();
            while (it.next()) |e| {
                const fv = try self.env.pool.mk_model(e.key_ptr.*);
                const tv = try self.env.pool.mk_model(e.value_ptr.*);
                fp.from_id[fp.len] = fv;
                fp.to_id[fp.len] = tv;
                fp.len += 1;
            }
            self.flat_perms.appendAssumeCapacity(fp);
        }
    }

    fn weight(self: *const Checker, v: ValueId) u64 {
        assert(self.metadata_valid());
        assert(v != none);
        return sym_order_weight(&self.env.pool, v);
    }

    const StateKey = struct {
        fp: value.Fp128,
        acc: value.Fp128 = .zero,
        best_perm: u32 = 0,
        view_val: ValueId = none,
        canon_row: []const ValueId = &.{},
    };

    fn exact_keys_active(self: *const Checker) bool {
        assert(self.metadata_valid());
        const active = self.opts.exact_keys;
        assert(!active or self.frontier == null);
        return active;
    }

    fn can_delta_fp(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        const ckpt = self.opts.store_dir != null or self.opts.recover_dir != null or
            self.opts.checkpoint_mins > 0 or self.opts.checkpoint_levels > 0;
        return !ckpt and (self.env.view == null or self.packed_active) and !self.has_symmetry() and
            self.n <= 64;
    }

    fn state_acc(self: *const Checker, id: u32) value.Fp128 {
        assert(id < self.count());
        assert(self.can_delta_fp());
        if (self.frontier) |*front| {
            if (front.level > 1) {
                assert(id >= front.first);
                assert(id < front.end);
                return front.curr_accs.items[id - front.first];
            }
        } else if (self.packed_active) {
            assert(id >= self.record_accs_first);
            return self.record_curr_accs.items[id - self.record_accs_first];
        }
        return self.state_accs.items[id];
    }

    /// Full 128-bit fingerprint of a state: VIEW and SYMMETRY applied, then u128 sum of var terms.
    pub inline fn fingerprint_full(
        self: *Checker,
        r: []const ValueId,
        seed_perm: u32,
    ) value.Error!StateKey {
        return SharedEval.fingerprint_full_with(self, self, r, seed_perm);
    }

    pub inline fn fingerprint_succ(self: *Checker, x: Succ) value.Error!StateKey {
        return SharedEval.fingerprint_succ_with(self, self, x.sid, x.s, x.t);
    }

    fn rows_equal(
        pool: *value.ValuePool,
        a: []const ValueId,
        b: []const ValueId,
    ) value.Error!bool {
        assert(a.len == b.len);
        assert(pool.empty_set != none);
        for (a, b) |va, vb| {
            if (va == vb and pool.get(va).deep) continue;
            if (!try pool.value_eq(va, vb)) return false;
        }
        return true;
    }

    fn key_matches_stored(
        self: *Checker,
        r: []const ValueId,
        key: StateKey,
        stored_id: u32,
    ) value.Error!bool {
        assert(stored_id < self.count());
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            assert(stored_id < self.view_keys.items.len);
            return self.env.pool.value_eq(key.view_val, self.view_keys.items[stored_id]);
        }
        if (self.has_symmetry()) {
            const start = @as(usize, stored_id) * self.n;
            assert(start + self.n <= self.canon_keys.items.len);
            const stored = self.canon_keys.items[start..][0..self.n];
            return rows_equal(&self.env.pool, key.canon_row, stored);
        }
        return rows_equal(&self.env.pool, r, self.row(stored_id));
    }

    fn find_existing_exact(
        self: *Checker,
        r: []const ValueId,
        key: StateKey,
    ) value.Error!?u32 {
        assert(self.exact_keys_active());
        assert(r.len == self.n);
        var it = self.fps.probe(key.fp);
        while (it.next()) |stored_id| {
            if (try self.key_matches_stored(r, key, stored_id)) return stored_id;
        }
        return null;
    }

    pub inline fn fingerprint_value(pool: *value.ValuePool, id: ValueId) value.Error!value.Fp128 {
        assert(id != none);
        assert(pool.empty_set != none);
        const fp = pool.fp_cached(id);
        return if (!fp.is_zero()) fp else try pool.value_fp(id);
    }

    // ---------------------------------------------------------------- predicates

    /// The first violated predicate (index), or null; skips PINS-untouched invariants when valid.
    fn first_false_compiled(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
        s_row: ?[]const ValueId,
        pins_action: ?general_ir.CompiledAction,
    ) value.Error!bool {
        return SharedEval.first_false_compiled_idx(
            self,
            preds,
            compiled,
            cur,
            nxt,
            s_row,
            pins_action,
            !self.opts.continue_on_error,
            which,
        );
    }

    /// The first violated predicate (index), or null.
    fn first_false(
        self: *Checker,
        preds: []const Pred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds, 0..) |p, k| {
            which.* = k;
            if (!try self.env.eval_pred(p, cur, nxt)) return true;
        }
        return false;
    }

    fn store_exact_key(self: *Checker, key: StateKey) value.Error!void {
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            assert(key.view_val != none);
            try self.view_keys.ensureUnusedCapacity(self.gpa, 1);
            const pv = try self.env.pool.promote(key.view_val);
            self.view_keys.appendAssumeCapacity(pv);
            return;
        }
        if (self.has_symmetry()) {
            assert(key.canon_row.len == self.n);
            const before = self.canon_keys.items.len;
            errdefer self.canon_keys.shrinkRetainingCapacity(before);
            try self.canon_keys.ensureUnusedCapacity(self.gpa, self.n);
            for (key.canon_row) |v| {
                self.canon_keys.appendAssumeCapacity(try self.env.pool.promote(v));
            }
        }
    }

    const StateStoreError = value.Error || disk_store.StoreError;

    fn store_state(
        self: *Checker,
        r: []const ValueId,
        parent: u32,
        lvl: u32,
        act: i32,
        ordinal: u32,
        key: StateKey,
    ) StateStoreError!u32 {
        const id = self.count();
        assert(r.len == self.n);
        assert(parent == no_parent or parent < id);
        const save_acc = self.can_delta_fp();
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, 1);
        if (self.perms.items.len > 0) try self.state_perm.ensureUnusedCapacity(self.gpa, 1);
        if (self.exact_keys_active()) try self.store_exact_key(key);
        errdefer if (self.exact_keys_active()) {
            if (self.env.view != null) _ = self.view_keys.pop();
            if (self.env.view == null and self.has_symmetry()) {
                self.canon_keys.shrinkRetainingCapacity(self.canon_keys.items.len - self.n);
            }
        };
        if (self.frontier) |*front| {
            if (parent == no_parent) {
                if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
                try self.store_permanent_row(r);
                if (save_acc) self.state_accs.appendAssumeCapacity(key.acc);
            } else {
                if (self.trace_log == null) {
                    try self.step.ensureUnusedCapacity(self.gpa, 1);
                    if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
                }
                if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
                try front.store_row(self.env, self.env.gpa, self.gpa, r);
                if (save_acc) front.next_accs.appendAssumeCapacity(key.acc);
            }
        } else {
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.store_permanent_row(r);
            self.level.appendAssumeCapacity(lvl);
            self.act.appendAssumeCapacity(act);
            if (save_acc) self.state_accs.appendAssumeCapacity(key.acc);
        }
        try self.append_trace_rec(parent, ordinal, act);
        if (parent == no_parent) self.init_distinct += 1;
        if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(key.best_perm);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn store_permanent_row(self: *Checker, r: []const ValueId) value.Error!void {
        assert(r.len == self.n);
        const before = self.states.items.len;
        assert(before % @max(self.n, 1) == 0);
        errdefer self.states.shrinkRetainingCapacity(before);
        try self.states.ensureUnusedCapacity(self.gpa, r.len);
        const allow_lazy = self.env.view != null;
        for (r) |v| {
            const p = if (allow_lazy)
                try self.env.pool.promote_keep_lazy(v)
            else
                try self.env.pool.promote(v);
            self.states.appendAssumeCapacity(p);
        }
        if (allow_lazy and self.env.lazy_fns.items.len > self.env.lazy_frozen) {
            try self.env.end_persistent();
        }
    }

    // ---------------------------------------------------------------- the search

    const max_packed_restarts: u8 = 8;

    pub fn run(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(!self.need_restart_unpacked);
        while (true) {
            const f = try self.run_once();
            if (!self.need_restart_unpacked) return f;
            assert(f.message == null);
            assert(f.periodic_result == null);
            try self.reset_for_retry();
        }
    }

    fn compute_demoted_depths(
        self: *const Checker,
        out: *[packed_row.max_vars]u8,
    ) bool {
        assert(self.packed_active);
        assert(self.packed_restarts <= max_packed_restarts);
        out.* = self.packed_var_max_depth;
        if (self.packed_mismatch_mask == 0 or self.packed_restarts >= max_packed_restarts) {
            return false;
        }
        var mask = self.packed_mismatch_mask;
        var changed = false;
        while (mask != 0) {
            const vi: u16 = @intCast(@ctz(mask));
            mask &= mask - 1;
            if (vi >= self.packed_schema.n_vars) return false;
            const cur_d = self.packed_schema.var_tree_depth(vi);
            if (cur_d == 0) return false;
            const new_d: u8 = cur_d - 1;
            if (new_d < out[vi]) {
                out[vi] = new_d;
                changed = true;
            }
        }
        return changed;
    }

    fn reset_for_retry(self: *Checker) BfsError!void {
        assert(self.need_restart_unpacked);
        assert(!self.packed_disabled);
        var next_depths: [packed_row.max_vars]u8 = undefined;
        const can_demote = self.packed_active and self.compute_demoted_depths(&next_depths);
        var fresh = try Checker.init(
            self.gpa,
            self.env,
            self.opts,
            self.record,
            self.record or self.allow_packed_record,
            self.hooks,
        );
        fresh.allow_packed_record = self.allow_packed_record;
        fresh.seed_rows = self.seed_rows;
        fresh.max_distinct_cap = self.max_distinct_cap;
        fresh.parallel_min_frontier = self.parallel_min_frontier;
        fresh.parallel_disabled = self.parallel_disabled;
        fresh.content_sig = self.content_sig;
        if (can_demote) {
            fresh.packed_var_max_depth = next_depths;
            fresh.packed_restarts = self.packed_restarts + 1;
        } else {
            fresh.packed_disabled = true;
        }
        self.deinit();
        self.* = fresh;
        if (self.env.drivers.items.len == 0) self.env.reset_scratch();
    }

    inline fn effective_deadlock_check(self: *const Checker) bool {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return self.opts.check_deadlock and self.env.check_deadlock and
            !self.opts.continue_on_error;
    }

    inline fn is_cancelled(self: *const Checker) bool {
        assert(self.env.frozen);
        assert(self.opts.workers >= 1);
        const flag = self.opts.cancel_flag orelse return false;
        return flag.load(.acquire);
    }

    fn should_stop_search(self: *Checker) bool {
        assert(self.env.frozen);
        assert(self.opts.workers >= 1);
        if (self.is_cancelled()) {
            self.cancelled = true;
            return true;
        }
        if (self.max_distinct_cap > 0 and self.count() > self.max_distinct_cap) {
            self.hit_distinct_cap = true;
            return true;
        }
        return self.env.ctx.stop_requested;
    }

    fn run_initial_phase(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.head == 0);
        if (self.is_cancelled()) {
            self.cancelled = true;
            return try self.finish_ok();
        }
        if (self.opts.recover_dir) |rdir| {
            if (try self.load_checkpoint(rdir)) |f| return f;
        } else {
            if (try self.initial()) |f| return f;
            if (self.env.init_preds.items.len == 0) return try self.finish_ok();
            if (self.frontier) |*front| front.end = self.count();
            try self.try_init_packed();
        }
        if (self.should_stop_search()) return try self.finish_ok();
        if (self.env.actions.items.len == 0) {
            return .{
                .status = .runtime_error,
                .eval_code = types.eval_code_spec,
                .message = try self.gpa.dupe(
                    u8,
                    "No next state actions defined to generate successor states from.",
                ),
            };
        }
        return null;
    }

    inline fn checkpoint_blocked_for_graph(self: *const Checker) bool {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return self.record or self.opts.record_graph or self.opts.wants_exact_graph() or
            self.env.live_props.items.len > 0 or self.hooks != null;
    }

    fn validate_checkpoint_config(self: *Checker) error{OutOfMemory}!?Failure {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        const want_save = self.opts.checkpoint_dir != null and
            (self.opts.checkpoint_mins > 0 or self.opts.checkpoint_levels > 0);
        const want_recover = self.opts.recover_dir != null;
        if ((want_save or want_recover) and self.checkpoint_blocked_for_graph()) {
            const msg = if (want_recover)
                "Checkpoint recovery is not supported with temporal/liveness " ++
                    "checking or graph recording."
            else
                "Checkpointing is not supported with temporal/liveness " ++
                    "checking or graph recording.";
            return .{ .status = .config_error, .message = try self.gpa.dupe(u8, msg) };
        }
        return null;
    }

    fn run_once(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.head == 0);
        if (try self.validate_checkpoint_config()) |f| return f;
        if (try self.assumptions()) |f| return f;
        if (self.env.possible.items.len > 0) try self.publish_possible();
        self.load_symmetry() catch |err| return self.spec_eval_failure(
            err,
            "Evaluating the symmetry set failed.\n",
            no_parent,
            null,
            -1,
        );
        if (try self.run_initial_phase()) |r| return r;
        self.last_ckpt_ms = self.now_ms();
        self.last_live_ms = self.last_ckpt_ms;
        const deadlock = self.effective_deadlock_check();
        while (self.head < self.count()) {
            if (self.need_restart_unpacked) return self.finish_ok();
            if (self.should_stop_search()) break;
            const lvl = if (self.frontier) |*front| front.level else self.level.items[self.head];
            if (self.opts.dfid_depth > 0 and lvl >= self.opts.dfid_depth) break;
            const level_end = self.current_level_end(lvl);
            if (try self.prepare_disk_state()) |f| return f;
            const batch_end = self.current_batch_end(level_end);
            try self.maybe_compile_jit(batch_end - self.head);
            if (self.can_parallel_level(batch_end - self.head)) {
                const par_f = if (self.packed_active)
                    try self.run_parallel_level_packed(batch_end, level_end, lvl, deadlock)
                else
                    try self.run_parallel_level(batch_end, level_end, lvl, deadlock);
                if (par_f) |f| return f;
                if (self.need_restart_unpacked) return self.finish_ok();
                if (self.head == level_end) {
                    if (try self.maybe_save_checkpoint(lvl)) |f| return f;
                }
                if (try self.maybe_periodic_live()) |f| return f;
                continue;
            }
            if (self.can_fast_serial_batch(level_end)) {
                if (try self.step_serial_packed_batch(lvl, level_end, deadlock)) |f| return f;
                continue;
            }
            if (try self.step_serial_state(lvl, level_end, deadlock)) |f| return f;
        }
        if (self.packed_active) self.env.reset_scratch();
        self.sync_stats(self.depth);
        return self.finish_ok();
    }

    fn active_jit_tried(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        return if (self.packed_active)
            self.packed_code.jit_tried
        else
            self.env.compiled.jit_tried;
    }

    fn fold_worker_interp_steps(self: *Checker, pool: *GeneralWorkerPool) void {
        assert(self.metadata_valid());
        assert(pool.workers.len <= max_general_workers);
        if (self.active_jit_tried()) return;
        for (pool.workers) |*w| {
            self.vm.interp_steps += w.vm.interp_steps;
            w.vm.interp_steps = 0;
        }
    }

    fn maybe_compile_jit(self: *Checker, frontier_len: u32) BfsError!void {
        assert(self.metadata_valid());
        if (comptime !build_options.enable_jit) return;
        if (self.active_jit_tried()) return;
        const jit_step_thresh: u64 = 300_000;
        const jit_state_thresh: u32 = 4096;
        const jit_frontier_thresh: u32 = 1024;
        if (self.vm.interp_steps < jit_step_thresh and
            self.count() < jit_state_thresh and
            frontier_len < jit_frontier_thresh)
        {
            return;
        }
        assert(self.env.frozen);
        if (self.packed_active) {
            try self.packed_code.ensure_jit(
                self.gpa,
                &self.env.compiled,
                &self.env.pool,
                &self.packed_schema,
            );
        } else {
            try self.env.compiled.ensure_jit(self.gpa, &self.env.pool);
        }
    }

    inline fn advance_packed_level_if_done(self: *Checker, level_end: u32) void {
        if (self.head != level_end) return;
        self.env.reset_scratch();
        if (self.frontier) |*front| {
            front.advance_packed(self.gpa, self.count());
            self.direct_sym.begin_level();
        } else {
            self.advance_record_accs(level_end);
        }
    }

    fn step_serial_state(
        self: *Checker,
        lvl: u32,
        level_end: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.head < level_end);
        assert(self.metadata_valid());
        const sid = self.head;
        self.head += 1;
        self.sync_stats(lvl);
        if (self.packed_active) {
            switch (try self.expand_packed(sid, lvl, deadlock)) {
                .ok => {
                    self.advance_packed_level_if_done(level_end);
                    return self.maybe_periodic_live();
                },
                .failure => |f| return f,
                .fallback_unpacked => return null,
            }
        }
        if (try self.expand(sid, lvl, level_end)) |f| return f;
        if (self.acts.items.len == 0 and deadlock) {
            return .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = sid,
            };
        }
        if (try self.post_expand_step(lvl, level_end)) |f| return f;
        return self.maybe_periodic_live();
    }

    fn post_expand_step(self: *Checker, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        self.perm_memo.clear();
        const at_level_end = self.head == level_end;
        if (self.frontier) |*front| {
            front.reset_expansion(self.env);
            if (try self.advance_or_flush_frontier(front, level_end, level_end, false)) |f| {
                return f;
            }
        } else {
            self.env.reset_scratch();
        }
        if (at_level_end) {
            if (try self.maybe_save_checkpoint(lvl)) |f| return f;
        }
        return null;
    }

    fn disk_frontier_active(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        return !disk_store.is_wasm and self.opts.store_dir != null and
            self.frontier != null and self.env.ctx.io != null;
    }

    fn now_ms(self: *const Checker) i64 {
        assert(self.metadata_valid());
        if (comptime disk_store.is_wasm) return 0;
        const io = self.env.ctx.io orelse return 0;
        const ns = std.Io.Timestamp.now(io, .awake).nanoseconds;
        assert(ns >= 0);
        return @intCast(@divTrunc(ns, std.time.ns_per_ms));
    }

    fn store_failure(
        self: *Checker,
        context: []const u8,
        err: disk_store.StoreError,
    ) BfsError!Failure {
        assert(context.len > 0);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(self.gpa, "{s}: {s}.", .{ context, @errorName(err) });
        assert(msg.len > 0);
        return .{ .status = .runtime_error, .message = msg };
    }

    fn prepare_disk_state(self: *Checker) BfsError!?Failure {
        assert(self.head < self.count());
        const front = &(self.frontier orelse return null);
        if (self.disk_reader == null or front.level <= 1) return null;
        if (self.head < self.disk_batch_end) return null;
        self.disk_refill_batch(front) catch |err| {
            return try self.store_failure("Disk frontier read failed", err);
        };
        assert(self.head < self.disk_batch_end);
        return null;
    }

    fn disk_flush_next(self: *Checker, front: *Frontier) disk_store.StoreError!void {
        assert(self.disk_frontier_active());
        if (front.next_rows.items.len == 0) return;
        const dir = self.opts.store_dir.?;
        if (self.disk_writer == null) {
            self.disk_writer = try disk_store.DiskLevelWriter.init(
                self.gpa,
                self.env.ctx.io,
                dir,
                front.level + 1,
            );
            self.disk_written_lvl = front.level + 1;
        }
        const n = self.n;
        const count_rows = if (n == 0) 0 else front.next_rows.items.len / n;
        std.mem.swap(ValueArena, &self.env.pool.arenas[1], &front.next_level_arena);
        defer std.mem.swap(ValueArena, &self.env.pool.arenas[1], &front.next_level_arena);
        var k: usize = 0;
        while (k < count_rows) : (k += 1) {
            const row_sl = front.next_rows.items[k * n .. (k + 1) * n];
            try self.disk_writer.?.append_row(self.gpa, &self.env.pool, row_sl);
        }
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        self.direct_sym.begin_level();
        front.next_has_shallow = false;
        front.next_rows.clearRetainingCapacity();
        front.next_accs.clearRetainingCapacity();
        front.index.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        assert(front.next_rows.items.len == 0);
    }

    fn disk_advance(self: *Checker, front: *Frontier, end: u32) disk_store.StoreError!void {
        assert(self.disk_frontier_active());
        assert(front.end <= end);
        const dir = self.opts.store_dir.?;
        try self.disk_flush_next(front);
        if (self.disk_writer) |*dw| {
            try dw.finish();
            dw.deinit(self.gpa);
            self.disk_writer = null;
        }
        if (self.disk_reader) |*dr| {
            dr.deinit(self.gpa);
            self.disk_reader = null;
            disk_store.delete_level_file(self.gpa, self.env.ctx.io, dir, self.disk_reading_lvl);
        }
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        self.direct_sym.begin_level();
        front.curr_rows.clearRetainingCapacity();
        front.curr_accs.clearRetainingCapacity();
        front.next_accs.clearRetainingCapacity();
        front.shallow.clearRetainingCapacity();
        front.index.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        front.first = front.end;
        front.end = end;
        front.level += 1;
        front.curr_entries = 0;
        front.curr_ids = 0;
        self.disk_batch_first = front.first;
        self.disk_batch_end = front.first;
        if (front.first < front.end) {
            self.disk_reader = try disk_store.DiskLevelReader.init(
                self.gpa,
                self.env.ctx.io,
                dir,
                front.level,
            );
            self.disk_reading_lvl = front.level;
            try self.disk_refill_batch(front);
        }
    }

    fn disk_batch_cap(self: *const Checker) u32 {
        assert(self.metadata_valid());
        assert(disk_batch_max <= disk_parallel_batch_tight);
        if (!self.can_parallel_base()) return disk_batch_max;
        if (self.opts.workers <= 1 and !self.has_spilled_fps()) return disk_batch_max;
        if (self.opts.fp_spill_threshold > 0) return disk_batch_max;
        if (self.opts.fp_mem_mib > 0 and self.opts.fp_mem_mib <= 32) {
            return disk_parallel_batch_tight;
        }
        return disk_parallel_batch_max;
    }

    fn current_batch_end(self: *const Checker, level_end: u32) u32 {
        assert(self.head < level_end);
        assert(level_end <= self.count());
        if (!self.disk_frontier_active()) {
            if (self.record and self.opts.workers > 1) {
                return @min(level_end, self.head + 16_384);
            }
            if (self.opts.workers > 1 and !self.packed_active) {
                return @min(level_end, self.head + 65_536);
            }
            return level_end;
        }
        const front = &(self.frontier.?);
        if (front.level > 1 and self.disk_reader != null) {
            assert(self.head >= self.disk_batch_first);
            assert(self.head < self.disk_batch_end);
            return @min(level_end, self.disk_batch_end);
        }
        return @min(level_end, self.head + self.disk_batch_cap());
    }

    fn disk_refill_batch(self: *Checker, front: *Frontier) disk_store.StoreError!void {
        assert(self.disk_reader != null);
        assert(self.head < front.end);
        const arena = &self.env.pool.arenas[1];
        Frontier.release_arena(arena, self.env.gpa);
        self.direct_sym.begin_level();
        front.curr_rows.clearRetainingCapacity();
        front.shallow.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        try self.expand_row.resize(self.gpa, self.n);
        var loaded: u32 = 0;
        const limit = @min(self.disk_batch_cap(), front.end - self.head);
        while (loaded < limit) : (loaded += 1) {
            if (loaded >= 64 and arena.entries.items.len >= disk_batch_arena_cap) break;
            const ok = try self.disk_reader.?.next_row(
                self.gpa,
                &self.env.pool,
                self.n,
                self.expand_row.items,
            );
            if (!ok) return error.TruncatedStream;
            try front.curr_rows.appendSlice(self.gpa, self.expand_row.items);
        }
        try self.index_frontier_arena(front);
        self.disk_batch_first = self.head;
        self.disk_batch_end = self.head + loaded;
        assert(loaded > 0);
        assert(loaded <= limit);
    }

    fn index_frontier_arena(self: *Checker, front: *Frontier) error{OutOfMemory}!void {
        const arena = &self.env.pool.arenas[1];
        assert(arena.entries.items.len == arena.fps.items.len);
        front.curr_entries = arena.entries.items.len;
        front.curr_ids = arena.ids.items.len;
        front.shallow.clearRetainingCapacity();
        for (arena.entries.items, 0..) |e, slot_i| {
            if (!e.deep or !e.prep) {
                try front.shallow.append(self.gpa, .{
                    .slot = @intCast(slot_i),
                    .deep = e.deep,
                    .prep = e.prep,
                });
            }
        }
        assert(front.curr_entries == arena.entries.items.len);
    }

    fn model_signature(self: *const Checker) u64 {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        var h = std.hash.Wyhash.init(0x7469_6765_725f_636b);
        const hdr_vals: [4]u32 = .{
            self.n,
            @intCast(self.env.init_preds.items.len),
            @intCast(self.env.actions.items.len),
            @intCast(self.env.invariants.items.len),
        };
        var u32_buf: [4]u8 = undefined;
        for (hdr_vals) |v| {
            std.mem.writeInt(u32, &u32_buf, v, .little);
            h.update(&u32_buf);
        }
        for (self.env.vars.items) |v| {
            h.update(self.env.name_text(v));
            h.update(&.{0});
        }
        const flags: u8 = (@as(u8, @intFromBool(self.has_symmetry())) << 0) |
            (@as(u8, @intFromBool(self.env.view != null)) << 1) |
            (@as(u8, @intFromBool(self.por_plan.active())) << 2) |
            (@as(u8, @intFromBool(self.frontier != null)) << 3) |
            (@as(u8, @intFromBool(self.opts.check_deadlock)) << 4) |
            (@as(u8, @intFromBool(self.env.check_deadlock)) << 5) |
            (@as(u8, @intFromBool(self.effective_deadlock_check())) << 6) |
            (@as(u8, @intFromBool(self.opts.continue_on_error)) << 7);
        const extra: u8 = (@as(u8, @intFromBool(self.exact_keys_active())) << 0) |
            (@as(u8, @intFromBool(self.opts.force_zero_fp)) << 1) |
            (@as(u8, @intFromBool(self.opts.sim_seed_set)) << 2);
        h.update(&.{ flags, extra, self.opts.fp_index });
        var u64_buf: [8]u8 = undefined;
        for ([3]u64{ self.opts.sim_seed, self.opts.sim_aril, self.content_sig }) |v| {
            std.mem.writeInt(u64, &u64_buf, v, .little);
            h.update(&u64_buf);
        }
        return h.final();
    }

    fn maybe_save_checkpoint(self: *Checker, completed_lvl: u32) BfsError!?Failure {
        assert(self.metadata_valid());
        if (comptime disk_store.is_wasm) return null;
        const dir = self.opts.checkpoint_dir orelse return null;
        if (self.env.ctx.io == null) return null;
        var due = false;
        if (self.opts.checkpoint_levels > 0 and completed_lvl % self.opts.checkpoint_levels == 0) {
            due = true;
        }
        const now = self.now_ms();
        if (self.opts.checkpoint_mins > 0) {
            const iv_ms: i64 = @as(i64, self.opts.checkpoint_mins) * 60_000;
            if (now - self.last_ckpt_ms >= iv_ms) due = true;
        }
        if (!due) return null;
        self.save_checkpoint(dir) catch |err| {
            return try self.store_failure("Checkpoint write failed", err);
        };
        self.last_ckpt_ms = now;
        assert(self.last_ckpt_ms >= 0);
        return null;
    }

    fn save_checkpoint(self: *Checker, dir: []const u8) disk_store.StoreError!void {
        assert(dir.len > 0);
        assert(self.metadata_valid());
        if (self.checkpoint_blocked_for_graph()) return error.Unsupported;
        if (self.disk_fp) |*dfp| {
            if (dfp.on_disk_count > 0) try dfp.save_checkpoint(self.gpa, dir);
        }
        if (self.trace_log) |*tl| {
            try tl.write_checkpoint_snapshot(self.gpa, dir, "ckpt_trace.tgrd");
        }
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.gpa);
        try self.encode_ckpt_header(&out);
        try self.encode_ckpt_meta(&out);
        try self.encode_ckpt_fps(&out);
        try self.encode_ckpt_states(&out);
        try disk_store.write_atomic_file(
            self.gpa,
            self.env.ctx.io,
            dir,
            "checkpoint.tgrd",
            .checkpoint,
            out.items,
        );
    }

    fn encode_ckpt_header(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.metadata_valid());
        const gpa = self.gpa;
        var flags: u8 = 0;
        if (self.frontier != null) flags |= ckpt_flag_frontier;
        if (self.has_spilled_fps()) flags |= ckpt_flag_disk_fp;
        if (self.trace_log != null) flags |= ckpt_flag_trace_log;
        try disk_store.put_u32(gpa, out, ckpt_format_version);
        try disk_store.put_u64(gpa, out, self.model_signature());
        try disk_store.put_u32(gpa, out, self.n);
        try disk_store.put_u8(gpa, out, flags);
        try disk_store.put_u64(gpa, out, self.generated);
        try disk_store.put_u64(gpa, out, self.init_generated);
        try disk_store.put_u64(gpa, out, self.init_distinct);
        try disk_store.put_u32(gpa, out, self.depth);
        try disk_store.put_u32(gpa, out, self.head);
        try disk_store.put_u32(gpa, out, self.count());
        try disk_store.put_u32(gpa, out, self.outdeg_count);
        try disk_store.put_u64(gpa, out, self.outdeg_sum);
        const fl: u32 = if (self.frontier) |*fr| fr.level else 0;
        const ff: u32 = if (self.frontier) |*fr| fr.first else 0;
        const fe: u32 = if (self.frontier) |*fr| fr.end else 0;
        try disk_store.put_u32(gpa, out, fl);
        try disk_store.put_u32(gpa, out, ff);
        try disk_store.put_u32(gpa, out, fe);
        assert(out.items.len > 0);
    }

    inline fn put_u32_slice(
        gpa: std.mem.Allocator,
        out: *std.ArrayList(u8),
        items: anytype,
    ) error{OutOfMemory}!void {
        try disk_store.put_u32(gpa, out, @intCast(items.len));
        for (items) |v| try disk_store.put_u32(gpa, out, v);
    }

    fn encode_ckpt_meta(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.metadata_valid());
        const gpa = self.gpa;
        if (self.trace_log == null) {
            for (self.parent.items) |p| try disk_store.put_u32(gpa, out, p);
            if (self.frontier != null) {
                try put_u32_slice(gpa, out, self.step.items);
                try put_u32_slice(gpa, out, self.step_act.items);
            } else {
                for (self.level.items) |l| try disk_store.put_u32(gpa, out, l);
                for (self.act.items) |a| try disk_store.put_i32(gpa, out, a);
            }
        }
        try put_u32_slice(gpa, out, self.state_perm.items);
        try put_u32_slice(gpa, out, self.outdeg.items);
        assert(out.items.len > 0);
    }

    fn encode_ckpt_fps(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        const gpa = self.gpa;
        const has_ids = self.fps.ids.len != 0;
        try disk_store.put_u32(gpa, out, @intCast(self.fps.size));
        try disk_store.put_u8(gpa, out, @intFromBool(has_ids));
        var written: usize = 0;
        for (self.fps.groups, 0..) |*grp, g| {
            for (0..fpset_mod.group_width) |lane| {
                if (grp.ctrl[lane] == 0) continue;
                try disk_store.put_u64(gpa, out, grp.fps[lane].lo);
                try disk_store.put_u64(gpa, out, grp.fps[lane].hi);
                if (has_ids) {
                    const sid = self.fps.ids[g * fpset_mod.group_width + lane];
                    try disk_store.put_u32(gpa, out, sid);
                }
                written += 1;
            }
        }
        assert(written == self.fps.size);
    }

    fn encode_ckpt_states(self: *Checker, out: *std.ArrayList(u8)) disk_store.StoreError!void {
        assert(self.metadata_valid());
        const n = self.n;
        const gpa = self.gpa;
        // Initial states (always permanent in self.states).
        var i: usize = 0;
        while (i < self.init_distinct) : (i += 1) {
            const r = self.states.items[i * n .. (i + 1) * n];
            try disk_store.encode_row(gpa, &self.env.pool, r, out);
        }
        if (self.frontier) |*front| {
            if (front.level <= 1 or self.head >= front.end) return;
            const want_rows = front.end - self.head;
            if (self.disk_reader != null) {
                var tmp_rd = try disk_store.DiskLevelReader.init(
                    gpa,
                    self.env.ctx.io,
                    self.opts.store_dir.?,
                    front.level,
                );
                defer tmp_rd.deinit(gpa);
                var dec_arena: ValueArena = .{};
                std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
                defer {
                    Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
                    self.direct_sym.begin_level();
                    std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
                }
                const row_buf = try gpa.alloc(ValueId, n);
                defer gpa.free(row_buf);
                var idx: u32 = front.first;
                while (idx < front.end) : (idx += 1) {
                    const ok = try tmp_rd.next_row(gpa, &self.env.pool, n, row_buf);
                    if (!ok) return error.TruncatedStream;
                    if (idx >= self.head) {
                        try disk_store.encode_row(gpa, &self.env.pool, row_buf, out);
                    }
                    Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
                    self.direct_sym.begin_level();
                }
            } else {
                var k: usize = 0;
                while (k < want_rows) : (k += 1) {
                    const r = front.curr_rows.items[(self.head - front.first + k) * n ..][0..n];
                    try disk_store.encode_row(gpa, &self.env.pool, r, out);
                }
            }
        } else {
            var sid: usize = @intCast(self.init_distinct);
            while (sid < self.count()) : (sid += 1) {
                const r = self.states.items[sid * n .. (sid + 1) * n];
                try disk_store.encode_row(gpa, &self.env.pool, r, out);
            }
        }
    }

    fn reset_partial_ckpt(self: *Checker) void {
        assert(self.n == self.env.var_count());
        self.generated = 0;
        self.init_generated = 0;
        self.depth = 0;
        self.head = 0;
        self.cached_level = 0;
        self.cached_level_end = 0;
        self.total_distinct = 0;
        self.init_distinct = 0;
        self.outdeg_count = 0;
        self.outdeg_sum = 0;
        self.parent.clearRetainingCapacity();
        self.step.clearRetainingCapacity();
        self.step_act.clearRetainingCapacity();
        self.level.clearRetainingCapacity();
        self.act.clearRetainingCapacity();
        self.states.clearRetainingCapacity();
        self.state_perm.clearRetainingCapacity();
        self.outdeg.clearRetainingCapacity();
        self.fps.clear();
        if (self.frontier) |*front| {
            if (front.curr_entries != 0) {
                Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
            }
            front.first = 0;
            front.end = 0;
            front.level = 1;
            front.curr_rows.clearRetainingCapacity();
            front.curr_entries = 0;
            front.curr_ids = 0;
            front.shallow.clearRetainingCapacity();
            front.curr_remap.clear();
            front.temp_remap.clear();
            front.index.clearRetainingCapacity();
        }
        if (self.disk_reader) |*dr| {
            dr.deinit(self.gpa);
            self.disk_reader = null;
        }
        self.disk_batch_first = 0;
        self.disk_batch_end = 0;
        self.disk_reading_lvl = 0;
        if (self.trace_log) |*tl| {
            tl.deinit(self.gpa);
            self.trace_log = null;
        }
        if (self.disk_fp) |*dfp| {
            dfp.deinit(self.gpa);
            self.disk_fp = null;
        }
        assert(self.metadata_valid());
    }

    fn load_checkpoint(self: *Checker, dir: []const u8) BfsError!?Failure {
        assert(dir.len > 0);
        assert(self.count() == 0);
        const payload = disk_store.read_verified_file(
            self.gpa,
            self.env.ctx.io,
            dir,
            "checkpoint.tgrd",
            .checkpoint,
        ) catch |err| return try self.store_failure("Checkpoint recovery failed", err);
        defer self.gpa.free(payload);
        var cur: disk_store.Cursor = .{ .data = payload };
        self.decode_ckpt_all(dir, &cur) catch |err| {
            self.reset_partial_ckpt();
            return try self.store_failure("Checkpoint recovery failed", err);
        };
        if (cur.pos != payload.len) {
            self.reset_partial_ckpt();
            return try self.store_failure("Checkpoint recovery failed", error.CorruptData);
        }
        self.cached_level = 0;
        self.cached_level_end = 0;
        assert(self.metadata_valid());
        return null;
    }

    fn read_ckpt_header(cur: *disk_store.Cursor) disk_store.StoreError!CkptHeader {
        assert(cur.data.len > 0);
        assert(cur.pos <= cur.data.len);
        return .{
            .version = try cur.read_u32(),
            .sig = try cur.read_u64(),
            .n_vars = try cur.read_u32(),
            .flags = try cur.read_u8(),
            .generated = try cur.read_u64(),
            .init_generated = try cur.read_u64(),
            .init_distinct = try cur.read_u64(),
            .depth = try cur.read_u32(),
            .head = try cur.read_u32(),
            .total = try cur.read_u32(),
            .outdeg_count = try cur.read_u32(),
            .outdeg_sum = try cur.read_u64(),
            .fl = try cur.read_u32(),
            .ff = try cur.read_u32(),
            .fe = try cur.read_u32(),
        };
    }

    fn validate_ckpt_header(self: *const Checker, hdr: CkptHeader) disk_store.StoreError!void {
        assert(self.count() == 0);
        assert(self.n == self.env.var_count());
        if (hdr.version != ckpt_format_version) return error.SignatureMismatch;
        const valid_mask = ckpt_flag_frontier | ckpt_flag_disk_fp | ckpt_flag_trace_log;
        if ((hdr.flags & ~valid_mask) != 0) return error.CorruptData;
        const is_front = (hdr.flags & ckpt_flag_frontier) != 0;
        const has_disk_fp = (hdr.flags & ckpt_flag_disk_fp) != 0;
        const has_trace_log = (hdr.flags & ckpt_flag_trace_log) != 0;
        if (hdr.sig != self.model_signature() or hdr.n_vars != self.n or
            is_front != (self.frontier != null)) return error.SignatureMismatch;
        if ((has_disk_fp or has_trace_log) and !is_front) return error.CorruptData;
        if (hdr.total > disk_seen_id or hdr.head > hdr.total or
            hdr.init_distinct > hdr.total) return error.CorruptData;
        if (hdr.total > 0 and hdr.init_distinct == 0) return error.CorruptData;
        if (hdr.init_generated < hdr.init_distinct or
            hdr.generated < hdr.total) return error.CorruptData;
        if (hdr.outdeg_count > hdr.head) return error.CorruptData;
        if (is_front) {
            if (hdr.fl < 1 or hdr.ff > hdr.head or hdr.head > hdr.fe or
                hdr.fe > hdr.total) return error.CorruptData;
            if (hdr.fl == 1 and
                (hdr.fe != hdr.init_distinct or hdr.total != hdr.init_distinct))
            {
                return error.CorruptData;
            }
        } else if (hdr.fl != 0 or hdr.ff != 0 or hdr.fe != 0) {
            return error.CorruptData;
        }
    }

    fn decode_ckpt_all(
        self: *Checker,
        dir: []const u8,
        cur: *disk_store.Cursor,
    ) disk_store.StoreError!void {
        assert(self.count() == 0);
        assert(dir.len > 0);
        assert(!self.checkpoint_blocked_for_graph());
        const hdr = try read_ckpt_header(cur);
        try self.validate_ckpt_header(hdr);
        const has_disk_fp = (hdr.flags & ckpt_flag_disk_fp) != 0;
        const has_trace_log = (hdr.flags & ckpt_flag_trace_log) != 0;
        self.generated = hdr.generated;
        self.init_generated = hdr.init_generated;
        self.init_distinct = hdr.init_distinct;
        self.depth = hdr.depth;
        self.head = hdr.head;
        self.outdeg_count = hdr.outdeg_count;
        self.outdeg_sum = hdr.outdeg_sum;
        try self.decode_ckpt_meta(dir, cur, hdr, has_trace_log);
        self.total_distinct = hdr.total;
        try self.decode_ckpt_fps(cur, hdr);
        if (has_disk_fp) {
            try self.decode_ckpt_disk_fp(dir);
            const sum_fps = std.math.add(u64, self.fps.size, self.disk_fp.?.on_disk_count) catch
                return error.CorruptData;
            if (sum_fps != hdr.total) return error.CorruptData;
        }
        try self.decode_ckpt_states(cur, hdr.total, hdr.fl, hdr.ff, hdr.fe);
        assert(self.count() == hdr.total);
    }

    fn decode_ckpt_disk_fp(self: *Checker, dir: []const u8) disk_store.StoreError!void {
        assert(dir.len > 0);
        assert(self.disk_fp == null);
        const work_dir = self.opts.store_dir orelse dir;
        const budget = self.fp_budget orelse disk_store.compute_fp_budget(
            if (self.opts.fp_mem_mib > 0) self.opts.fp_mem_mib else 64,
            self.opts.fp_spill_threshold,
        );
        const same_dir = std.mem.eql(u8, dir, work_dir);
        self.disk_fp = try disk_store.DiskFpStore.open_from_manifest(
            self.gpa,
            self.env.ctx.io,
            dir,
            "ckpt_fp_manifest.tgrd",
            work_dir,
            budget,
            same_dir,
        );
        self.fp_budget = budget;
        self.fp_spill_limit = budget.hot_limit;
        self.disk_fp_dir = work_dir;
        assert(self.disk_fp.?.on_disk_count > 0);
    }

    fn decode_ckpt_meta(
        self: *Checker,
        dir: []const u8,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
        has_trace_log: bool,
    ) disk_store.StoreError!void {
        assert(self.parent.items.len == 0);
        assert(dir.len > 0);
        assert(hdr.init_distinct <= hdr.total);
        const gpa = self.gpa;
        if (has_trace_log) {
            if (self.trace_log) |*old| {
                old.deinit(gpa);
                self.trace_log = null;
                const work_dir = self.opts.store_dir orelse dir;
                self.trace_log = try disk_store.DiskTraceLog.load_from_checkpoint(
                    gpa,
                    self.env.ctx.io,
                    dir,
                    "ckpt_trace.tgrd",
                    work_dir,
                    "trace.tgrd",
                    hdr.total,
                );
                if (self.trace_log.?.total_count != hdr.total) return error.CorruptData;
            } else {
                try disk_store.DiskTraceLog.load_checkpoint_into_ram(
                    gpa,
                    self.env.ctx.io,
                    dir,
                    "ckpt_trace.tgrd",
                    hdr.total,
                    hdr.init_distinct,
                    self.por_plan.active(),
                    &self.parent,
                    &self.step,
                    &self.step_act,
                );
            }
        } else {
            try self.decode_ckpt_ram_trace(cur, hdr);
        }
        try self.decode_ckpt_perm_outdeg(cur, hdr);
    }

    fn decode_ckpt_perm_outdeg(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.state_perm.items.len == 0);
        assert(self.outdeg.items.len == 0);
        assert(cur.pos <= cur.data.len);
        const gpa = self.gpa;
        const splen = try cur.read_u32();
        const expect_sp: u32 = if (self.perms.items.len > 0) hdr.total else 0;
        if (splen != expect_sp) return error.CorruptData;
        if (cur.data.len - cur.pos < @as(u64, splen) * 4) return error.TruncatedStream;
        try self.state_perm.resize(gpa, splen);
        for (self.state_perm.items) |*sp| {
            const p = try cur.read_u32();
            if (p >= self.perms.items.len) return error.CorruptData;
            sp.* = p;
        }
        const odlen = try cur.read_u32();
        if (cur.data.len - cur.pos < @as(u64, odlen) * 4) return error.TruncatedStream;
        try self.outdeg.resize(gpa, odlen);
        var sum_cnt: u64 = 0;
        var sum_val: u64 = 0;
        for (self.outdeg.items, 0..) |*od, deg| {
            const c = try cur.read_u32();
            od.* = c;
            sum_cnt = std.math.add(u64, sum_cnt, c) catch return error.CorruptData;
            const term = std.math.mul(u64, deg, c) catch return error.CorruptData;
            sum_val = std.math.add(u64, sum_val, term) catch return error.CorruptData;
        }
        if (sum_cnt != hdr.outdeg_count or sum_val != hdr.outdeg_sum) return error.CorruptData;
    }

    fn decode_ckpt_ram_trace(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.parent.items.len == 0);
        assert(hdr.init_distinct <= hdr.total);
        const gpa = self.gpa;
        if (self.trace_log) |*old| {
            old.deinit(gpa);
            self.trace_log = null;
        }
        if (cur.data.len - cur.pos < @as(u64, hdr.total) * 4) return error.TruncatedStream;
        try self.parent.resize(gpa, hdr.total);
        for (self.parent.items, 0..) |*p, sid| {
            const pv = try cur.read_u32();
            if (sid < hdr.init_distinct) {
                if (pv != no_parent) return error.CorruptData;
            } else if (pv >= sid) {
                return error.CorruptData;
            }
            p.* = pv;
        }
        if (self.frontier != null) {
            try self.decode_ckpt_frontier_trace(cur, hdr);
        } else {
            try self.decode_ckpt_full_trace(cur, hdr);
        }
        assert(self.parent.items.len == hdr.total);
    }

    fn decode_ckpt_frontier_trace(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.frontier != null);
        assert(self.step.items.len == 0);
        assert(self.step_act.items.len == 0);
        const gpa = self.gpa;
        const slen = try cur.read_u32();
        if (@as(u64, slen) + hdr.init_distinct != hdr.total) return error.CorruptData;
        if (cur.data.len - cur.pos < @as(u64, slen) * 4) return error.TruncatedStream;
        try self.step.resize(gpa, slen);
        for (self.step.items) |*s| s.* = try cur.read_u32();
        const salen = try cur.read_u32();
        const expect_sa: u32 = if (self.por_plan.active()) slen else 0;
        if (salen != expect_sa) return error.CorruptData;
        if (cur.data.len - cur.pos < @as(u64, salen) * 4) return error.TruncatedStream;
        try self.step_act.resize(gpa, salen);
        for (self.step_act.items) |*sa| {
            const v = try cur.read_u32();
            if (v > std.math.maxInt(u16) or v >= self.env.actions.items.len) {
                return error.CorruptData;
            }
            sa.* = @intCast(v);
        }
    }

    fn decode_ckpt_full_trace(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.frontier == null);
        assert(self.level.items.len == 0);
        assert(self.act.items.len == 0);
        const gpa = self.gpa;
        if (cur.data.len - cur.pos < @as(u64, hdr.total) * 8) return error.TruncatedStream;
        try self.level.resize(gpa, hdr.total);
        var prev_lvl: u32 = 1;
        for (self.level.items, 0..) |*l, sid| {
            const lv = try cur.read_u32();
            if (sid < hdr.init_distinct) {
                if (lv != 1) return error.CorruptData;
            } else {
                if (lv < 2 or lv < prev_lvl) return error.CorruptData;
                prev_lvl = lv;
            }
            l.* = lv;
        }
        try self.act.resize(gpa, hdr.total);
        for (self.act.items, 0..) |*a, sid| {
            const av = try cur.read_i32();
            if (sid < hdr.init_distinct) {
                if (av != -1) return error.CorruptData;
            } else if (av < 0 or @as(usize, @intCast(av)) >= self.env.actions.items.len) {
                return error.CorruptData;
            }
            a.* = av;
        }
    }

    fn decode_ckpt_fps(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.fps.size == 0);
        assert(cur.pos <= cur.data.len);
        const n_fps = try cur.read_u32();
        const has_ids = try cur.read_u8();
        if (has_ids > 1 or (has_ids != 0) != (self.fps.ids.len != 0)) return error.CorruptData;
        const has_disk_fp = (hdr.flags & ckpt_flag_disk_fp) != 0;
        if ((!has_disk_fp and n_fps != hdr.total) or n_fps > hdr.total) return error.CorruptData;
        const rec_bytes: u64 = if (has_ids != 0) 20 else 16;
        if (cur.data.len - cur.pos < @as(u64, n_fps) * rec_bytes) return error.TruncatedStream;
        var i: u32 = 0;
        while (i < n_fps) : (i += 1) {
            const lo = try cur.read_u64();
            const hi = try cur.read_u64();
            const sid: u32 = if (has_ids != 0) try cur.read_u32() else 0;
            if (has_ids != 0 and sid >= hdr.total) return error.CorruptData;
            if ((try self.fps.put(self.gpa, .{ .lo = lo, .hi = hi }, sid)) != null) {
                return error.CorruptData;
            }
        }
        assert(self.fps.size == n_fps);
    }

    fn decode_ckpt_states(
        self: *Checker,
        cur: *disk_store.Cursor,
        total: u32,
        fl: u32,
        ff: u32,
        fe: u32,
    ) disk_store.StoreError!void {
        assert(self.states.items.len == 0);
        const n = self.n;
        const gpa = self.gpa;
        const row_buf = try gpa.alloc(ValueId, n);
        defer gpa.free(row_buf);
        const perm_rows: usize = if (self.frontier != null) @intCast(self.init_distinct) else total;
        var i: usize = 0;
        while (i < perm_rows) : (i += 1) {
            try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
            self.store_permanent_row(row_buf) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else error.CorruptData;
            };
            self.env.reset_scratch();
        }
        if (self.frontier) |*front| {
            front.level = fl;
            front.first = ff;
            front.end = fe;
            if (fl <= 1 or self.head >= fe) return;
            const rem = fe - self.head;
            if (self.disk_frontier_active()) {
                const sdir = self.opts.store_dir.?;
                var dw = try disk_store.DiskLevelWriter.init(gpa, self.env.ctx.io, sdir, fl);
                errdefer dw.deinit(gpa);
                var k: u32 = 0;
                while (k < rem) : (k += 1) {
                    try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
                    try dw.append_row(gpa, &self.env.pool, row_buf);
                    self.env.reset_scratch();
                }
                try dw.finish();
                dw.deinit(gpa);
                front.first = self.head;
                self.disk_reader = try disk_store.DiskLevelReader.init(
                    gpa,
                    self.env.ctx.io,
                    sdir,
                    fl,
                );
                self.disk_reading_lvl = fl;
                try self.disk_refill_batch(front);
            } else {
                front.first = self.head;
                var k: u32 = 0;
                while (k < rem) : (k += 1) {
                    try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
                    try front.curr_rows.appendSlice(gpa, row_buf);
                }
                try self.index_frontier_arena(front);
            }
        }
    }

    fn current_level_end(self: *Checker, lvl: u32) u32 {
        assert(self.head < self.count());
        assert(lvl >= 1);
        if (self.frontier) |*front| return front.end;
        const total = self.count();
        if (self.cached_level == lvl and self.cached_level_end > self.head and
            self.cached_level_end <= total and
            (self.cached_level_end == total or self.level.items[self.cached_level_end] != lvl))
        {
            return self.cached_level_end;
        }
        var end = self.head + 1;
        while (end < total and self.level.items[end] == lvl) : (end += 1) {}
        self.cached_level = lvl;
        self.cached_level_end = end;
        assert(end > self.head);
        assert(end <= total);
        return end;
    }

    fn can_parallel_base(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        if (comptime builtin.target.os.tag == .freestanding) return false;
        if (self.parallel_disabled) return false;
        if (!self.env.compiled.parallel_safe) return false;
        if (self.hooks) |h| {
            if (h.on_step_fn != null) return false;
        }
        if (self.env.possible.items.len > 0) return false;
        if (self.opts.continue_on_error) return false;
        return true;
    }

    fn parallel_work_ready(self: *const Checker, frontier_len: u32) bool {
        assert(self.metadata_valid());
        assert(self.opts.workers >= 1);
        const spilled_disk = self.disk_frontier_active() and self.has_spilled_fps();
        if (self.parallel_min_frontier != parallel_frontier_min_default or spilled_disk) {
            return frontier_len >= self.parallel_min_frontier;
        }
        if (!self.packed_active or self.has_symmetry()) {
            return frontier_len >= parallel_frontier_min_default;
        }
        const spawned = self.worker_pool != null;
        const packed_jit = self.packed_code.jit.buf.code_ptr != null;
        if (self.record or !packed_jit or self.eval_fallbacks >= 64) {
            const min_lvl: u32 = if (spawned)
                parallel_packed_level_min
            else
                parallel_packed_level_min * 2;
            return frontier_len >= min_lvl;
        }
        const min_f: u32 = if (spawned) parallel_packed_level_min else parallel_packed_spawn_min;
        if (frontier_len < min_f) return false;
        const large_f: u32 = if (spawned)
            parallel_packed_large_level
        else
            parallel_packed_large_frontier;
        if (frontier_len >= large_f) return true;
        const avg_gen: u64 = if (self.head >= 16)
            @max(self.generated / self.head, 1)
        else
            @max(@as(u64, @intCast(self.env.actions.items.len)), 4);
        const work_est: u64 = @as(u64, frontier_len) * avg_gen;
        const w_eff: u64 = @min(@as(u64, self.opts.workers), 8);
        const work_min: u64 = if (spawned) 8_192 * w_eff else 65_536 + 8_192 * w_eff;
        return work_est >= work_min;
    }

    fn can_parallel_level(self: *const Checker, frontier_len: u32) bool {
        assert(self.metadata_valid());
        assert(self.opts.workers >= 1);
        if (comptime !build_options.enable_threads) return false;
        if (!self.can_parallel_base() or self.env.loaded_trace_len > 0) return false;
        const spilled_disk = self.disk_frontier_active() and self.has_spilled_fps();
        if (self.opts.workers <= 1 and !spilled_disk) return false;
        return self.parallel_work_ready(frontier_len);
    }

    inline fn read_packed_row(
        self: *const Checker,
        sid: u32,
        buf: *[packed_row.max_flat_slots]packed_row.LeafId,
    ) []const packed_row.LeafId {
        assert(self.packed_active);
        const stride: usize = self.packed_schema.total_slots;
        if (self.frontier) |*front| {
            assert(sid >= front.first);
            return front.curr_packed.items[(sid - front.first) * stride ..][0..stride];
        }
        return self.packed_all.read_row(sid, buf);
    }

    fn advance_record_accs(self: *Checker, next_first: u32) void {
        assert(self.packed_active);
        assert(self.frontier == null);
        value.truncate_list(&self.record_curr_accs, 0);
        std.mem.swap(std.ArrayList(value.Fp128), &self.record_curr_accs, &self.record_next_accs);
        self.record_accs_first = next_first;
        assert(self.record_curr_accs.items.len == self.count() - next_first);
    }

    const ViewHead = struct { nid: ast.NodeId, env_id: u32, var_idx: ?u6 = null };

    /// Peels labels and zero-arity definitions off a VIEW expression: stops at a state variable
    /// (`var_idx` set) or at the first other node, which the caller classifies.
    fn peel_view_node(
        self: *const Checker,
        nid0: ast.NodeId,
        env0: u32,
    ) ?ViewHead {
        assert(nid0 != intern.invalid_id);
        assert(env0 < self.env.cells.items.len);
        assert(self.n <= 64);
        var nid = nid0;
        var env_id = env0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            switch (self.env.node(nid)) {
                .label => |lb| nid = lb.body,
                .ident => |id| {
                    const res = self.env.resolve_ref(
                        id.name,
                        id.module_alias,
                        env_id,
                        &.{},
                    ) catch return null;
                    if (res.kind != .sym) return null;
                    if (res.sym.kind == .variable) {
                        const vi = self.env.var_index.get(res.name) orelse return null;
                        if (vi >= self.n) return null;
                        return .{ .nid = nid, .env_id = env_id, .var_idx = @intCast(vi) };
                    }
                    if (res.sym.kind != .def) return null;
                    var d = res.sym.id;
                    var sc = res.scope;
                    var oh: u8 = 0;
                    while (oh < 8) : (oh += 1) {
                        if (self.env.def_impure.items[d]) return null;
                        const ov = self.env.def_over.get(d) orelse break;
                        if (ov.val != none or ov.def == intern.invalid_id or ov.table_len > 0 or
                            ov.builtin != intern.invalid_id) return null;
                        d = ov.def;
                        sc = self.env.over_scope(ov);
                    } else return null;
                    const def = self.env.def_of(d);
                    if (def.body == intern.invalid_id or def.is_recursive or
                        self.env.def_params(d).len != 0) return null;
                    nid = def.body;
                    env_id = self.env.scopes.items[sc].root;
                },
                else => return .{ .nid = nid, .env_id = env_id },
            }
        }
        return null;
    }

    fn resolve_single_view_var(
        self: *const Checker,
        nid0: ast.NodeId,
        env0: u32,
    ) ?u6 {
        assert(nid0 != intern.invalid_id);
        assert(env0 < self.env.cells.items.len);
        assert(self.n <= 64);
        const head = self.peel_view_node(nid0, env0) orelse return null;
        return head.var_idx;
    }

    fn resolve_view_var_mask(self: *const Checker) ?u64 {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        const v = self.env.view orelse return std.math.maxInt(u64);
        if (self.n == 0 or self.n > 64) return null;
        const head = self.peel_view_node(v.node, v.env) orelse return null;
        if (head.var_idx) |vi| return @as(u64, 1) << vi;
        const o = switch (self.env.node(head.nid)) {
            .op => |o| o,
            else => return null,
        };
        if (o.kind != .tuple) return null;
        const args = self.env.node_ids(o.args);
        if (args.len == 0) return null;
        var mask: u64 = 0;
        for (args) |arg| {
            const vi = self.resolve_single_view_var(arg, head.env_id) orelse return null;
            mask |= @as(u64, 1) << vi;
        }
        return if (mask != 0) mask else null;
    }

    fn can_init_packed(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(!self.packed_active);
        if (self.packed_disabled or self.env.loaded_trace_len > 0) return false;
        if (self.frontier == null and (!self.record or !self.allow_packed_record)) return false;
        if (self.hooks) |h| {
            if (h.on_step_fn != null) return false;
            if (h.periodic_live_fn != null and h.periodic_live_packed_fn == null) return false;
        }
        const bad_view = self.resolve_view_var_mask() == null or
            (self.env.view != null and (self.has_symmetry() or self.record));
        const bad_sym = self.has_symmetry() and (self.direct_sym.small_m < 2 or self.record);
        return !(self.disk_frontier_active() or self.opts.store_dir != null or
            self.fp_spill_limit > 0 or self.opts.checkpoint_mins > 0 or
            self.opts.checkpoint_levels > 0 or bad_view or
            bad_sym or self.por_plan.active() or
            self.opts.continue_on_error or self.opts.wants_exact_graph() or
            self.exact_keys_active() or self.opts.force_zero_fp or
            !self.env.compiled.parallel_safe);
    }

    fn try_init_packed(self: *Checker) BfsError!void {
        assert(self.metadata_valid());
        assert(!self.packed_active);
        if (!self.can_init_packed()) return;
        const n_inits = self.count();
        if (self.n == 0 or self.n > packed_row.max_vars or n_inits == 0) return;
        var schema = packed_row.PackedSchema.infer_from_inits_ext(
            self.gpa,
            &self.env.pool,
            self.states.items[0 .. n_inits * self.n],
            self.n,
            &self.env.compiled.var_subset_univ,
            &self.packed_var_max_depth,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return,
        };
        if (!schema.active) {
            if (self.packed_restarts > 0) self.packed_disabled = true;
            return;
        }
        errdefer schema.deinit(self.gpa);
        schema.view_var_mask = self.resolve_view_var_mask().?;
        var leaves: packed_row.PackedLeafPool = .empty;
        errdefer leaves.deinit(self.gpa);
        const dst_list = if (self.frontier) |*front| &front.curr_packed else &self.packed_rows;
        if (!try self.pack_init_rows(&schema, &leaves, dst_list, n_inits)) {
            dst_list.clearRetainingCapacity();
            leaves.deinit(self.gpa);
            schema.deinit(self.gpa);
            return;
        }
        var sym_plan: PackedSymPlan = .{};
        errdefer sym_plan.deinit(self.gpa);
        if (self.has_symmetry()) {
            const sym_ok = try self.init_packed_sym_plan(&schema, &leaves, &sym_plan);
            if (!sym_ok) {
                sym_plan.deinit(self.gpa);
                dst_list.clearRetainingCapacity();
                leaves.deinit(self.gpa);
                schema.deinit(self.gpa);
                return;
            }
        }
        try self.rehash_inits_packed(&schema, &leaves, &sym_plan, dst_list.items, n_inits);
        if (self.frontier == null) {
            var store = packed_row.PackedRowStore.init(schema.total_slots, schema.has_raw_slots);
            errdefer store.deinit(self.gpa);
            const stride: usize = schema.total_slots;
            var i: u32 = 0;
            while (i < n_inits) : (i += 1) {
                try store.append_row(self.gpa, dst_list.items[i * stride ..][0..stride]);
            }
            dst_list.clearRetainingCapacity();
            self.packed_all = store;
            self.states.clearAndFree(self.gpa);
        }
        self.packed_schema = schema;
        schema = .empty;
        self.packed_leaves = leaves;
        leaves = .empty;
        self.packed_sym = sym_plan;
        sym_plan = .{};
        self.packed_active = true;
        if (self.env.view != null) self.view_keys.clearAndFree(self.gpa);
        self.pure_state_constraints_only = self.compute_pure_state_constraints_only();
        try self.init_packed_tables();
        self.packed_inv_read_mask = self.compute_packed_inv_read_mask();
        try self.try_init_dense_bitmap(n_inits);
    }

    fn compute_packed_inv_read_mask(self: *const Checker) u64 {
        assert(self.packed_active);
        assert(self.env.frozen);
        if (self.env.invariants.items.len == 0) return 0;
        const compiled = self.env.compiled.invariants;
        if (compiled.len < self.env.invariants.items.len) return std.math.maxInt(u64);
        var mask: u64 = 0;
        for (self.env.invariants.items, 0..) |inv, i| {
            const ci = compiled[i];
            if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total) {
                return std.math.maxInt(u64);
            }
            if (ci.all_covered) continue;
            if (ci.clause_len == 0) {
                mask |= ci.read_cur_mask;
                continue;
            }
            const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
            for (clauses) |cl| {
                if (cl.kind == .subset_univ) {
                    if (self.packed_schema.bitset_univ_of_var(cl.target_var)) |univ| {
                        if (univ.univ_set == cl.range_set) continue;
                    }
                }
                mask |= cl.read_cur_mask;
            }
        }
        return mask;
    }

    fn find_var_dense_rc(self: *const Checker, vi: usize) ?u16 {
        assert(self.packed_active);
        assert(vi < self.packed_schema.n_vars);
        assert(self.env.frozen);
        const compiled = self.env.compiled.invariants;
        const root_idx = self.packed_schema.var_roots[vi];
        const nd = self.packed_schema.nodes[root_idx];
        for (self.env.invariants.items, 0..) |inv, i| {
            if (i >= compiled.len) break;
            const ci = compiled[i];
            if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total) continue;
            if (ci.clause_len == 0) continue;
            const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
            for (clauses) |cl| {
                if (cl.target_var != vi or cl.range_cache_idx >= self.env.compiled.range_sets.len) {
                    continue;
                }
                if (cl.kind == .fcn_set1 and nd.kind != .leaf and nd.kind != .bitset_set and
                    node_all_direct_leaves(&self.packed_schema, root_idx))
                {
                    return cl.range_cache_idx;
                }
                if (cl.kind == .fcn_set2 and nd.kind != .leaf and nd.kind != .bitset_set and
                    nd.uniform and nd.child_node < self.packed_schema.nodes.len and
                    node_all_direct_leaves(&self.packed_schema, nd.child_node))
                {
                    return cl.range_cache_idx;
                }
            }
        }
        return null;
    }

    fn sync_dense_ords(self: *Checker) BfsError!void {
        assert(self.packed_active);
        assert(self.dense_active);
        const n_leaves: usize = self.packed_leaves.count();
        assert(n_leaves <= std.math.maxInt(u32));
        const pool = &self.env.pool;
        for (0..self.dense_rc_elems.len) |ri| {
            const elems = self.dense_rc_elems[ri];
            if (elems.len == 0) continue;
            const ord_row = &self.dense_ord_rows[ri];
            if (ord_row.items.len >= n_leaves) continue;
            try ord_row.ensureTotalCapacity(self.gpa, n_leaves);
            for (ord_row.items.len..n_leaves) |lid| {
                const lvid = self.packed_leaves.val_of(@intCast(lid));
                var found: u16 = general_ir.invalid_u16;
                for (elems, 0..) |ev, j| {
                    const eq = pool.value_eq(lvid, ev) catch |e|
                        if (e == error.OutOfMemory) return error.OutOfMemory else false;
                    if (!eq) continue;
                    found = @intCast(j);
                    break;
                }
                ord_row.appendAssumeCapacity(found);
            }
        }
        if (self.dense_flat_table.len > 0) self.rebuild_dense_flat_table();
    }

    fn rebuild_dense_flat_table(self: *Checker) void {
        assert(self.packed_active);
        assert(self.dense_active);
        const n_slots: usize = self.packed_schema.total_slots;
        assert(self.dense_flat_table.len == n_slots * 256);
        const invalid_w: u32 = 0x8000_0000;
        for (0..n_slots) |si| {
            const slot_tbl = self.dense_flat_table[si * 256 ..][0..256];
            @memset(slot_tbl, invalid_w);
            const w = self.dense_slot_weight[si];
            const rc = self.dense_slot_rc[si];
            if (rc == general_ir.invalid_u16) {
                const lim: usize = @min(@as(usize, self.dense_slot_radix[si]), 256);
                for (0..lim) |v| slot_tbl[v] = @as(u32, @intCast(v)) * w;
            } else {
                const ords = self.dense_ord_rows[rc].items;
                const lim: usize = @min(ords.len, 256);
                for (0..lim) |lid| {
                    const o = ords[lid];
                    if (o != general_ir.invalid_u16) slot_tbl[lid] = @as(u32, o) * w;
                }
            }
        }
    }

    inline fn encode_dense_state(
        self: *const Checker,
        t_slots: []const packed_row.LeafId,
    ) ?u32 {
        assert(self.dense_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        assert(t_slots.len <= 64);
        if (self.dense_flat_table.len > 0) {
            var acc: u32 = 0;
            var err_bits: u32 = 0;
            for (t_slots, 0..) |lid, si| {
                if (lid >= 256) return null;
                const v = self.dense_flat_table[si * 256 + lid];
                err_bits |= v;
                acc +%= v;
            }
            if ((err_bits & 0x8000_0000) != 0) return null;
            return acc;
        }
        var idx: u64 = 0;
        for (t_slots, 0..) |lid, si| {
            const rad = self.dense_slot_radix[si];
            const rc = self.dense_slot_rc[si];
            const ord: u32 = if (rc == general_ir.invalid_u16) blk: {
                if (lid >= rad) return null;
                break :blk lid;
            } else blk: {
                const ord_row = self.dense_ord_rows[rc].items;
                if (lid >= ord_row.len) return null;
                const o = ord_row[lid];
                if (o == general_ir.invalid_u16) return null;
                break :blk o;
            };
            idx = idx * rad + ord;
        }
        return @intCast(idx);
    }

    fn init_dense_rc_elems(self: *Checker, rc: u16) BfsError!?u16 {
        assert(rc < self.env.compiled.range_sets.len);
        assert(rc < packed_row.max_range_caches);
        if (self.dense_rc_elems[rc].len > 0) return @intCast(self.dense_rc_elems[rc].len);
        const rset = self.env.compiled.range_sets[rc];
        const pool = &self.env.pool;
        if (!pool.is_set(rset)) return null;
        const saved_err = pool.err_msg.items.len;
        defer pool.restore_err_len(saved_err);
        const sz = pool.known_size(rset);
        if (sz == 0 or sz > 256) return null;
        if (sz < 0) {
            const en_chk = pool.elems(rset) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            if (pool.elem_count(en_chk) == 0 or pool.elem_count(en_chk) > 256) return null;
        }
        const en = pool.elems(rset) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const kids = pool.kids_slice(en);
        if (kids.len == 0 or kids.len > 256) return null;
        const copy = try self.gpa.alloc(ValueId, kids.len);
        errdefer self.gpa.free(copy);
        for (kids, 0..) |k, j| {
            copy[j] = pool.promote(k) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    self.gpa.free(copy);
                    return null;
                },
            };
        }
        self.dense_rc_elems[rc] = copy;
        return @intCast(copy.len);
    }

    fn clear_dense_plan(self: *Checker) void {
        assert(!self.dense_active);
        assert(self.dense_bits.len == 0);
        for (&self.dense_rc_elems) |*sl| {
            if (sl.len > 0) {
                self.gpa.free(sl.*);
                sl.* = &.{};
            }
        }
        for (&self.dense_ord_rows) |*r| r.clearRetainingCapacity();
    }

    fn try_init_dense_bitmap(self: *Checker, n_inits: u32) BfsError!void {
        assert(self.packed_active);
        assert(!self.dense_active);
        assert(self.env.frozen);
        if (self.opts.workers > 1 or self.record or self.packed_sym.active or
            self.env.view != null or self.fp_spill_limit > 0 or self.frontier == null or
            self.env.constraints.items.len > 0 or self.env.action_constraints.items.len > 0 or
            self.env.implied_actions.items.len > 0 or self.packed_schema.total_slots > 64)
        {
            return;
        }
        var total: u64 = 1;
        for (0..self.packed_schema.n_vars) |vi| {
            const st = self.packed_schema.var_slot_start[vi];
            const cnt = self.packed_schema.var_slot_count[vi];
            var rad: u16 = 0;
            var rc: u16 = general_ir.invalid_u16;
            if (self.packed_schema.bitset_univ_of_var(@intCast(vi))) |univ| {
                if (cnt != 1 or univ.elems.len > 15) {
                    self.clear_dense_plan();
                    return;
                }
                rad = @as(u16, 1) << @intCast(univ.elems.len);
            } else {
                const found_rc = self.find_var_dense_rc(vi) orelse {
                    self.clear_dense_plan();
                    return;
                };
                const r_opt = try self.init_dense_rc_elems(found_rc);
                rad = r_opt orelse {
                    self.clear_dense_plan();
                    return;
                };
                rc = found_rc;
            }
            for (st..st + cnt) |si| {
                self.dense_slot_radix[si] = rad;
                self.dense_slot_rc[si] = rc;
                const mul = @mulWithOverflow(total, @as(u64, rad));
                if (mul[1] != 0 or mul[0] > dense_max_states) {
                    self.clear_dense_plan();
                    return;
                }
                total = mul[0];
            }
        }
        if (total < dense_min_states) {
            self.clear_dense_plan();
            return;
        }
        try self.activate_dense_bitmap(total, n_inits);
    }

    fn activate_dense_bitmap(self: *Checker, total: u64, n_inits: u32) BfsError!void {
        assert(total >= dense_min_states);
        assert(total <= dense_max_states);
        assert(self.packed_active);
        assert(!self.dense_active);
        const n_words: usize = @intCast((total + 63) / 64);
        const bits = try self.gpa.alloc(u64, n_words);
        errdefer self.gpa.free(bits);
        @memset(bits, 0);
        const stride: usize = self.packed_schema.total_slots;
        var flat_ok = stride > 0 and stride <= 64;
        var w_acc: u32 = 1;
        var si_r: usize = stride;
        while (si_r > 0) {
            si_r -= 1;
            self.dense_slot_weight[si_r] = w_acc;
            const rad = self.dense_slot_radix[si_r];
            if (rad > 256) flat_ok = false;
            w_acc *%= @as(u32, rad);
        }
        if (flat_ok) {
            const tbl = try self.gpa.alloc(u32, stride * 256);
            @memset(tbl, 0x8000_0000);
            self.dense_flat_table = tbl;
        }
        self.dense_bits = bits;
        self.dense_active = true;
        try self.sync_dense_ords();
        const front = &self.frontier.?;
        for (0..n_inits) |i| {
            const init_row = front.curr_packed.items[i * stride ..][0..stride];
            const idx = self.encode_dense_state(init_row) orelse {
                self.dense_active = false;
                self.gpa.free(self.dense_bits);
                self.dense_bits = &.{};
                if (self.dense_flat_table.len > 0) {
                    self.gpa.free(self.dense_flat_table);
                    self.dense_flat_table = &.{};
                }
                self.clear_dense_plan();
                return;
            };
            self.dense_bits[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
        }
    }

    fn compute_pure_state_constraints_only(self: *const Checker) bool {
        assert(self.packed_active);
        assert(self.env.frozen);
        if (self.exact_keys_active()) return false;
        if (self.env.action_constraints.items.len > 0) return false;
        if (self.env.implied_actions.items.len > 0) return false;
        if (self.env.constraints.items.len == 0) return true;
        if (self.env.compiled.constraints.len < self.env.constraints.items.len) return false;
        for (self.env.constraints.items, 0..) |c, i| {
            const ci = self.env.compiled.constraints[i];
            if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return false;
        }
        return true;
    }

    fn init_packed_sym_plan(
        self: *Checker,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        out: *PackedSymPlan,
    ) BfsError!bool {
        assert(self.has_symmetry());
        assert(self.direct_sym.small_m >= 2);
        assert(!self.record);
        assert(self.frontier != null);
        defer self.env.reset_scratch();
        var plan = PackedSymPlan.init(
            self.gpa,
            schema,
            &self.direct_sym,
            &self.env.pool,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        errdefer plan.deinit(self.gpa);
        if (!plan.active) return false;
        const ok = plan.sync_global_leaves(
            self.gpa,
            leaves,
            &self.direct_sym,
            &self.env.pool,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!ok) {
            plan.deinit(self.gpa);
            return false;
        }
        out.* = plan;
        return true;
    }

    fn pack_init_rows(
        self: *Checker,
        schema: *const packed_row.PackedSchema,
        leaves: *packed_row.PackedLeafPool,
        dst_list: *std.ArrayList(packed_row.LeafId),
        n_inits: u32,
    ) BfsError!bool {
        assert(schema.active);
        assert(n_inits > 0);
        const stride: usize = schema.total_slots;
        assert(stride > 0);
        try dst_list.resize(self.gpa, n_inits * stride);
        var i: u32 = 0;
        while (i < n_inits) : (i += 1) {
            const dst = dst_list.items[i * stride ..][0..stride];
            const src = self.states.items[i * self.n ..][0..self.n];
            var vi: u16 = 0;
            while (vi < self.n) : (vi += 1) {
                const st = schema.var_slot_start[vi];
                const cnt = schema.var_slot_count[vi];
                packed_row.pack_node_master(
                    schema,
                    leaves,
                    self.gpa,
                    &self.env.pool,
                    schema.var_roots[vi],
                    src[vi],
                    dst[st..][0..cnt],
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => return false,
                };
                var s: usize = st;
                while (s < st + cnt) : (s += 1) {
                    if (!schema.slot_is_raw[s]) leaves.mark_var(dst[s], vi);
                }
            }
        }
        return true;
    }

    fn init_packed_tables(self: *Checker) BfsError!void {
        assert(self.packed_active);
        assert(self.packed_schema.active);
        try self.packed_dispatch.init_slots(
            self.gpa,
            &self.packed_schema,
            &self.env.pool,
            self.env.compiled.actions,
        );
        self.packed_code = try general_ir.PackedCode.build(
            self.gpa,
            &self.env.compiled,
            &self.packed_schema,
            &self.env.pool,
            &self.env.def_cache,
        );
        try self.leaf_pred_cache.init_clauses(
            self.gpa,
            &self.packed_schema,
            &self.env.pool,
            self.env.compiled.inv_clauses,
            &self.packed_code,
        );
        try self.build_fast_con_slots();
        const synced = try self.sync_leaf_range_cache();
        assert(synced);
    }

    fn build_fast_con_slots(self: *Checker) error{OutOfMemory}!void {
        assert(self.packed_active);
        assert(self.env.frozen);
        self.fast_constraints_only = false;
        self.fast_con_mask = packed_row.slot_mask_empty;
        if (self.fast_con_slots.len > 0) {
            self.gpa.free(self.fast_con_slots);
            self.fast_con_slots = &.{};
        }
        if (!self.pure_state_constraints_only or self.env.constraints.items.len == 0 or
            self.env.action_constraints.items.len > 0) return;
        var list: std.ArrayList(FastConSlot) = .empty;
        defer list.deinit(self.gpa);
        var mask = packed_row.slot_mask_empty;
        for (self.env.constraints.items, 0..) |c, i| {
            const ci = self.env.compiled.constraints[i];
            if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return;
            if (ci.all_covered) continue;
            if (ci.clause_len == 0) return;
            const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
            for (clauses, 0..) |_, off| {
                const cid = ci.clause_start + @as(u32, @intCast(off));
                if (cid >= self.leaf_pred_cache.clause_to_row.len) return;
                const row_idx = self.leaf_pred_cache.clause_to_row[cid];
                if (row_idx == general_ir.invalid_u16) return;
                const ent = self.leaf_pred_cache.entries[row_idx];
                if (ent.single_slot != general_ir.invalid_u16) {
                    try list.append(self.gpa, .{ .slot = ent.single_slot, .pred_row = row_idx });
                    packed_row.slot_mask_set(&mask, ent.single_slot);
                } else {
                    const st = self.packed_schema.var_slot_start[ent.var_idx];
                    const cnt = self.packed_schema.var_slot_count[ent.var_idx];
                    var k: u16 = 0;
                    while (k < cnt) : (k += 1) {
                        const s = st + k;
                        try list.append(self.gpa, .{ .slot = s, .pred_row = row_idx });
                        packed_row.slot_mask_set(&mask, s);
                    }
                }
            }
        }
        if (list.items.len == 0) return;
        self.fast_con_slots = try list.toOwnedSlice(self.gpa);
        self.fast_con_mask = mask;
        self.fast_constraints_only = true;
    }

    pub fn rehash_inits_packed(
        self: *Checker,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        sym_plan: *const PackedSymPlan,
        init_packed: []const packed_row.LeafId,
        n_inits: u32,
    ) BfsError!void {
        assert(schema.active);
        assert(n_inits > 0);
        const stride: usize = schema.total_slots;
        assert(init_packed.len == @as(usize, n_inits) * stride);
        const min_cap: u64 = @max(@as(u64, n_inits) * 2, 1024);
        const cap: u64 = std.math.ceilPowerOfTwo(u64, min_cap) catch return error.OutOfMemory;
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= min_cap);
        var fresh = try FpSet128.init_mode(self.gpa, cap, self.record);
        errdefer fresh.deinit(self.gpa);
        if (self.frontier == null) {
            assert(!sym_plan.active);
            try self.record_curr_accs.resize(self.gpa, n_inits);
            self.record_accs_first = 0;
        } else if (!sym_plan.active) {
            try self.state_accs.resize(self.gpa, n_inits);
        }
        var i: u32 = 0;
        while (i < n_inits) : (i += 1) {
            const prow = init_packed[i * stride ..][0..stride];
            if (sym_plan.active) {
                const fp = try self.direct_sym.packed_orbit_full_fp(
                    self.gpa,
                    schema,
                    sym_plan,
                    prow,
                );
                _ = try fresh.put(self.gpa, fp, i);
            } else {
                const acc = packed_row.slot_fp_full(schema, leaves, prow);
                const fp = mix128(acc);
                _ = try fresh.put(self.gpa, fp, i);
                if (self.frontier == null) {
                    self.record_curr_accs.items[i] = acc;
                } else {
                    self.state_accs.items[i] = acc;
                }
            }
        }
        if (self.frontier == null) self.state_accs.clearAndFree(self.gpa);
        self.fps.deinit(self.gpa);
        self.fps = fresh;
    }

    fn make_pred_pctx(
        self: *const Checker,
        cur_slots: []const packed_row.LeafId,
        nxt_slots: ?[]const packed_row.LeafId,
        wbuf: ?*const packed_row.WorkerLeafBuf,
        op_cache: ?*packed_row.WorkerOpCache,
    ) general_ir.PackedExecCtx {
        assert(self.packed_active);
        assert(cur_slots.len == self.packed_schema.total_slots);
        const has_pc = self.packed_code.code.len > 0;
        return .{
            .schema = &self.packed_schema,
            .leaves = &self.packed_leaves,
            .wbuf = wbuf,
            .op_cache = op_cache,
            .cur_slots = cur_slots,
            .nxt_slots = nxt_slots,
            .code = if (has_pc) self.packed_code.code else null,
            .spans = if (has_pc) self.packed_code.spans else null,
            .rec_entries = self.packed_code.rec_entries,
            .bitset_descs = self.packed_code.bitset_descs,
            .bitset_masks = self.packed_code.bitset_masks,
            .pcode = if (has_pc) &self.packed_code else null,
            .type_cache = if (self.packed_code.type_sets.len > 0) &self.packed_type_cache else null,
        };
    }

    fn sync_leaf_range_cache(self: *Checker) BfsError!bool {
        assert(self.packed_active);
        const cur = self.packed_leaves.count();
        assert(self.leaf_range_synced <= cur);
        if (cur == self.leaf_range_synced) return true;
        if (self.packed_sym.active) {
            const ok = self.packed_sym.sync_global_leaves(
                self.gpa,
                &self.packed_leaves,
                &self.direct_sym,
                &self.env.pool,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            if (!ok) return false;
        }
        if (self.env.compiled.range_sets.len > 0) {
            try self.leaf_range_cache.sync(
                self.gpa,
                &self.env.pool,
                &self.packed_leaves,
                self.env.compiled.range_sets,
                &self.env.compiled.range_var_masks,
            );
        }
        if (self.packed_code.type_sets.len > 0) {
            try self.packed_type_cache.sync(
                self.gpa,
                &self.env.pool,
                &self.packed_leaves,
                self.packed_code.type_sets,
                &self.packed_code.type_var_masks,
            );
        }
        try self.packed_dispatch.sync(
            self.gpa,
            &self.env.pool,
            &self.packed_schema,
            &self.packed_leaves,
            self.env.compiled.actions,
        );
        try self.leaf_pred_cache.sync(
            self.gpa,
            &self.vm,
            self.env,
            &self.packed_schema,
            &self.packed_leaves,
            &self.packed_code,
            &self.packed_type_cache,
        );
        if (self.dense_active) try self.sync_dense_ords();
        self.leaf_range_synced = cur;
        return true;
    }

    const PackedExpandResult = union(enum) {
        ok,
        failure: Failure,
        fallback_unpacked,
    };

    const MasterInternCtx = struct {
        ck: *Checker,
    };

    fn intern_leaf_master_cb(
        ctx_ptr: *anyopaque,
        pool: *value.ValuePool,
        vid: ValueId,
    ) packed_row.PackError!packed_row.LeafId {
        const ctx: *MasterInternCtx = @ptrCast(@alignCast(ctx_ptr));
        assert(vid != none);
        assert(ctx.ck.packed_active);
        return ctx.ck.packed_leaves.intern_master(ctx.ck.gpa, pool, vid);
    }

    inline fn maybe_reset_packed_scratch(self: *Checker) void {
        assert(self.packed_active);
        assert(self.env.frozen);
        maybe_reset_packed_scratch_env(self.env);
    }

    fn expand_packed(
        self: *Checker,
        sid: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!PackedExpandResult {
        assert(self.packed_active);
        assert(sid < self.total_distinct);
        self.maybe_reset_packed_scratch();
        const raw_cur = self.read_packed_row(sid, &self.packed_cur_buf);
        if (raw_cur.ptr != &self.packed_cur_buf) {
            @memcpy(self.packed_cur_buf[0..raw_cur.len], raw_cur);
        }
        const cur_slots = self.packed_cur_buf[0..raw_cur.len];
        value.truncate_list(&self.packed_rows, 0);
        value.truncate_list(&self.acts, 0);
        if (!try self.sync_leaf_range_cache()) {
            self.need_restart_unpacked = true;
            return .fallback_unpacked;
        }
        var mctx: MasterInternCtx = .{ .ck = self };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&mctx),
            .leaves = &self.packed_leaves,
            .intern_fn = intern_leaf_master_cb,
        };
        var stutter_count: u32 = 0;
        const exp_res = try self.expand_actions_packed_master(
            sid,
            cur_slots,
            interner,
            &stutter_count,
        );
        switch (exp_res) {
            .ok => {},
            .shape_mismatch => {
                self.env.reset_scratch();
                self.need_restart_unpacked = true;
                return .fallback_unpacked;
            },
            .eval_err => |f| {
                const res = self.finish_packed_eval_err(sid, lvl, cur_slots, f);
                self.env.reset_scratch();
                return res;
            },
        }
        if (self.acts.items.len + stutter_count == 0 and deadlock) {
            self.env.reset_scratch();
            return .{ .failure = .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = sid,
            } };
        }
        self.generated += stutter_count;
        const cres = try self.commit_serial_packed_succs(sid, lvl, cur_slots);
        if (cres != .ok) self.env.reset_scratch();
        return cres;
    }

    inline fn can_fast_stutter(self: *const Checker) bool {
        assert(self.packed_active);
        assert(self.n <= general_ir.max_mask_vars);
        return !self.record and self.trace_log == null and self.opts.capture_graph_max == 0 and
            (self.hooks == null or self.hooks.?.on_step_fn == null) and
            self.env.constraints.items.len == 0 and
            self.env.action_constraints.items.len == 0 and
            self.env.implied_actions.items.len == 0;
    }

    const MasterExpRes = union(enum) { ok, shape_mismatch, eval_err: Failure };

    fn finish_packed_eval_err(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        f: Failure,
    ) BfsError!PackedExpandResult {
        assert(self.packed_active);
        assert(sid < self.total_distinct);
        if (self.acts.items.len > 0 and !self.opts.continue_on_error) {
            const partial = try self.commit_serial_packed_succs(sid, lvl, cur_slots);
            switch (partial) {
                .ok => {},
                .failure => |vf| {
                    if (f.message) |m| self.gpa.free(m);
                    return .{ .failure = vf };
                },
                .fallback_unpacked => {
                    if (f.message) |m| self.gpa.free(m);
                    return .fallback_unpacked;
                },
            }
        }
        return .{ .failure = f };
    }

    fn expand_actions_packed_master(
        self: *Checker,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        stutter_out: *u32,
    ) BfsError!MasterExpRes {
        assert(self.packed_active);
        assert(cur_slots.len == self.packed_schema.total_slots);
        const env = self.env;
        const cm = &env.compiled;
        var pctx = self.init_batch_pctx(cur_slots, interner);
        const dense_ok = self.dense_active and self.dense_flat_table.len > 0 and
            self.can_fast_stutter();
        pctx.dense_bits_ptr = if (dense_ok) @intFromPtr(self.dense_bits.ptr) else 0;
        pctx.dense_table_ptr = if (dense_ok) @intFromPtr(self.dense_flat_table.ptr) else 0;
        return self.expand_actions_packed_master_dispatch(
            cm,
            sid,
            cur_slots,
            interner,
            &pctx,
            stutter_out,
        );
    }

    inline fn expand_actions_packed_master_dispatch(
        self: *Checker,
        cm: *const general_ir.CompiledModel,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        stutter_out: *u32,
    ) BfsError!MasterExpRes {
        return SharedEval.expand_actions_packed_core(self, .{
            .ck = self,
            .cm = cm,
            .sid = sid,
            .cur_slots = cur_slots,
            .interner = interner,
            .pctx = pctx,
            .stutter_out = stutter_out,
        });
    }

    noinline fn expand_action_packed_master_fb(
        self: *Checker,
        sid: u32,
        ai: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
    ) BfsError!MasterExpRes {
        assert(self.packed_active);
        assert(ai < self.env.actions.items.len);
        var cur_buf: [packed_row.max_vars]ValueId = undefined;
        const cur_row = materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            cur_slots,
            &cur_buf,
        ) catch return error.OutOfMemory;
        value.truncate_list(&self.rows, 0);
        const acts_before = self.acts.items.len;
        var deferred_err: ?Failure = null;
        errdefer if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
        self.eval_fallbacks += 1;
        self.env.eval_next_one(ai, cur_row, &self.rows, &self.acts) catch |err| {
            deferred_err = try self.spec_eval_failure(err, "", sid, null, -1);
        };
        const pack_res = try self.pack_fb_rows(sid, acts_before, interner);
        if (pack_res != .ok) {
            if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
            value.truncate_list(&self.acts, acts_before);
            value.truncate_list(
                &self.packed_rows,
                acts_before * @as(usize, self.packed_schema.total_slots),
            );
            return pack_res;
        }
        if (deferred_err) |df| return .{ .eval_err = df };
        return .ok;
    }

    inline fn pack_fb_rows(
        self: *Checker,
        sid: u32,
        acts_before: usize,
        interner: packed_row.LeafInterner,
    ) BfsError!MasterExpRes {
        return SharedEval.pack_fb_rows_core(self, self, sid, acts_before, interner);
    }

    fn ensure_recent_fps(self: *Checker) BfsError!void {
        assert(!self.record);
        assert(self.packed_active);
        if (self.recent_fps.len > 0 or self.total_distinct < recent_fp_min_states) return;
        const buf = try self.gpa.alloc(value.Fp128, recent_fp_len);
        @memset(buf, value.Fp128.zero);
        self.recent_fps = buf;
    }

    inline fn recent_fp_hit(self: *const Checker, fp: value.Fp128) bool {
        assert(self.recent_fps.len == 0 or self.recent_fps.len == recent_fp_len);
        assert(!self.record);
        if (self.recent_fps.len == 0 or fp.eql(.zero)) return false;
        const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & recent_fp_mask);
        return self.recent_fps[idx].eql(fp);
    }

    inline fn recent_fp_insert(self: *Checker, fp: value.Fp128) void {
        assert(self.recent_fps.len == 0 or self.recent_fps.len == recent_fp_len);
        assert(!self.record);
        if (self.recent_fps.len == 0 or fp.eql(.zero)) return;
        const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & recent_fp_mask);
        self.recent_fps[idx] = fp;
    }

    fn ensure_fast_fps(self: *Checker) BfsError!void {
        assert(self.packed_active and !self.record);
        assert(!self.dense_active);
        assert(self.n == self.env.var_count());
        if (self.fast_fps_active or self.total_distinct < fast_fp_min_states) return;
        if (self.worker_pool != null or self.fast_fps_blocked or self.fp_spill_limit > 0 or
            self.opts.force_zero_fp or self.exact_keys_active() or self.opts.checkpoint_mins > 0 or
            self.opts.checkpoint_levels > 0 or self.opts.store_dir != null) return;
        const cap: u64 = @max(@as(u64, self.fps.capacity()), 8192);
        var fset = try FastFpSet128.init(self.gpa, cap);
        errdefer fset.deinit(self.gpa);
        for (self.fps.groups) |*grp| {
            for (0..fpset_mod.group_width) |lane| {
                if (grp.ctrl[lane] >= 0x80) fset.place_empty(grp.fps[lane]);
            }
        }
        assert(fset.count() == self.fps.size);
        self.fps.deinit(self.gpa);
        self.fast_fps = fset;
        self.fast_fps_active = true;
    }

    pub fn migrate_fast_fps_to_fps(self: *Checker) BfsError!void {
        assert(self.fast_fps_active);
        assert(!self.record);
        assert(self.fps.groups.len == 0);
        const total: u64 = self.fast_fps.count();
        var cap: u64 = @max(@as(u64, self.fast_fps.buckets.len) * 4, 8192);
        while ((cap / 4) * 3 <= total) {
            if (cap > std.math.maxInt(u64) / 2) return error.OutOfMemory;
            cap *= 2;
        }
        var next = try FpSet128.init_mode(self.gpa, cap, false);
        errdefer next.deinit(self.gpa);
        if (self.fast_fps.has_zero) next.place_empty(.zero, 0);
        for (self.fast_fps.buckets) |*bkt| {
            for (bkt.fps) |fp| {
                if (fp.lo != 0 or fp.hi != 0) next.place_empty(fp, 0);
            }
        }
        assert(next.size == total);
        next.table_grows = self.fps.table_grows + self.fast_fps.table_grows;
        self.fast_fps.deinit(self.gpa);
        self.fps = next;
        self.fast_fps_active = false;
        self.fast_fps_blocked = true;
    }

    fn sync_packed_batch_leaves(self: *Checker, n_succ: usize) BfsError!bool {
        assert(self.packed_active);
        assert(self.packed_rows.items.len >= n_succ * self.packed_schema.total_slots);
        if (self.leaf_range_synced >= self.packed_leaves.val_ids.items.len) return true;
        const stride: usize = self.packed_schema.total_slots;
        const raw = &self.packed_schema.slot_is_raw;
        const vidx = &self.packed_schema.slot_var_idx;
        for (0..n_succ) |k| {
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            for (t_slots, 0..) |lid, si| {
                if (!raw[si] and lid >= self.leaf_range_synced) {
                    self.packed_leaves.mark_var(lid, vidx[si]);
                }
            }
        }
        return self.sync_leaf_range_cache();
    }

    fn collect_fast_packed_cands(
        self: *Checker,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        base: usize,
        end: usize,
    ) BfsError!usize {
        assert(self.packed_active);
        assert(!self.record);
        assert(base <= end);
        assert(end - base <= self.fast_cands.len);
        const stride: usize = self.packed_schema.total_slots;
        var n_cands: usize = 0;
        for (base..end) |k| {
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            var changed_mask: u64 = 0;
            const key = try self.serial_packed_fp(sid, cur_slots, t_slots, cur_acc, &changed_mask);
            if (self.recent_fp_hit(key.fp)) continue;
            self.prefetch_fp_table(key.fp);
            self.fast_cands[n_cands] = .{
                .k = k,
                .fp = key.fp,
                .acc = key.acc,
                .changed_mask = changed_mask,
            };
            n_cands += 1;
        }
        return n_cands;
    }

    inline fn prefetch_fp_table(self: *const Checker, fp: value.Fp128) void {
        if (self.fast_fps_active) {
            self.fast_fps.prefetch(fp);
        } else {
            const g: usize = @intCast(fp.lo & self.fps.group_mask);
            @prefetch(&self.fps.groups[g], .{ .rw = .read, .locality = 0 });
        }
    }

    inline fn put_fast_or_fps(self: *Checker, fp: value.Fp128) BfsError!bool {
        const hit = if (self.fast_fps_active)
            try self.fast_fps.put(self.gpa, fp)
        else
            (try self.fps.put(self.gpa, fp, self.total_distinct)) != null;
        self.recent_fp_insert(fp);
        return hit;
    }

    fn prefetch_fp_lanes(self: *const Checker, n_cands: usize) void {
        assert(n_cands <= self.fast_cands.len);
        assert(!self.fast_fps_active);
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        for (self.fast_cands[0..n_cands]) |c| {
            const g: usize = @intCast(c.fp.lo & self.fps.group_mask);
            const grp = &self.fps.groups[g];
            const hits = match_byte(&grp.ctrl, tag_byte(c.fp));
            if (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                @prefetch(&grp.fps[lane], .{ .rw = .read, .locality = 1 });
            }
        }
    }

    fn commit_serial_packed_fast(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(self.packed_active and !self.record);
        assert(!self.dense_active);
        assert(self.env.implied_actions.items.len == 0);
        const n_succ = self.acts.items.len;
        if (!try self.sync_packed_batch_leaves(n_succ)) {
            self.need_restart_unpacked = true;
            return null;
        }
        try self.ensure_recent_fps();
        try self.ensure_fast_fps();
        const stride: usize = self.packed_schema.total_slots;
        const inv_mask = self.packed_inv_read_mask;
        var base: usize = 0;
        while (base < n_succ) {
            const end = @min(n_succ, base + self.fast_cands.len);
            const n_cands = try self.collect_fast_packed_cands(sid, cur_slots, cur_acc, base, end);
            if (!self.fast_fps_active and n_cands >= 2) self.prefetch_fp_lanes(n_cands);
            for (self.fast_cands[0..n_cands]) |c| {
                if (try self.put_fast_or_fps(c.fp)) continue;
                fresh.* += 1;
                const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
                const ai: i32 = @intCast(self.acts.items[c.k]);
                _ = try self.store_serial_packed_state(
                    sid,
                    lvl,
                    t_slots,
                    c.acc,
                    ai,
                    @intCast(c.k),
                );
                if ((c.changed_mask & inv_mask) != 0) {
                    if (try self.check_serial_packed_preds(
                        sid,
                        lvl,
                        cur_slots,
                        t_slots,
                        c.changed_mask,
                        ai,
                        true,
                        true,
                    )) |f| {
                        self.generated += c.k + 1;
                        return f;
                    }
                }
            }
            base = end;
        }
        self.generated += n_succ;
        return null;
    }

    inline fn can_fast_serial_batch(self: *const Checker, level_end: u32) bool {
        assert(self.head <= level_end);
        assert(self.metadata_valid());
        return self.packed_active and !self.dense_active and !self.record and
            self.frontier != null and self.trace_log == null and
            self.opts.capture_graph_max == 0 and self.hooks == null and
            self.max_distinct_cap == 0 and self.opts.cancel_flag == null and
            self.env.constraints.items.len == 0 and self.env.action_constraints.items.len == 0 and
            self.env.implied_actions.items.len == 0 and level_end - self.head >= 2;
    }

    fn collect_batch_packed_cands(
        self: *Checker,
        front_first: u32,
        n_states: usize,
        p_cur: *usize,
        base: usize,
        end: usize,
    ) BfsError!usize {
        assert(self.packed_active);
        assert(self.frontier != null);
        assert(base <= end);
        assert(end - base <= self.fast_cands.len);
        const stride: usize = self.packed_schema.total_slots;
        const curr_packed = self.frontier.?.curr_packed.items;
        var n_cands: usize = 0;
        var p = p_cur.*;
        for (base..end) |k| {
            while (p + 1 < n_states and k >= self.batch_succ_end[p]) : (p += 1) {}
            const psid = self.batch_sids[p];
            const cur_slots = curr_packed[(psid - front_first) * stride ..][0..stride];
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            var changed_mask: u64 = 0;
            const key = try self.serial_packed_fp(
                psid,
                cur_slots,
                t_slots,
                self.batch_accs[p],
                &changed_mask,
            );
            if (self.recent_fp_hit(key.fp)) continue;
            self.prefetch_fp_table(key.fp);
            self.fast_cands[n_cands] = .{
                .k = k,
                .fp = key.fp,
                .acc = key.acc,
                .changed_mask = changed_mask,
                .parent_idx = @intCast(p),
            };
            n_cands += 1;
        }
        p_cur.* = p;
        return n_cands;
    }

    fn check_batch_cand_preds(
        self: *Checker,
        front_first: u32,
        lvl: u32,
        stride: usize,
        psid: u32,
        t_slots: []const packed_row.LeafId,
        c: FastPackedCand,
        ai: i32,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(self.frontier != null);
        assert(t_slots.len == stride);
        const c_off = (psid - front_first) * stride;
        const cur_slots = self.frontier.?.curr_packed.items[c_off..][0..stride];
        const f = (try self.check_serial_packed_preds(
            psid,
            lvl,
            cur_slots,
            t_slots,
            c.changed_mask,
            ai,
            true,
            true,
        )) orelse return null;
        const pi: usize = c.parent_idx;
        self.head += @intCast(pi + 1);
        for (0..pi + 1) |j| self.generated += self.batch_stutters[j];
        self.generated += c.k + 1;
        return f;
    }

    fn commit_batch_packed(
        self: *Checker,
        lvl: u32,
        front_first: u32,
        n_states: usize,
    ) BfsError!?Failure {
        assert(self.packed_active and self.frontier != null and n_states > 0);
        assert(n_states <= 16);
        const n_succ = self.acts.items.len;
        if (!try self.sync_packed_batch_leaves(n_succ)) {
            self.need_restart_unpacked = true;
            return null;
        }
        try self.ensure_recent_fps();
        try self.ensure_fast_fps();
        const stride: usize = self.packed_schema.total_slots;
        const inv_mask = self.packed_inv_read_mask;
        var p_cur: usize = 0;
        var base: usize = 0;
        while (base < n_succ) {
            const end = @min(n_succ, base + self.fast_cands.len);
            const n_cands = try self.collect_batch_packed_cands(
                front_first,
                n_states,
                &p_cur,
                base,
                end,
            );
            if (!self.fast_fps_active and n_cands >= 2) self.prefetch_fp_lanes(n_cands);
            for (self.fast_cands[0..n_cands]) |c| {
                if (try self.put_fast_or_fps(c.fp)) continue;
                self.batch_fresh[c.parent_idx] += 1;
                const psid = self.batch_sids[c.parent_idx];
                const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
                const ai: i32 = @intCast(self.acts.items[c.k]);
                const ord: u32 = @intCast(c.k - self.batch_succ_start[c.parent_idx]);
                _ = try self.store_serial_packed_state(psid, lvl, t_slots, c.acc, ai, ord);
                if ((c.changed_mask & inv_mask) != 0) {
                    const f_opt = try self.check_batch_cand_preds(
                        front_first,
                        lvl,
                        stride,
                        psid,
                        t_slots,
                        c,
                        ai,
                    );
                    if (f_opt) |f| return f;
                }
            }
            base = end;
        }
        self.head += @intCast(n_states);
        for (0..n_states) |p| self.generated += self.batch_stutters[p];
        self.generated += n_succ;
        for (0..n_states) |p| try self.record_outdegree(self.batch_fresh[p]);
        return null;
    }

    fn init_batch_pctx(
        self: *Checker,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
    ) general_ir.PackedExecCtx {
        assert(self.packed_active);
        assert(cur_slots.len == self.packed_schema.total_slots);
        var pctx = self.make_pred_pctx(cur_slots, null, null, &self.packed_op_cache);
        pctx.interner = interner;
        pctx.out_packed_rows = &self.packed_rows;
        pctx.out_packed_gpa = self.gpa;
        return pctx;
    }

    inline fn expand_one_in_batch(
        self: *Checker,
        cm: *const general_ir.CompiledModel,
        n_acts: usize,
        p_entries: []const u32,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        bp_opt: ?*general_ir.VmExec.PackedActionBatch,
        stutters: *u32,
    ) BfsError!MasterExpRes {
        assert(self.packed_active);
        assert(cur_slots.len == self.packed_schema.total_slots);
        const bp = bp_opt orelse {
            return self.expand_actions_packed_master(sid, cur_slots, interner, stutters);
        };
        pctx.cur_slots = cur_slots;
        bp.orig_cur_slots = cur_slots;
        bp.vm.jit_ctx.cur_ptr = @intFromPtr(cur_slots.ptr);
        var active = self.packed_dispatch.compute_active_mask(cur_slots, n_acts);
        const ex: SharedEval.PackedExpCtx = .{
            .ck = self,
            .cm = cm,
            .sid = sid,
            .cur_slots = cur_slots,
            .interner = interner,
            .pctx = pctx,
            .stutter_out = stutters,
        };
        return SharedEval.run_native_action_batch_core(self, ex, p_entries, bp, &active);
    }

    inline fn record_batch_slot(
        self: *Checker,
        idx: usize,
        sid: u32,
        s_start: u32,
        s_end: u32,
        stutters: u32,
    ) void {
        assert(idx < 16);
        assert(s_start <= s_end);
        assert(sid < self.total_distinct);
        self.batch_sids[idx] = sid;
        self.batch_accs[idx] = if (self.packed_sym.active) .zero else self.state_acc(sid);
        self.batch_succ_start[idx] = s_start;
        self.batch_succ_end[idx] = s_end;
        self.batch_fresh[idx] = 0;
        self.batch_stutters[idx] = stutters;
    }

    fn expand_batch_packed_loop(
        self: *Checker,
        front_first: u32,
        level_end: u32,
        deadlock: bool,
        interner: packed_row.LeafInterner,
        deferred_fail: *?Failure,
    ) BfsError!usize {
        assert(self.packed_active and self.frontier != null);
        assert(self.head < level_end);
        const stride: usize = self.packed_schema.total_slots;
        const cm = &self.env.compiled;
        const n_acts = self.env.actions.items.len;
        const p_entries = self.packed_code.action_entries;
        const first_off = (self.head - front_first) * stride;
        var pctx = self.init_batch_pctx(
            self.frontier.?.curr_packed.items[first_off..][0..stride],
            interner,
        );
        const ok = self.can_fast_stutter();
        var batch_opt = self.vm.prepare_action_batch(cm, self.env, &pctx, self.n, &self.acts, ok);
        const fast_native = n_acts <= 64 and p_entries.len > 0 and batch_opt != null and
            general_ir.VmExec.batch_has_native_loop(&batch_opt.?);
        var n_states: usize = 0;
        var cur_sid = self.head;
        while (n_states < 16 and cur_sid < level_end and self.acts.items.len < 64) {
            const sid = cur_sid;
            const c_off = (sid - front_first) * stride;
            const cur_slots = self.frontier.?.curr_packed.items[c_off..][0..stride];
            const s_start: u32 = @intCast(self.acts.items.len);
            var stutters: u32 = 0;
            self.env.cdot_extra_generated = 0;
            const bp_opt = if (fast_native) &batch_opt.? else null;
            const exp_res = try self.expand_one_in_batch(
                cm,
                n_acts,
                p_entries,
                sid,
                cur_slots,
                interner,
                &pctx,
                bp_opt,
                &stutters,
            );
            const extra_gen: u32 = @intCast(self.env.cdot_extra_generated);
            self.env.cdot_extra_generated = 0;
            self.env.reset_scratch();
            const step = try self.handle_batch_step_res(
                exp_res,
                n_states,
                sid,
                s_start,
                stride,
                stutters,
                extra_gen,
                deadlock,
                deferred_fail,
            );
            if (!step.keep_going) return step.n_states;
            cur_sid += 1;
            n_states = step.n_states;
        }
        return n_states;
    }

    const BatchStepOut = struct { n_states: usize, keep_going: bool };

    fn handle_batch_step_res(
        self: *Checker,
        exp_res: MasterExpRes,
        n_states: usize,
        sid: u32,
        s_start: u32,
        stride: usize,
        stutters: u32,
        extra_gen: u32,
        deadlock: bool,
        deferred_fail: *?Failure,
    ) BfsError!BatchStepOut {
        assert(self.packed_active);
        assert(stride > 0);
        if (exp_res == .shape_mismatch) {
            value.truncate_list(&self.acts, s_start);
            value.truncate_list(&self.packed_rows, @as(usize, s_start) * stride);
            self.need_restart_unpacked = true;
            return .{ .n_states = n_states, .keep_going = false };
        }
        const s_end: u32 = @intCast(self.acts.items.len);
        if (exp_res == .eval_err) {
            deferred_fail.* = exp_res.eval_err;
            if (s_end > s_start and !self.opts.continue_on_error) {
                self.record_batch_slot(n_states, sid, s_start, s_end, stutters + extra_gen);
                return .{ .n_states = n_states + 1, .keep_going = false };
            }
            value.truncate_list(&self.acts, s_start);
            value.truncate_list(&self.packed_rows, @as(usize, s_start) * stride);
            return .{ .n_states = n_states, .keep_going = false };
        }
        if ((s_end - s_start) + stutters == 0 and deadlock) {
            deferred_fail.* = .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = sid,
            };
            return .{ .n_states = n_states, .keep_going = false };
        }
        self.record_batch_slot(n_states, sid, s_start, s_end, stutters + extra_gen);
        return .{ .n_states = n_states + 1, .keep_going = true };
    }

    fn step_serial_packed_batch(
        self: *Checker,
        lvl: u32,
        level_end: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active and self.frontier != null);
        assert(self.head < level_end);
        const front_first = self.frontier.?.first;
        value.truncate_list(&self.packed_rows, 0);
        value.truncate_list(&self.acts, 0);
        if (!try self.sync_leaf_range_cache()) {
            self.need_restart_unpacked = true;
            return null;
        }
        var mctx: MasterInternCtx = .{ .ck = self };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&mctx),
            .leaves = &self.packed_leaves,
            .intern_fn = intern_leaf_master_cb,
        };
        var deferred_fail: ?Failure = null;
        const n_states = try self.expand_batch_packed_loop(
            front_first,
            level_end,
            deadlock,
            interner,
            &deferred_fail,
        );
        errdefer if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
        if (self.need_restart_unpacked) {
            if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
            return null;
        }
        if (n_states > 0) {
            if (try self.commit_batch_packed(lvl, front_first, n_states)) |f| {
                if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
                return f;
            }
            if (self.need_restart_unpacked) {
                if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
                return null;
            }
        }
        if (deferred_fail) |f| return f;
        if (self.head == level_end) {
            self.env.reset_scratch();
            self.frontier.?.advance_packed(self.gpa, self.count());
            self.direct_sym.begin_level();
        }
        self.sync_stats(lvl);
        return self.maybe_periodic_live();
    }

    inline fn changed_var_mask_fast(
        self: *const Checker,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
    ) u64 {
        assert(s_slots.len == t_slots.len);
        assert(s_slots.len == self.packed_schema.total_slots);
        assert(self.packed_active);
        const sv = &self.packed_schema.slot_var_idx;
        var m: u64 = 0;
        for (s_slots, t_slots, 0..) |a, b, si| {
            if (a != b) m |= @as(u64, 1) << @intCast(sv[si]);
        }
        return m;
    }

    fn collect_dense_cands(self: *Checker, base: usize, end: usize) usize {
        assert(self.packed_active);
        assert(self.dense_active);
        assert(base <= end);
        assert(end - base <= self.dense_cands.len);
        const stride: usize = self.packed_schema.total_slots;
        var n_cands: usize = 0;
        for (base..end) |k| {
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            const idx = self.encode_dense_state(t_slots) orelse std.math.maxInt(u32);
            if (idx != std.math.maxInt(u32)) {
                @prefetch(&self.dense_bits[idx >> 6], .{ .rw = .write, .locality = 1 });
            }
            self.dense_cands[n_cands] = .{ .k = k, .idx = idx };
            n_cands += 1;
        }
        return n_cands;
    }

    fn check_dense_cand_preds(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        k: usize,
        force: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(self.dense_active);
        assert(cur_slots.len == t_slots.len);
        const cm = self.changed_var_mask_fast(cur_slots, t_slots);
        if (!force and (cm & self.packed_inv_read_mask) == 0) return null;
        const res = try self.check_serial_packed_preds(
            sid,
            lvl,
            cur_slots,
            t_slots,
            cm,
            ai,
            true,
            true,
        );
        if (res) |f| {
            self.generated += k + 1;
            return f;
        }
        return null;
    }

    fn commit_serial_packed_dense(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(self.dense_active);
        assert(self.env.implied_actions.items.len == 0);
        const n_succ = self.acts.items.len;
        if (!try self.sync_packed_batch_leaves(n_succ)) {
            self.need_restart_unpacked = true;
            return null;
        }
        const stride: usize = self.packed_schema.total_slots;
        var base: usize = 0;
        while (base < n_succ) {
            const end = @min(n_succ, base + self.dense_cands.len);
            const n_cands = self.collect_dense_cands(base, end);
            for (self.dense_cands[0..n_cands]) |c| {
                const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
                const ai: i32 = @intCast(self.acts.items[c.k]);
                if (c.idx == std.math.maxInt(u32)) {
                    if (try self.check_dense_cand_preds(
                        sid,
                        lvl,
                        cur_slots,
                        t_slots,
                        ai,
                        c.k,
                        true,
                    )) |f| return f;
                    self.need_restart_unpacked = true;
                    return null;
                }
                const w = &self.dense_bits[c.idx >> 6];
                const bit = @as(u64, 1) << @intCast(c.idx & 63);
                if ((w.* & bit) != 0) continue;
                w.* |= bit;
                fresh.* += 1;
                _ = try self.store_serial_packed_state(sid, lvl, t_slots, .zero, ai, @intCast(c.k));
                if (try self.check_dense_cand_preds(
                    sid,
                    lvl,
                    cur_slots,
                    t_slots,
                    ai,
                    c.k,
                    false,
                )) |f| return f;
            }
            base = end;
        }
        self.generated += n_succ;
        return null;
    }

    fn commit_serial_packed_succs(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
    ) BfsError!PackedExpandResult {
        assert(self.packed_active);
        assert(sid < self.total_distinct);
        const stride: usize = self.packed_schema.total_slots;
        const cur_acc: value.Fp128 = if (self.packed_sym.active or self.dense_active)
            .zero
        else
            self.state_acc(sid);
        self.generated += self.env.cdot_extra_generated;
        var fresh: u32 = 0;
        const env = self.env;
        if (self.dense_active) {
            if (try self.commit_serial_packed_dense(sid, lvl, cur_slots, &fresh)) |f| {
                return .{ .failure = f };
            }
            if (self.need_restart_unpacked) return .fallback_unpacked;
            try self.record_outdegree(fresh);
            return .ok;
        }
        if (!self.record and
            env.constraints.items.len == 0 and env.action_constraints.items.len == 0 and
            env.implied_actions.items.len == 0)
        {
            if (try self.commit_serial_packed_fast(sid, lvl, cur_slots, cur_acc, &fresh)) |f| {
                return .{ .failure = f };
            }
            if (self.need_restart_unpacked) return .fallback_unpacked;
            try self.record_outdegree(fresh);
            return .ok;
        }
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            self.generated += 1;
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            const ai: i32 = @intCast(self.acts.items[k]);
            if (try self.process_serial_packed_one(
                sid,
                lvl,
                cur_slots,
                t_slots,
                cur_acc,
                ai,
                @intCast(k),
                &fresh,
            )) |f| return .{ .failure = f };
            if (self.need_restart_unpacked) return .fallback_unpacked;
        }
        try self.record_outdegree(fresh);
        return .ok;
    }

    fn check_serial_packed_constraints(
        self: *Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        ai: i32,
        in_model: *bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        const env = self.env;
        if (env.constraints.items.len > 0) {
            var cctx = self.make_pred_pctx(t_slots, null, null, &self.packed_op_cache);
            in_model.* = self.all_hold_packed_master(
                env.constraints.items,
                env.compiled.constraints,
                self.packed_code.con_entries,
                &cctx,
                s_slots,
                changed_mask,
            ) catch |err| return try self.packed_eval_err(
                err,
                "Evaluating state constraint failed.\n",
                sid,
                t_slots,
                ai,
            );
        }
        if (in_model.* and env.action_constraints.items.len > 0) {
            var actx = self.make_pred_pctx(s_slots, t_slots, null, &self.packed_op_cache);
            in_model.* = self.all_hold_packed_master(
                env.action_constraints.items,
                env.compiled.action_constraints,
                self.packed_code.acon_entries,
                &actx,
                null,
                std.math.maxInt(u64),
            ) catch |err| return try self.packed_eval_err(
                err,
                "Evaluating action constraint failed.\n",
                sid,
                t_slots,
                ai,
            );
        }
        return null;
    }

    fn store_serial_packed_state(
        self: *Checker,
        sid: u32,
        lvl: u32,
        t_slots: []const packed_row.LeafId,
        acc: value.Fp128,
        ai: i32,
        ordinal: u32,
    ) BfsError!u32 {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        const id = self.total_distinct;
        if (self.frontier) |*front| {
            const need_acc = !self.packed_sym.active and !self.dense_active;
            try front.next_packed.ensureUnusedCapacity(self.gpa, t_slots.len);
            if (need_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.parent.ensureUnusedCapacity(self.gpa, 1);
            try self.step.ensureUnusedCapacity(self.gpa, 1);
            front.next_packed.appendSliceAssumeCapacity(t_slots);
            if (need_acc) front.next_accs.appendAssumeCapacity(acc);
            self.parent.appendAssumeCapacity(sid);
            self.step.appendAssumeCapacity(ordinal);
        } else {
            try self.record_next_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.parent.ensureUnusedCapacity(self.gpa, 1);
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            try self.packed_all.append_row(self.gpa, t_slots);
            self.record_next_accs.appendAssumeCapacity(acc);
            self.parent.appendAssumeCapacity(sid);
            self.level.appendAssumeCapacity(lvl + 1);
            self.act.appendAssumeCapacity(ai);
        }
        self.total_distinct += 1;
        self.depth = @max(self.depth, lvl + 1);
        return id;
    }

    fn serial_packed_fp(
        self: *Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        changed_mask: *u64,
    ) BfsError!PackedFpKey {
        assert(self.packed_active);
        const r = try SharedEval.compute_packed_delta_key(
            self,
            &self.packed_schema,
            &self.packed_leaves,
            &self.packed_sym,
            null,
            null,
            sid,
            s_slots,
            t_slots,
            cur_acc,
        );
        changed_mask.* = r.cm;
        return r.key;
    }

    fn sync_packed_one_leaves(self: *Checker, t_slots: []const packed_row.LeafId) BfsError!bool {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        if (self.leaf_range_synced >= self.packed_leaves.val_ids.items.len) return true;
        for (t_slots, 0..) |lid, si| {
            if (!self.packed_schema.slot_is_raw[si] and lid >= self.leaf_range_synced) {
                self.packed_leaves.mark_var(lid, self.packed_schema.slot_var_idx[si]);
            }
        }
        return self.sync_leaf_range_cache();
    }

    fn process_serial_packed_one(
        self: *Checker,
        sid: u32,
        lvl: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        ai: i32,
        ordinal: u32,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        if (!try self.sync_packed_one_leaves(t_slots)) {
            self.need_restart_unpacked = true;
            return null;
        }
        var changed_mask: u64 = 0;
        const key = try self.serial_packed_fp(sid, s_slots, t_slots, cur_acc, &changed_mask);
        var in_model = true;
        if (try self.check_serial_packed_constraints(
            sid,
            s_slots,
            t_slots,
            changed_mask,
            ai,
            &in_model,
        )) |f| {
            return f;
        }
        var unseen = true;
        if (in_model) {
            if (!self.record) try self.ensure_recent_fps();
            if (!self.record and self.recent_fp_hit(key.fp)) {
                unseen = false;
            } else {
                const hit_id: ?u32 = if (self.fast_fps_active)
                    (if (try self.fast_fps.put(self.gpa, key.fp)) 0 else null)
                else
                    try self.fps.put(self.gpa, key.fp, self.total_distinct);
                if (!self.record) self.recent_fp_insert(key.fp);
                unseen = hit_id == null;
                const dst_id = if (unseen) blk: {
                    fresh.* += 1;
                    break :blk try self.store_serial_packed_state(
                        sid,
                        lvl,
                        t_slots,
                        key.acc,
                        ai,
                        ordinal,
                    );
                } else hit_id.?;
                if (self.record) _ = try self.append_edge_meta(sid, dst_id, ai);
            }
        }
        return self.check_serial_packed_preds(
            sid,
            lvl,
            s_slots,
            t_slots,
            changed_mask,
            ai,
            unseen,
            in_model,
        );
    }

    fn check_serial_packed_implied(
        self: *Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        unseen: bool,
        in_model: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(self.env.implied_actions.items.len > 0);
        var actx = self.make_pred_pctx(s_slots, t_slots, null, &self.packed_op_cache);
        var which: usize = 0;
        const bad = self.first_false_packed_master(
            self.env.implied_actions.items,
            self.env.compiled.implied_actions,
            self.packed_code.imp_entries,
            &actx,
            null,
            std.math.maxInt(u64),
            &which,
        ) catch |err| return try self.packed_eval_err(
            err,
            "Evaluating action property failed.\n",
            sid,
            t_slots,
            ai,
        );
        if (bad) |p| {
            return try self.packed_violation(
                .action_property,
                p,
                sid,
                t_slots,
                ai,
                unseen,
                in_model,
            );
        }
        return null;
    }

    fn check_serial_packed_preds(
        self: *Checker,
        sid: u32,
        lvl: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        ai: i32,
        unseen: bool,
        in_model: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        const env = self.env;
        if (unseen and env.invariants.items.len > 0) {
            self.sync_stats(lvl + 1);
            var ictx = self.make_pred_pctx(t_slots, null, null, &self.packed_op_cache);
            var which: usize = 0;
            const bad = self.first_false_packed_master(
                env.invariants.items,
                env.compiled.invariants,
                self.packed_code.inv_entries,
                &ictx,
                s_slots,
                changed_mask,
                &which,
            ) catch |err| return try self.packed_inv_err(
                err,
                sid,
                lvl,
                s_slots,
                t_slots,
                ai,
                in_model,
            );
            if (bad) |p| {
                var f = try self.packed_violation(
                    .invariant,
                    p,
                    sid,
                    t_slots,
                    ai,
                    unseen,
                    in_model,
                );
                f.violated_inv_idx = @intCast(which);
                return f;
            }
        }
        if (env.implied_actions.items.len == 0) return null;
        self.sync_stats(lvl);
        return self.check_serial_packed_implied(sid, s_slots, t_slots, ai, unseen, in_model);
    }

    fn eval_pred_packed_master(
        self: *Checker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
    ) value.Error!bool {
        var cur_buf: [packed_row.max_vars]ValueId = undefined;
        var nxt_buf: [packed_row.max_vars]ValueId = undefined;
        return SharedEval.eval_pred_packed_with(
            self,
            p,
            cp,
            packed_entry,
            pctx,
            &cur_buf,
            &nxt_buf,
        );
    }

    fn all_hold_packed_master(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        packed_entries: []const u32,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        changed_mask: u64,
    ) value.Error!bool {
        return (try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            &.{},
            pctx,
            s_slots,
            &self.leaf_range_cache,
            &self.leaf_pred_cache,
            changed_mask,
            packed_row.slot_mask_all,
        )) == null;
    }

    fn first_false_packed_master(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        packed_entries: []const u32,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        changed_mask: u64,
        which: *usize,
    ) value.Error!?Pred {
        const k = (try SharedEval.first_false_packed_idx(
            self,
            preds,
            compiled,
            packed_entries,
            &.{},
            pctx,
            s_slots,
            &self.leaf_range_cache,
            &self.leaf_pred_cache,
            changed_mask,
            packed_row.slot_mask_all,
        )) orelse return null;
        which.* = k;
        return preds[k];
    }

    noinline fn materialize_extra_row(
        self: *Checker,
        t_slots: []const packed_row.LeafId,
    ) BfsError![]const ValueId {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        try self.expand_row.resize(self.gpa, self.n);
        var tmp: [packed_row.max_vars]ValueId = undefined;
        const raw = materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            t_slots,
            &tmp,
        ) catch return error.OutOfMemory;
        for (raw, 0..) |v, i| {
            self.expand_row.items[i] = self.env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
        }
        return self.expand_row.items;
    }

    noinline fn packed_eval_err(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        sid: u32,
        t_slots: []const packed_row.LeafId,
        ai: i32,
    ) BfsError!Failure {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        const t_row = try self.materialize_extra_row(t_slots);
        return self.spec_eval_failure(err, prefix, sid, t_row, ai);
    }

    noinline fn packed_inv_err(
        self: *Checker,
        err: value.Error,
        sid: u32,
        lvl: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        in_model: bool,
    ) BfsError!Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        var s_buf: [packed_row.max_vars]ValueId = undefined;
        const s_row = materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            s_slots,
            &s_buf,
        ) catch return error.OutOfMemory;
        const t_row = try self.materialize_extra_row(t_slots);
        var failing = self.env.invariants.items[0];
        for (self.env.invariants.items) |p| {
            _ = self.env.eval_pred(p, t_row, null) catch {
                failing = p;
                break;
            };
        }
        return self.invariant_failure(
            err,
            failing,
            .{ .sid = sid, .lvl = lvl, .s = s_row, .t = t_row, .ai = ai },
            in_model,
        );
    }

    noinline fn packed_violation(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        sid: u32,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        unseen: bool,
        in_model: bool,
    ) BfsError!Failure {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        const t_row = try self.materialize_extra_row(t_slots);
        const new_id: u32 = if (in_model and unseen) self.count() - 1 else no_parent;
        return self.violation_at(status, p, sid, new_id, t_row, ai, in_model and unseen);
    }

    inline fn can_use_atomic_record(self: *const Checker) bool {
        assert(self.packed_active);
        assert(self.metadata_valid());
        return self.record and !self.packed_sym.active and
            !self.has_symmetry() and !self.opts.wants_exact_graph() and
            self.opts.capture_graph_max == 0 and self.trace_log == null and
            (self.hooks == null or self.hooks.?.on_step_fn == null);
    }

    fn setup_pool_batch(
        self: *Checker,
        pool: *GeneralWorkerPool,
        wcount: u32,
        batch_len: u32,
        batch_end: u32,
        level_end: u32,
        deadlock: bool,
        min_chunk: u32,
        max_chunk: u32,
        packed_mode: bool,
    ) BfsError!void {
        const target_chunks = wcount * 8;
        const per_chunk = (batch_len + target_chunks - 1) / target_chunks;
        const chunk_size: u32 = @intCast(@max(min_chunk, @min(max_chunk, per_chunk)));
        const num_chunks: u32 = (batch_len + chunk_size - 1) / chunk_size;
        try pool.chunks.resize(self.gpa, num_chunks);
        @memset(pool.chunks.items, .{});
        pool.checker = self;
        if (packed_mode) pool.packed_mode = true;
        pool.level_start = self.head;
        pool.level_end = batch_end;
        pool.full_level_end = level_end;
        pool.chunk_size = chunk_size;
        pool.num_chunks = num_chunks;
        pool.deadlock = deadlock;
        pool.next_chunk.store(0, .monotonic);
        pool.min_fail_parent.store(no_parent, .monotonic);
        pool.need_serial_flag.store(false, .monotonic);
        if (packed_mode) {
            pool.shape_mismatch_flag.store(false, .monotonic);
            pool.mismatch_var_lo.store(0, .monotonic);
            pool.mismatch_var_hi.store(0, .monotonic);
        }
        pool.oom_flag.store(false, .monotonic);
    }

    fn prepare_parallel_packed_pool(
        self: *Checker,
        batch_end: u32,
        level_end: u32,
        deadlock: bool,
    ) BfsError!*GeneralWorkerPool {
        assert(self.packed_active);
        assert(!self.fast_fps_active);
        assert(batch_end > self.head);
        assert(batch_end <= level_end);
        const wcount: u32 = @min(self.opts.workers, max_general_workers);
        if (self.worker_pool == null) {
            self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
        }
        const pool = self.worker_pool.?;
        const batch_len = batch_end - self.head;
        const per_w: usize = (batch_len + wcount - 1) / wcount;
        for (pool.workers) |*w| {
            w.reset_level();
            try w.reserve_packed_level(per_w, self.packed_schema.total_slots);
            try w.env.sync_worker(self.env, null);
        }
        if (!self.record or self.can_use_atomic_record()) {
            try self.fps.prepare_atomic(self.gpa, batch_len);
            pool.atomic_fps = &self.fps;
            try pool.level_set.prepare(self.gpa, batch_len, false);
        } else {
            pool.atomic_fps = null;
            try pool.level_set.prepare(self.gpa, batch_len, true);
        }
        const min_chunk: u32 = if (batch_len >= wcount * 64) 32 else 8;
        try self.setup_pool_batch(
            pool,
            wcount,
            batch_len,
            batch_end,
            level_end,
            deadlock,
            min_chunk,
            256,
            true,
        );
        return pool;
    }

    fn run_parallel_level_packed(
        self: *Checker,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(batch_end > self.head);
        assert(batch_end <= level_end);
        if (!try self.sync_leaf_range_cache()) {
            self.need_restart_unpacked = true;
            return null;
        }
        if (self.fast_fps_active) try self.migrate_fast_fps_to_fps();
        const pool = try self.prepare_parallel_packed_pool(batch_end, level_end, deadlock);
        try pool.ensure_threads();
        pool.dispatch(.expand);
        pool.packed_mode = false;
        self.fold_worker_interp_steps(pool);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        if (pool.shape_mismatch_flag.load(.acquire) or pool.need_serial_flag.load(.acquire)) {
            if (pool.shape_mismatch_flag.load(.acquire) and !pool.need_serial_flag.load(.acquire)) {
                const lo: u64 = pool.mismatch_var_lo.load(.acquire);
                const hi: u64 = pool.mismatch_var_hi.load(.acquire);
                self.packed_mismatch_mask |= lo | (hi << 32);
            }
            self.need_restart_unpacked = true;
            return null;
        }
        return self.commit_parallel_packed_level(pool, batch_end, level_end, lvl, deadlock);
    }

    fn mark_used_worker_leaves(self: *const Checker, w: *GeneralWorker) BfsError!bool {
        assert(self.packed_active);
        const n_new = w.leaf_buf.vals.items.len;
        assert(n_new > 0);
        try w.leaf_buf.remap.resize(self.gpa, n_new);
        @memset(w.leaf_buf.remap.items, packed_row.leaf_none);
        try w.leaf_buf.var_masks.resize(self.gpa, n_new);
        @memset(w.leaf_buf.var_masks.items, 0);
        const stride: usize = self.packed_schema.total_slots;
        const raw = &self.packed_schema.slot_is_raw;
        const vidx = &self.packed_schema.slot_var_idx;
        var any_used = false;
        for (w.packed_succs.items) |ps| {
            if (!ps.has_local_leaf or ps.row_start == invalid) continue;
            const src = w.staged_packed.items[ps.row_start..][0..stride];
            for (src, 0..) |lid, si| {
                if (!raw[si] and (lid & packed_row.local_leaf_bit) != 0) {
                    const li = lid & ~packed_row.local_leaf_bit;
                    w.leaf_buf.remap.items[li] = 1;
                    w.leaf_buf.var_masks.items[li] |= (@as(u64, 1) << @intCast(vidx[si]));
                    any_used = true;
                }
            }
        }
        return any_used;
    }

    fn merge_worker_leaves(self: *Checker, pool: *GeneralWorkerPool) BfsError!bool {
        assert(self.packed_active);
        assert(pool.workers.len <= max_general_workers);
        for (pool.workers) |*w| {
            if (w.leaf_buf.vals.items.len == 0) continue;
            if (!try self.mark_used_worker_leaves(w)) continue;
            self.env.pool.pro_map.clear();
            std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
            w.env.pool.shared_curr = null;
            w.env.pool.curr_entries = 0;
            defer {
                std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                self.env.pool.pro_map.clear();
            }
            for (w.leaf_buf.vals.items, 0..) |sv, li| {
                if (w.leaf_buf.remap.items[li] == packed_row.leaf_none) continue;
                const vfp = w.leaf_buf.fps.items[li];
                const hit = self.packed_leaves.lookup_frozen_fp(
                    &w.env.pool,
                    sv,
                    vfp,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                };
                if (hit) |existing| {
                    self.packed_leaves.mark_var_mask(existing, w.leaf_buf.var_masks.items[li]);
                    w.leaf_buf.remap.items[li] = existing;
                    continue;
                }
                const pvid = self.env.pool.promote_from(
                    &w.env.pool,
                    sv,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                };
                const glid = self.packed_leaves.intern_perm(
                    self.gpa,
                    &self.env.pool,
                    pvid,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => return false,
                };
                assert(self.packed_leaves.fp_of(glid).eql(vfp));
                if (self.packed_sym.active and glid == self.packed_sym.synced_leaves) {
                    try self.packed_sym.copy_from_worker(self.gpa, &w.local_sym, li);
                }
                self.packed_leaves.mark_var_mask(glid, w.leaf_buf.var_masks.items[li]);
                w.leaf_buf.remap.items[li] = glid;
            }
        }
        return true;
    }

    fn commit_parallel_packed_level(
        self: *Checker,
        pool: *GeneralWorkerPool,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(batch_end > self.head);
        assert(batch_end <= level_end);
        const fail_sid = pool.min_fail_parent.load(.acquire);
        const merged = try self.merge_worker_leaves(pool);
        if (!merged) {
            self.need_restart_unpacked = true;
            return null;
        }
        if (self.record) {
            if (fail_sid == no_parent and pool.workers.len > 1 and
                self.can_parallel_commit_packed_record(pool))
            {
                try self.commit_chunks_packed_record_parallel(pool, lvl);
            } else {
                if (pool.atomic_fps != null) try self.fps.strip_uncommitted(self.gpa);
                try self.commit_chunks_packed_record(pool, fail_sid, lvl);
            }
        } else if (fail_sid == no_parent and pool.workers.len > 1 and
            self.can_parallel_commit_packed(pool))
        {
            try self.commit_chunks_packed_parallel(pool, lvl);
        } else {
            try self.commit_chunks_packed(pool, fail_sid, lvl);
        }
        var any_full = false;
        for (pool.workers) |*w| {
            if (w.had_table_full) any_full = true;
            w.reset_level();
        }
        if (fail_sid != no_parent or any_full) {
            for (pool.workers) |*w| w.invalidate_seen_cache();
        }
        if (fail_sid != no_parent) {
            if (!self.record) try self.fps.strip_uncommitted(self.gpa);
            return self.finish_parallel_fail_sid_packed(fail_sid, level_end, lvl, deadlock);
        }
        assert(self.head == batch_end);
        if (self.head == level_end) {
            if (self.frontier) |*front| {
                front.advance_packed(self.gpa, self.count());
                self.direct_sym.begin_level();
            } else {
                self.advance_record_accs(level_end);
            }
        }
        return null;
    }

    fn finish_parallel_fail_sid_packed(
        self: *Checker,
        fail_sid: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(fail_sid < level_end);
        assert(self.head <= fail_sid);
        defer self.env.reset_scratch();
        self.direct_sym.orbit_parent_sid = no_parent;
        while (self.head <= fail_sid) {
            const sid = self.head;
            self.head += 1;
            self.sync_stats(lvl);
            switch (try self.expand_packed(sid, lvl, deadlock)) {
                .ok => self.advance_packed_level_if_done(level_end),
                .failure => |f| return f,
                .fallback_unpacked => {
                    self.need_restart_unpacked = true;
                    return null;
                },
            }
        }
        return null;
    }

    inline fn prefetch_packed_slot(self: *const Checker, pf_slot: u32) void {
        assert(self.packed_active);
        assert(self.fps.owner_sids.len == self.fps.capacity());
        if (pf_slot == no_parent) return;
        @prefetch(&self.fps.owner_sids[pf_slot], .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(&self.fps.groups[pf_slot / fpset_mod.group_width], .{
            .rw = .write,
            .locality = 1,
            .cache = .data,
        });
    }

    inline fn commit_one_packed_succ(
        self: *Checker,
        front: *Frontier,
        w: *const GeneralWorker,
        sid: u32,
        ps: PackedPendingSucc,
        stride: usize,
        lvl: u32,
        atomic_grew: *bool,
    ) BfsError!bool {
        assert(self.packed_active);
        assert(sid < self.head);
        const won = if (ps.fp_slot != no_parent)
            (if (atomic_grew.*)
                self.fps.commit_by_fp(ps.fp, sid)
            else
                self.fps.commit_slot(ps.fp_slot, sid))
        else
            try self.fps.commit_or_put(self.gpa, ps.fp, sid, atomic_grew);
        if (!won) return false;
        const src = w.staged_packed.items[ps.row_start..][0..stride];
        if (!ps.has_local_leaf) {
            front.next_packed.appendSliceAssumeCapacity(src);
        } else {
            for (src, 0..) |lid, si| {
                const glid = if (!self.packed_schema.slot_is_raw[si] and
                    (lid & packed_row.local_leaf_bit) != 0)
                blk: {
                    const g = w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit];
                    self.packed_leaves.mark_var(g, self.packed_schema.slot_var_idx[si]);
                    break :blk g;
                } else lid;
                front.next_packed.appendAssumeCapacity(glid);
            }
        }
        if (!self.packed_sym.active) front.next_accs.appendAssumeCapacity(ps.acc);
        self.parent.appendAssumeCapacity(sid);
        self.step.appendAssumeCapacity(ps.ordinal);
        self.total_distinct += 1;
        self.depth = @max(self.depth, lvl + 1);
        return true;
    }

    fn can_parallel_commit_packed(self: *const Checker, pool: *const GeneralWorkerPool) bool {
        assert(self.packed_active);
        assert(!self.record);
        if (self.trace_log != null or pool.num_chunks < 2) return false;
        var staged_total: usize = 0;
        for (pool.workers) |*w| {
            if (w.had_table_full) return false;
            staged_total += w.packed_succs.items.len;
        }
        const min_staged: usize = if (self.parallel_min_frontier == parallel_frontier_min_default)
            parallel_commit_min_staged
        else
            256;
        return staged_total >= min_staged;
    }

    fn can_parallel_commit_packed_record(
        self: *const Checker,
        pool: *const GeneralWorkerPool,
    ) bool {
        assert(self.packed_active);
        assert(self.record);
        assert(pool.workers.len >= 1);
        if (pool.atomic_fps == null or pool.num_chunks < 2) return false;
        if (self.trace_log != null or
            (self.hooks != null and self.hooks.?.on_step_fn != null) or
            self.opts.capture_graph_max > 0)
        {
            return false;
        }
        var total_work: usize = 0;
        for (pool.workers) |*w| {
            if (w.had_table_full or w.had_high_deg) return false;
            total_work += w.packed_succs.items.len + w.packed_old_edges.items.len;
        }
        const min_work: usize = if (self.parallel_min_frontier == parallel_frontier_min_default)
            parallel_commit_min_staged
        else
            256;
        return total_work >= min_work;
    }

    fn scatter_packed_record_states(
        self: *Checker,
        pool: *GeneralWorkerPool,
        total_won: u32,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active and self.record);
        assert(total_won > 0);
        assert(self.packed_all.count == self.count());
        if (self.packed_leaves.count() > 0) {
            try self.packed_all.ensure_width(self.gpa, @intCast(self.packed_leaves.count() - 1));
        }
        const old_states = self.count();
        const old_accs = self.record_next_accs.items.len;
        const old_parent = self.parent.items.len;
        const old_level = self.level.items.len;
        const old_act = self.act.items.len;
        try self.packed_all.reserve_rows(self.gpa, total_won);
        try self.record_next_accs.resize(self.gpa, old_accs + total_won);
        try self.parent.resize(self.gpa, old_parent + total_won);
        try self.level.resize(self.gpa, old_level + total_won);
        try self.act.resize(self.gpa, old_act + total_won);
        pool.commit_packed_all = &self.packed_all;
        pool.commit_state_base = old_states;
        pool.commit_lvl = lvl + 1;
        pool.commit_next_accs = self.record_next_accs.items[old_accs..];
        pool.commit_parent = self.parent.items[old_parent..];
        pool.commit_level = self.level.items[old_level..];
        pool.commit_act = self.act.items[old_act..];
        self.fps.size += total_won;
        self.total_distinct += total_won;
        self.depth = @max(self.depth, lvl + 1);
        pool.dispatch(.commit_scatter_record_states);
    }

    fn dispatch_and_sum_commit_chunks(
        self: *Checker,
        pool: *GeneralWorkerPool,
        task: PoolTask,
    ) BfsError!struct { won: u32, edges: usize } {
        pool.oom_flag.store(false, .monotonic);
        pool.dispatch(task);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        var won: u32 = 0;
        var edges: usize = 0;
        var gen: u64 = 0;
        var parents: u32 = 0;
        for (pool.chunks.items) |*cm| {
            cm.dst_offset = won;
            cm.edge_offset = edges;
            won += cm.won_count;
            edges += cm.edge_count;
            gen += cm.gen_count;
            parents += cm.parent_count;
        }
        self.head += parents;
        self.generated += gen;
        try self.merge_worker_outdegrees(pool);
        return .{ .won = won, .edges = edges };
    }

    fn commit_chunks_packed_record_parallel(
        self: *Checker,
        pool: *GeneralWorkerPool,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active and self.record);
        assert(pool.atomic_fps != null);
        assert(pool.num_chunks == pool.chunks.items.len);
        const sum = try self.dispatch_and_sum_commit_chunks(pool, .commit_count_packed_record);
        const total_won = sum.won;
        const total_edges = sum.edges;
        pool.commit_state_base = self.count();
        if (total_won > 0) try self.scatter_packed_record_states(pool, total_won, lvl);
        if (self.head > self.edge_deg.items.len) {
            try self.edge_deg.appendNTimes(self.gpa, 0, self.head - self.edge_deg.items.len);
        }
        if (total_edges > 0) {
            const old_edges = self.edge_to.items.len;
            try self.edge_to.resize(self.gpa, old_edges + total_edges);
            try self.edge_act.resize(self.gpa, old_edges + total_edges);
            pool.commit_edge_to = self.edge_to.items[old_edges..];
            pool.commit_edge_act = self.edge_act.items[old_edges..];
            pool.commit_edge_deg = self.edge_deg.items;
            pool.dispatch(.commit_scatter_record_edges);
        }
        if (self.head > 0) {
            self.last_edge_from = self.head - 1;
            self.last_edge_start = self.edge_to.items.len;
        }
    }

    fn merge_worker_outdegrees(self: *Checker, pool: *const GeneralWorkerPool) BfsError!void {
        assert(pool.workers.len <= max_general_workers);
        var max_len = self.outdeg.items.len;
        for (pool.workers) |*w| {
            var hi = w.outdeg.items.len;
            while (hi > 0 and w.outdeg.items[hi - 1] == 0) hi -= 1;
            if (hi > max_len) max_len = hi;
        }
        if (max_len > self.outdeg.items.len) {
            const old = self.outdeg.items.len;
            try self.outdeg.resize(self.gpa, max_len);
            @memset(self.outdeg.items[old..], 0);
        }
        for (pool.workers) |*w| {
            self.outdeg_count += w.outdeg_count;
            self.outdeg_sum += w.outdeg_sum;
            for (w.outdeg.items, 0..) |cnt, deg| {
                if (cnt > 0) self.outdeg.items[deg] += cnt;
            }
        }
        assert(self.outdeg_count <= self.head);
    }

    fn commit_chunks_packed_parallel(
        self: *Checker,
        pool: *GeneralWorkerPool,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active);
        assert(!self.record);
        assert(pool.num_chunks == pool.chunks.items.len);
        const total_won = (try self.dispatch_and_sum_commit_chunks(pool, .commit_count_packed)).won;
        if (total_won == 0) return;
        const front = &(self.frontier.?);
        const stride: usize = self.packed_schema.total_slots;
        const old_next = front.next_packed.items.len / stride;
        const old_parent = self.parent.items.len;
        const old_step = self.step.items.len;
        try front.next_packed.resize(self.gpa, (old_next + total_won) * stride);
        if (!self.packed_sym.active) {
            try front.next_accs.resize(self.gpa, old_next + total_won);
            pool.commit_next_accs = front.next_accs.items[old_next..];
        } else {
            pool.commit_next_accs = &.{};
        }
        try self.parent.resize(self.gpa, old_parent + total_won);
        try self.step.resize(self.gpa, old_step + total_won);
        pool.commit_next_packed = front.next_packed.items[old_next * stride ..];
        pool.commit_parent = self.parent.items[old_parent..];
        pool.commit_step = self.step.items[old_step..];
        self.fps.size += total_won;
        self.total_distinct += total_won;
        self.depth = @max(self.depth, lvl + 1);
        pool.dispatch(.commit_scatter_packed);
    }

    fn commit_chunks_packed(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active);
        assert(pool.num_chunks == pool.chunks.items.len);
        const front = &(self.frontier.?);
        const stride: usize = self.packed_schema.total_slots;
        var atomic_grew = false;
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &pool.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const first_s = ps_slice[0].succ_start;
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            const chunk_succs = end_s - first_s;
            if (chunk_succs > 0) {
                try self.parent.ensureUnusedCapacity(self.gpa, chunk_succs);
                try self.step.ensureUnusedCapacity(self.gpa, chunk_succs);
                if (!self.packed_sym.active) {
                    try front.next_accs.ensureUnusedCapacity(self.gpa, chunk_succs);
                }
                try front.next_packed.ensureUnusedCapacity(self.gpa, chunk_succs * stride);
            }
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) return;
                assert(pp.sid == self.head);
                self.head += 1;
                self.generated += pp.gen_count;
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s and !atomic_grew) {
                        self.prefetch_packed_slot(w.packed_succs.items[pf_idx].fp_slot);
                    }
                    if (try self.commit_one_packed_succ(
                        front,
                        w,
                        pp.sid,
                        ps,
                        stride,
                        lvl,
                        &atomic_grew,
                    )) fresh += 1;
                }
                try self.record_outdegree(fresh);
            }
        }
    }

    inline fn remap_packed_row(
        self: *Checker,
        w: *const GeneralWorker,
        ps: PackedPendingSucc,
        stride: usize,
        buf: *[packed_row.max_flat_slots]packed_row.LeafId,
    ) []const packed_row.LeafId {
        assert(self.packed_active);
        assert(ps.row_start + stride <= w.staged_packed.items.len);
        const src = w.staged_packed.items[ps.row_start..][0..stride];
        if (!ps.has_local_leaf) return src;
        for (src, 0..) |lid, si| {
            buf[si] = if (!self.packed_schema.slot_is_raw[si] and
                (lid & packed_row.local_leaf_bit) != 0)
            blk: {
                const g = w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit];
                self.packed_leaves.mark_var(g, self.packed_schema.slot_var_idx[si]);
                break :blk g;
            } else lid;
        }
        return buf[0..stride];
    }

    inline fn append_edge_fast(
        self: *Checker,
        sid: u32,
        dst: u32,
        ai: i32,
        fast: bool,
    ) BfsError!void {
        assert(sid < self.count());
        assert(dst < self.count());
        if (fast) {
            self.edge_to.appendAssumeCapacity(dst);
            self.edge_act.appendAssumeCapacity(ai);
            self.edge_deg.items[sid] += 1;
            return;
        }
        _ = try self.append_edge_meta(sid, dst, ai);
    }

    fn commit_one_packed_succ_record(
        self: *Checker,
        w: *const GeneralWorker,
        sid: u32,
        ps: PackedPendingSucc,
        stride: usize,
        lvl: u32,
        fast_edges: bool,
    ) BfsError!bool {
        assert(self.packed_active);
        assert(self.record);
        assert(sid < self.head);
        if (ps.row_start == invalid) {
            const eid = self.fps.get(ps.fp).?;
            try self.append_edge_fast(sid, eid, ps.ai, fast_edges);
            return false;
        }
        const existing = try self.fps.put(self.gpa, ps.fp, self.count());
        if (existing) |eid| {
            try self.append_edge_fast(sid, eid, ps.ai, fast_edges);
            return false;
        }
        const id = self.count();
        var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const row_slots = self.remap_packed_row(w, ps, stride, &tmp);
        try self.packed_all.append_row(self.gpa, row_slots);
        try self.record_next_accs.append(self.gpa, ps.acc);
        try self.parent.append(self.gpa, sid);
        try self.level.append(self.gpa, lvl + 1);
        try self.act.append(self.gpa, ps.ai);
        self.total_distinct += 1;
        self.depth = @max(self.depth, lvl + 1);
        try self.append_edge_fast(sid, id, ps.ai, fast_edges);
        return true;
    }

    fn commit_chunks_packed_record(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active);
        assert(self.record);
        assert(pool.num_chunks == pool.chunks.items.len);
        const stride: usize = self.packed_schema.total_slots;
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &pool.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const first_p = ps_slice[0];
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            const chunk_edges = (end_s - first_p.succ_start) +
                ((last_p.old_start + last_p.old_len) - first_p.old_start);
            if (chunk_edges > 0) {
                try self.edge_to.ensureUnusedCapacity(self.gpa, chunk_edges);
                try self.edge_act.ensureUnusedCapacity(self.gpa, chunk_edges);
            }
            const want_deg = @as(usize, last_p.sid) + 1;
            if (want_deg > self.edge_deg.items.len) {
                try self.edge_deg.appendNTimes(self.gpa, 0, want_deg - self.edge_deg.items.len);
            }
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) return;
                assert(pp.sid == self.head);
                self.head += 1;
                self.generated += pp.gen_count;
                const fast_edges = pp.old_len <= 64 and pp.succ_len <= 64;
                const olds = w.packed_old_edges.items[pp.old_start..][0..pp.old_len];
                if (fast_edges) {
                    self.last_edge_from = pp.sid;
                    self.last_edge_start = self.edge_to.items.len;
                    for (olds) |oe| {
                        self.edge_to.appendAssumeCapacity(oe.to);
                        self.edge_act.appendAssumeCapacity(oe.ai);
                    }
                    self.edge_deg.items[pp.sid] += pp.old_len;
                } else {
                    for (olds) |oe| _ = try self.append_edge_meta(pp.sid, oe.to, oe.ai);
                }
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 16;
                    if (pf_idx < end_s) {
                        const gi: usize = @intCast(
                            w.packed_succs.items[pf_idx].fp.lo & self.fps.group_mask,
                        );
                        @prefetch(&self.fps.groups[gi], .{ .rw = .write, .locality = 1 });
                    }
                    const add = try self.commit_one_packed_succ_record(
                        w,
                        pp.sid,
                        ps,
                        stride,
                        lvl,
                        fast_edges,
                    );
                    fresh += @intFromBool(add);
                }
                try self.record_outdegree(fresh);
            }
        }
    }

    fn run_parallel_level(
        self: *Checker,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(batch_end > self.head);
        assert(batch_end <= level_end);
        assert(self.can_parallel_level(batch_end - self.head));
        if (self.fast_fps_active) try self.migrate_fast_fps_to_fps();
        const wcount: u32 = @min(self.opts.workers, max_general_workers);
        if (self.worker_pool == null) {
            self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
        }
        const pool = self.worker_pool.?;
        if (self.frontier) |*front| try front.prepare_parallel(self.env);
        const curr_arena: ?*const ValueArena = if (self.frontier) |*front|
            (if (front.level > 1) &self.env.pool.arenas[1] else null)
        else
            null;
        for (pool.workers) |*w| {
            w.reset_level();
            try w.env.sync_worker(self.env, curr_arena);
            w.curr_stage_flat = w.env.pool.curr_entries <= max_flat_curr_stage;
        }
        const batch_len = batch_end - self.head;
        const use_atomic_fp = !disk_store.is_wasm and self.env.view == null and
            (!self.has_symmetry() or self.direct_sym.active()) and
            !self.exact_keys_active() and !self.record and !self.por_plan.active() and
            self.fp_spill_limit == 0 and !self.has_spilled_fps() and self.hooks == null;
        if (use_atomic_fp) try self.fps.prepare_atomic(self.gpa, batch_len);
        const use_lset = !use_atomic_fp and self.env.view == null and
            (!self.has_symmetry() or (self.direct_sym.active() and !self.record)) and
            !self.exact_keys_active() and !self.por_plan.active();
        try pool.level_set.prepare(self.gpa, batch_len, use_lset);
        pool.atomic_fps = if (use_atomic_fp) &self.fps else null;
        try self.setup_pool_batch(
            pool,
            wcount,
            batch_len,
            batch_end,
            level_end,
            deadlock,
            8,
            64,
            false,
        );
        try pool.ensure_threads();
        pool.dispatch(.expand);
        self.fold_worker_interp_steps(pool);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        if (pool.need_serial_flag.load(.acquire)) {
            if (use_atomic_fp) try self.fps.strip_uncommitted(self.gpa);
            self.parallel_disabled = true;
            return null;
        }
        return self.commit_parallel_level(pool, batch_end, level_end, lvl, deadlock);
    }

    fn dedup_parallel_batch_on_disk(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
    ) disk_store.StoreError!void {
        assert(self.has_spilled_fps());
        assert(pool.num_chunks == pool.chunks.items.len);
        const dfp = &(self.disk_fp.?);
        self.dedup_queries.clearRetainingCapacity();
        self.dedup_refs.clearRetainingCapacity();
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &pool.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) break;
                var si: u32 = 0;
                while (si < pp.succ_len) : (si += 1) {
                    const sidx = pp.succ_start + si;
                    const ps = w.succs.items[sidx];
                    if (ps.old_id != no_parent or ps.row_start == invalid) continue;
                    if (!dfp.bloom_may_contain(ps.fp)) continue;
                    if (self.fps.get(ps.fp) != null) continue;
                    const qi: u32 = @intCast(self.dedup_queries.items.len);
                    try self.dedup_queries.append(self.gpa, .{ .fp = ps.fp, .out_idx = qi });
                    try self.dedup_refs.append(self.gpa, .{
                        .worker_id = cm.worker_id,
                        .succ_idx = sidx,
                    });
                }
            }
        }
        const nq = self.dedup_queries.items.len;
        if (nq == 0) return;
        try self.dedup_hits.resize(self.gpa, nq);
        @memset(self.dedup_hits.items, false);
        disk_store.sort_and_bucket_queries(self.dedup_queries.items, &pool.dedup_starts);
        pool.dedup_store = dfp;
        pool.dedup_queries = self.dedup_queries.items;
        pool.dedup_hits = self.dedup_hits.items;
        pool.next_part.store(0, .monotonic);
        pool.dedup_err.store(0, .monotonic);
        pool.oom_flag.store(false, .monotonic);
        pool.dispatch(.dedup_disk);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        const err_code = pool.dedup_err.load(.acquire);
        if (err_code != 0) return decode_store_err(err_code);
        for (self.dedup_hits.items, 0..) |hit, qi| {
            if (!hit) continue;
            const ref = self.dedup_refs.items[qi];
            pool.workers[ref.worker_id].succs.items[ref.succ_idx].old_id = disk_seen_id;
        }
    }

    fn commit_parallel_level(
        self: *Checker,
        pool: *GeneralWorkerPool,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(batch_end > self.head);
        assert(batch_end <= level_end);
        assert(pool.num_chunks == pool.chunks.items.len);
        const fail_sid = pool.min_fail_parent.load(.acquire);
        if (self.has_spilled_fps()) {
            self.dedup_parallel_batch_on_disk(pool, fail_sid) catch |err| {
                return try self.store_failure("Disk fingerprint read failed", err);
            };
        }
        if (try self.commit_parallel_chunks_phase(pool, fail_sid, lvl)) |f| return f;
        if (fail_sid != no_parent) {
            if (pool.atomic_fps != null) try self.fps.strip_uncommitted(self.gpa);
            return self.finish_parallel_fail_sid(fail_sid, level_end, lvl, deadlock);
        }
        assert(self.head == batch_end);
        return self.finish_parallel_batch_end(level_end);
    }

    fn commit_parallel_chunks_phase(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
    ) BfsError!?Failure {
        assert(pool.num_chunks == pool.chunks.items.len);
        if (self.frontier) |*front| {
            var entry_bases: [max_general_workers]u32 = @splat(0);
            defer {
                for (pool.workers) |*w| w.reset_level();
                self.env.pool.pro_map.clear();
                front.temp_remap.clear();
            }
            try self.bulk_merge_worker_arenas(front, pool, &entry_bases);
            self.commit_chunks(pool, fail_sid, lvl, &entry_bases) catch |err| {
                return try self.store_failure("Disk store write failed", err);
            };
        } else {
            for (pool.workers) |*w| {
                std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                w.env.pool.shared_curr = null;
                w.env.pool.curr_entries = 0;
            }
            defer {
                for (pool.workers) |*w| {
                    std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                    w.reset_level();
                }
                self.env.pool.pro_map.clear();
            }
            self.commit_chunks(pool, fail_sid, lvl, null) catch |err| {
                return try self.store_failure("Disk store write failed", err);
            };
        }
        assert(self.metadata_valid());
        return null;
    }

    fn finish_parallel_fail_sid(
        self: *Checker,
        fail_sid: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.head == fail_sid);
        assert(fail_sid < level_end);
        self.head += 1;
        self.sync_stats(lvl);
        if (try self.expand(fail_sid, lvl, level_end)) |f| return f;
        if (self.acts.items.len == 0 and deadlock) {
            return .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = fail_sid,
            };
        }
        self.perm_memo.clear();
        if (self.frontier) |*front| {
            front.reset_expansion(self.env);
            return self.advance_or_flush_frontier(front, level_end, front.end, true);
        }
        self.env.reset_scratch();
        return null;
    }

    fn advance_or_flush_frontier(
        self: *Checker,
        front: *Frontier,
        level_end: u32,
        mem_end: u32,
        force_flush: bool,
    ) BfsError!?Failure {
        if (self.disk_frontier_active()) {
            if (self.head == level_end) {
                self.disk_advance(front, self.count()) catch |err| {
                    return try self.store_failure("Disk frontier advance failed", err);
                };
            } else if (force_flush or front.next_rows.items.len >=
                @as(usize, disk_batch_max) * @max(self.n, 1))
            {
                self.disk_flush_next(front) catch |err| {
                    return try self.store_failure("Disk frontier spill failed", err);
                };
            }
        } else if (self.head == mem_end) {
            try front.advance(self.env, self.gpa, self.count());
            self.direct_sym.begin_level();
        }
        return null;
    }

    fn finish_parallel_batch_end(self: *Checker, level_end: u32) BfsError!?Failure {
        assert(self.head <= level_end);
        assert(level_end <= self.count());
        if (self.frontier) |*front| {
            if (try self.advance_or_flush_frontier(front, level_end, level_end, true)) |f| return f;
        }
        assert(self.metadata_valid());
        return null;
    }

    fn bulk_merge_worker_arenas(
        self: *Checker,
        front: *Frontier,
        pool: *GeneralWorkerPool,
        entry_bases: *[max_general_workers]u32,
    ) BfsError!void {
        assert(!self.exact_keys_active());
        assert(!self.record);
        assert(pool.workers.len <= max_general_workers);
        const next = &front.next_level_arena;
        var total_entries: usize = next.entries.items.len;
        var total_ids: usize = next.ids.items.len;
        for (pool.workers) |*w| {
            total_entries += w.kept_arena.entries.items.len;
            total_ids += w.kept_arena.ids.items.len;
        }
        if (total_entries >= value.arena_entries_max or total_ids > std.math.maxInt(u32)) {
            return error.OutOfMemory;
        }
        const alloc = self.env.gpa;
        try next.entries.ensureTotalCapacity(alloc, total_entries);
        try next.fps.ensureTotalCapacity(alloc, total_entries);
        try next.enums.ensureTotalCapacity(alloc, total_entries);
        try next.ids.ensureTotalCapacity(alloc, total_ids);
        for (pool.workers, 0..) |*w, wi| {
            const eb: u32 = @intCast(next.entries.items.len);
            const kb: u32 = @intCast(next.ids.items.len);
            entry_bases[wi] = eb;
            const src = &w.kept_arena;
            if (src.entries.items.len == 0) continue;
            if (w.has_shallow) front.next_has_shallow = true;
            next.entries.appendSliceAssumeCapacity(src.entries.items);
            next.fps.appendSliceAssumeCapacity(src.fps.items);
            next.enums.appendSliceAssumeCapacity(src.enums.items);
            next.ids.appendSliceAssumeCapacity(src.ids.items);
            if (eb != 0 or kb != 0) rebase_merged_entries(next, eb, kb);
        }
    }

    fn rebase_merged_entries(next: *ValueArena, eb: u32, kb: u32) void {
        assert(eb <= next.entries.items.len);
        assert(kb <= next.ids.items.len);
        for (next.entries.items[eb..]) |*e| {
            if (value.ValuePool.has_kids(e.tag)) {
                e.a += kb;
                if (eb != 0) {
                    const kcount = StoredValue.kid_count(e.*);
                    const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
                    for (next.ids.items[e.a + first .. e.a + kcount]) |*kid| {
                        if (value.ValuePool.is_scratch(kid.*)) kid.* += eb;
                    }
                }
            } else if (eb != 0) {
                switch (e.tag) {
                    .subset, .seq_set, .k_subset => {
                        if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                    },
                    .fcn_set, .cup, .cap, .diff => {
                        if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                        if (value.ValuePool.is_scratch(e.b)) e.b += eb;
                    },
                    else => {},
                }
            }
        }
    }

    fn commit_chunks(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
        bulk_bases: ?*const [max_general_workers]u32,
    ) disk_store.StoreError!void {
        assert(pool.num_chunks == pool.chunks.items.len);
        assert((bulk_bases != null) == (self.frontier != null));
        var last_worker: u16 = std.math.maxInt(u16);
        var spilled_mid_batch = false;
        const atomic_fp = pool.atomic_fps != null;
        var atomic_grew = false;
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            if (bulk_bases == null and cm.worker_id != last_worker) {
                self.env.pool.pro_map.clear();
                last_worker = cm.worker_id;
            }
            const w = &pool.workers[cm.worker_id];
            const bulk_base: ?u32 = if (bulk_bases) |bb| bb[cm.worker_id] else null;
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const first_s = ps_slice[0].succ_start;
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            assert(end_s <= w.succs.items.len);
            assert(first_s <= end_s);
            const chunk_succs = end_s - first_s;
            if (chunk_succs > 0) try self.reserve_chunk_storage(chunk_succs);
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) return;
                assert(pp.sid == self.head);
                self.head += 1;
                self.generated += pp.gen_count;
                if (pp.por_ample) self.por_ample_commits += 1;
                var fresh: u32 = 0;
                const ss = w.succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 12;
                    if (pf_idx < end_s) {
                        self.prefetch_commit_succ(w.succs.items[pf_idx], atomic_fp, atomic_grew);
                    }
                    try self.commit_one_succ(
                        w,
                        pp.sid,
                        ps,
                        lvl,
                        bulk_base,
                        &fresh,
                        &spilled_mid_batch,
                        atomic_fp,
                        &atomic_grew,
                    );
                }
                try self.record_outdegree(fresh);
            }
        }
    }

    inline fn prefetch_commit_succ(
        self: *const Checker,
        pf_s: PendingSucc,
        atomic_fp: bool,
        atomic_grew: bool,
    ) void {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        assert(!atomic_fp or self.fps.owner_sids.len == self.fps.capacity());
        if (atomic_fp and !atomic_grew and pf_s.fp_slot != no_parent) {
            @prefetch(&self.fps.owner_sids[pf_s.fp_slot], .{
                .rw = .write,
                .locality = 1,
                .cache = .data,
            });
            @prefetch(&self.fps.groups[pf_s.fp_slot / fpset_mod.group_width], .{
                .rw = .write,
                .locality = 1,
                .cache = .data,
            });
            return;
        }
        if (!atomic_fp) {
            const gi: usize = @intCast(pf_s.fp.lo & self.fps.group_mask);
            @prefetch(&self.fps.groups[gi], .{ .rw = .write, .locality = 1, .cache = .data });
        }
    }

    fn reserve_chunk_storage(self: *Checker, chunk_succs: u32) BfsError!void {
        assert(chunk_succs > 0);
        assert(self.n == self.env.var_count());
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, chunk_succs);
        if (self.perms.items.len > 0) {
            try self.state_perm.ensureUnusedCapacity(self.gpa, chunk_succs);
        }
        if (self.frontier) |*front| {
            if (self.trace_log == null) {
                try self.step.ensureUnusedCapacity(self.gpa, chunk_succs);
                if (self.por_plan.active()) {
                    try self.step_act.ensureUnusedCapacity(self.gpa, chunk_succs);
                }
            }
            if (self.can_delta_fp()) {
                try front.next_accs.ensureUnusedCapacity(self.gpa, chunk_succs);
            }
            try front.next_rows.ensureUnusedCapacity(self.gpa, @as(usize, chunk_succs) * self.n);
        }
    }

    fn commit_one_succ(
        self: *Checker,
        w: *GeneralWorker,
        sid: u32,
        ps: PendingSucc,
        lvl: u32,
        bulk_base: ?u32,
        fresh: *u32,
        spilled_mid_batch: *bool,
        atomic_fp: bool,
        atomic_grew: *bool,
    ) disk_store.StoreError!void {
        assert(sid < self.head);
        assert(lvl >= 1);
        if (atomic_fp) {
            assert(!self.record);
            assert(!self.exact_keys_active());
            const won = if (ps.fp_slot != no_parent)
                (if (atomic_grew.*)
                    self.fps.commit_by_fp(ps.fp, sid)
                else
                    self.fps.commit_slot(ps.fp_slot, sid))
            else
                try self.fps.commit_or_put(self.gpa, ps.fp, sid, atomic_grew);
            if (!won) return;
            const cand = w.staged_rows.items[ps.row_start..][0..self.n];
            _ = try self.store_state_from_worker(w, cand, sid, lvl + 1, ps, bulk_base);
            fresh.* += 1;
            return;
        }
        if (ps.old_id != no_parent) {
            assert(!self.record or ps.old_id != disk_seen_id);
            if (self.record) try self.add_edge_from_worker(sid, ps.old_id, ps.ai, w, ps.row_start);
            return;
        }
        if (ps.row_start == invalid) {
            assert(self.record and !self.has_symmetry());
            assert(!self.exact_keys_active());
            const eid = self.fps.get(ps.fp).?;
            try self.add_edge_from_worker(sid, eid, ps.ai, w, 0);
            return;
        }
        const cand = w.staged_rows.items[ps.row_start..][0..self.n];
        const prev_spills: u64 = if (self.disk_fp) |*dfp| dfp.spill_count else 0;
        const existing = if (self.exact_keys_active())
            try self.find_existing_exact_worker(w, cand, ps)
        else
            try self.put_fp(ps.fp, self.count(), spilled_mid_batch.*);
        if (self.disk_fp) |*dfp| {
            if (dfp.spill_count > prev_spills) spilled_mid_batch.* = true;
        }
        var id: u32 = undefined;
        if (existing) |eid| {
            id = eid;
        } else {
            id = try self.store_state_from_worker(w, cand, sid, lvl + 1, ps, bulk_base);
            if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, ps.fp, id);
            fresh.* += 1;
        }
        if (self.record) try self.add_edge_from_worker(sid, id, ps.ai, w, ps.row_start);
    }

    fn find_existing_exact_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
        ps: PendingSucc,
    ) BfsError!?u32 {
        assert(self.exact_keys_active());
        assert(cand.len == self.n);
        var it = self.fps.probe(ps.fp);
        while (it.next()) |stored_id| {
            const matched = (if (self.env.view != null)
                w.env.pool.value_eq(ps.view_val, self.view_keys.items[stored_id])
            else if (self.has_symmetry())
                rows_equal(
                    &w.env.pool,
                    w.staged_rows.items[ps.canon_start..][0..self.n],
                    self.canon_keys.items[@as(usize, stored_id) * self.n ..][0..self.n],
                )
            else
                rows_equal(&w.env.pool, cand, self.row(stored_id))) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            if (matched) return stored_id;
        }
        return null;
    }

    fn store_state_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
        parent: u32,
        lvl: u32,
        ps: PendingSucc,
        bulk_base: ?u32,
    ) disk_store.StoreError!u32 {
        const id = self.count();
        assert(cand.len == self.n);
        assert(parent < id);
        const save_acc = self.can_delta_fp();
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, 1);
        if (self.perms.items.len > 0) try self.state_perm.ensureUnusedCapacity(self.gpa, 1);
        if (self.exact_keys_active()) try self.store_exact_key_from_worker(w, ps);
        if (self.frontier) |*front| {
            const eb = bulk_base.?;
            if (self.trace_log == null) {
                try self.step.ensureUnusedCapacity(self.gpa, 1);
                if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
            }
            if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
            try front.next_rows.ensureUnusedCapacity(self.gpa, cand.len);
            for (cand) |vid| {
                front.next_rows.appendAssumeCapacity(
                    if (value.ValuePool.is_scratch(vid)) vid + eb else vid,
                );
            }
            if (save_acc) front.next_accs.appendAssumeCapacity(ps.acc);
        } else {
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.store_permanent_row_from_worker(w, cand);
            self.level.appendAssumeCapacity(lvl);
            self.act.appendAssumeCapacity(ps.ai);
            if (save_acc) self.state_accs.appendAssumeCapacity(ps.acc);
        }
        try self.append_trace_rec(parent, ps.ordinal, ps.ai);
        if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(ps.best_perm);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn store_exact_key_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        ps: PendingSucc,
    ) BfsError!void {
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            try self.view_keys.ensureUnusedCapacity(self.gpa, 1);
            const pv = self.env.pool.promote_from(
                &w.env.pool,
                ps.view_val,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            self.view_keys.appendAssumeCapacity(pv);
            return;
        }
        if (self.has_symmetry()) {
            const canon = w.staged_rows.items[ps.canon_start..][0..self.n];
            try self.canon_keys.ensureUnusedCapacity(self.gpa, self.n);
            for (canon) |v| {
                const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                self.canon_keys.appendAssumeCapacity(pv);
            }
        }
    }

    fn store_permanent_row_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
    ) BfsError!void {
        assert(cand.len == self.n);
        const before = self.states.items.len;
        errdefer self.states.shrinkRetainingCapacity(before);
        try self.states.ensureUnusedCapacity(self.gpa, cand.len);
        for (cand) |v| {
            const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            self.states.appendAssumeCapacity(pv);
        }
    }

    fn append_edge_meta(self: *Checker, from: u32, to: u32, ai: i32) BfsError!bool {
        assert(from < self.count());
        assert(to < self.count());
        if (self.opts.capture_graph_max > 0 and self.opts.dump_path == null and
            self.env.live_props.items.len == 0 and self.count() > self.opts.capture_graph_max)
        {
            if (self.edge_to.items.len > 0) {
                self.edge_to.clearAndFree(self.gpa);
                self.edge_act.clearAndFree(self.gpa);
                self.edge_deg.clearAndFree(self.gpa);
                self.edge_raw_rows.clearAndFree(self.gpa);
            }
            return false;
        }
        if (from != self.last_edge_from) {
            assert(self.last_edge_from == no_parent or from > self.last_edge_from);
            self.last_edge_from = from;
            self.last_edge_start = self.edge_to.items.len;
        }
        if (!self.has_symmetry() and !self.opts.wants_exact_graph()) {
            const existing = self.edge_to.items[self.last_edge_start..];
            if (existing.len <= 64) {
                for (existing) |prev_to| {
                    if (prev_to == to) return false;
                }
            }
        }
        if (from >= self.edge_deg.items.len) {
            try self.edge_deg.appendNTimes(self.gpa, 0, from + 1 - self.edge_deg.items.len);
        }
        try self.edge_to.append(self.gpa, to);
        try self.edge_act.append(self.gpa, ai);
        self.edge_deg.items[from] += 1;
        return true;
    }

    fn add_edge_from_worker(
        self: *Checker,
        from: u32,
        to: u32,
        ai: i32,
        w: *GeneralWorker,
        row_start: u32,
    ) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        if (!try self.append_edge_meta(from, to, ai)) return;
        if (self.has_symmetry()) {
            const raw_t = w.staged_rows.items[row_start..][0..self.n];
            for (raw_t) |v| {
                const kept = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                try self.edge_raw_rows.append(self.gpa, kept);
            }
        }
    }

    fn maybe_periodic_live(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.live_interval_ms >= 5_000);
        const h = self.hooks orelse return null;
        const cb = h.periodic_live_fn orelse return null;
        const hit_distinct = self.count() >= self.next_live_check;
        const hit_gen = self.count() >= 1024 and self.generated >= self.next_live_gen;
        if (!hit_distinct and !hit_gen) return null;
        const gate_time = h.on_step_fn == null and !(comptime disk_store.is_wasm) and
            self.env.ctx.io != null;
        if (gate_time) {
            const now = self.now_ms();
            if (now >= self.last_live_ms and now - self.last_live_ms < self.live_interval_ms) {
                return null;
            }
        }
        if (hit_distinct) {
            self.next_live_check = @max(self.next_live_check * 4, @as(u64, self.count()) * 2);
        }
        if (hit_gen) {
            self.next_live_gen = @max(self.next_live_gen * 4, self.generated * 2);
        }
        var graph = types.CsrGraph.init_empty();
        defer graph.deinit(self.gpa);
        try self.build_graph(&graph);
        var res: types.CheckResult = .{
            .status = .ok,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = self.count() - @min(self.head, self.count()),
            .completed_expands = self.outdeg_count,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
        };
        errdefer res.deinit(self.gpa);
        const tripped = if (self.packed_active) blk: {
            const pcb = h.periodic_live_packed_fn orelse break :blk false;
            const pg: PackedGraph = .{
                .schema = self.packed_schema,
                .leaves = self.packed_leaves,
                .store = self.packed_all,
            };
            break :blk try pcb(h.ctx, &graph, &pg, &res);
        } else try cb(h.ctx, &graph, self.states.items, &res);
        if (tripped) {
            return .{ .status = res.status, .periodic_result = res };
        }
        res.deinit(self.gpa);
        if (gate_time) {
            self.last_live_ms = self.now_ms();
            self.live_interval_ms = @min(self.live_interval_ms * 2, 30_000);
        }
        return null;
    }

    fn finish_ok(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        if (self.env.possible.items.len > 0) try self.publish_possible();
        if (self.env.live_props.items.len == 0) {
            if (try self.check_postconditions()) |f| return f;
        }
        for (self.env.possible.items, self.possible_hits.items) |p, hits| {
            if (hits > 0) continue;
            const msg = try std.fmt.allocPrint(
                self.gpa,
                "The _POSSIBLE predicate {s} was never satisfied.",
                .{self.env.name_text(p.name)},
            );
            return .{ .status = .assumption, .message = msg };
        }
        return .{ .status = .ok };
    }

    fn publish_possible(self: *Checker) BfsError!void {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        assert(self.env.possible.items.len > 0);
        const env = self.env;
        const p = &env.pool;
        var names: std.ArrayList(intern.StrId) = .empty;
        defer names.deinit(self.gpa);
        var vals: std.ArrayList(ValueId) = .empty;
        defer vals.deinit(self.gpa);
        for (env.possible.items, self.possible_hits.items) |pred, hits| {
            try names.append(self.gpa, pred.name);
            const iv = p.mk_int(@intCast(@min(hits, std.math.maxInt(i64)))) catch {
                return error.OutOfMemory;
            };
            try vals.append(self.gpa, iv);
        }
        const rec = p.mk_record(names.items, vals.items) catch return error.OutOfMemory;
        const kept = p.promote(rec) catch return error.OutOfMemory;
        const key = p.mk_str_text("s:_possible") catch return error.OutOfMemory;
        const kept_key = p.promote(key) catch return error.OutOfMemory;
        const ctx = &env.ctx;
        for (ctx.reg_keys.items, 0..) |rk, i| {
            if (rk == kept_key) {
                ctx.reg_vals.items[i] = kept;
                return;
            }
        }
        try ctx.reg_keys.append(ctx.gpa, kept_key);
        try ctx.reg_vals.append(ctx.gpa, kept);
    }

    fn check_postconditions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.env.postconditions.items.len < std.math.maxInt(u32));
        const r = try simulate.check_postconditions(self.gpa, self.env) orelse return null;
        return .{ .status = r.status, .message = r.message };
    }

    fn check_possible(
        self: *Checker,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        sid: u32,
        ai: i32,
    ) BfsError!?Failure {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        const env = self.env;
        if (env.possible.items.len == 0) return null;
        for (env.possible.items, env.possible_is_action.items, 0..) |p, is_act, i| {
            if (is_act and nxt == null) continue;
            const ok = if (is_act)
                env.eval_pred(p, cur, nxt)
            else
                env.eval_pred(p, nxt orelse cur, null);
            const hit = ok catch |err| {
                const target = nxt orelse cur;
                return try self.spec_eval_failure(err, "", sid, target, ai);
            };
            if (hit) self.possible_hits.items[i] += 1;
        }
        return null;
    }

    fn assumptions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const r = self.env.check_assumptions() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        const fa = r orelse return null;
        var at: std.ArrayList(u8) = .empty;
        defer at.deinit(self.gpa);
        try self.location_text(fa.node, &at);
        if (fa.errored) {
            const prefix = try std.fmt.allocPrint(
                self.gpa,
                "Evaluating assumption {s} failed.\n",
                .{at.items},
            );
            defer self.gpa.free(prefix);
            var f = try self.eval_failure(error.EvalFailed, prefix, no_parent, null, -1);
            if (f.status == .runtime_error) f.status = .assumption;
            return f;
        }
        assert(!fa.errored);
        const msg = try std.fmt.allocPrint(self.gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }

    fn spec_eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        var f = try self.eval_failure(err, prefix, trace_to, extra, extra_act);
        if (f.status == .runtime_error) {
            const txt = self.env.error_text();
            const keep_255 = std.mem.startsWith(u8, txt, "Stack overflow") or
                std.mem.startsWith(u8, txt, "Attempted to compare the differently-typed model ") or
                std.mem.startsWith(u8, txt, "current state is not a legal state");
            if (!keep_255) {
                f.eval_code = types.eval_code_spec;
            }
        }
        return f;
    }

    /// A failure for an evaluation error (TLC's Assert reports as an assertion failure).
    fn eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const env = self.env;
        var msg: std.ArrayList(u8) = .empty;
        errdefer msg.deinit(self.gpa);
        try msg.appendSlice(self.gpa, prefix);
        try msg.appendSlice(self.gpa, env.error_text());
        if (env.err_node != intern.invalid_id) {
            try msg.appendSlice(self.gpa, "\n(evaluating the expression at ");
            try self.location_text(env.err_node, &msg);
            try msg.append(self.gpa, ')');
        }
        const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .runtime_error;
        assert(msg.items.len >= prefix.len);
        return .{
            .status = status,
            .message = try msg.toOwnedSlice(self.gpa),
            .trace_to = trace_to,
            .extra_row = extra,
            .extra_act = extra_act,
        };
    }

    /// TLC's EC 2111 for an invariant whose evaluation failed on state `at.t`: exit 76, or 75
    /// (with the nested expressions) when the state is outside the model.
    fn invariant_failure(
        self: *Checker,
        err: value.Error,
        p: Pred,
        at: Succ,
        in_model: bool,
    ) BfsError!Failure {
        assert(p.node != invalid);
        assert(at.t.len == self.n);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const prefix = try std.fmt.allocPrint(
            self.gpa,
            "Evaluating invariant {s} failed.\n",
            .{self.env.name_text(p.name)},
        );
        defer self.gpa.free(prefix);
        var f = try self.eval_failure(err, prefix, at.sid, at.t, at.ai);
        if (f.status != .runtime_error) return f;
        f.eval_code = types.eval_code_invariant;
        const err_txt = self.env.error_text();
        const is_cmp_or_eq = std.mem.startsWith(u8, err_txt, "Attempted to compare ") or
            std.mem.startsWith(u8, err_txt, "Attempted to check equality of ");
        const is_override = std.mem.startsWith(
            u8,
            err_txt,
            "Attempted to apply the operator overridden ",
        );
        f.eval_nested = !in_model or (at.sid == no_parent and !is_override) or is_cmp_or_eq;
        // A successor in the model was stored but is not on the queue yet.
        f.queue_adjust = @intFromBool(in_model and at.ai >= 0);
        return f;
    }

    pub fn initial(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        self.rows.clearRetainingCapacity();
        if (self.seed_rows) |sr| {
            assert(sr.len % @max(self.n, 1) == 0);
            try self.rows.appendSlice(self.gpa, sr);
        } else {
            self.env.eval_init(&self.rows) catch |err| {
                var f = try self.spec_eval_failure(err, "", no_parent, null, -1);
                if (f.status == .runtime_error and
                    std.mem.startsWith(u8, self.env.error_text(), "Stack overflow"))
                {
                    f.eval_code = types.eval_code_spec;
                }
                return f;
            };
        }
        const n = self.n;
        assert(self.rows.items.len % @max(n, 1) == 0);
        const total = if (n == 0) 0 else self.rows.items.len / n;
        var k: usize = 0;
        while (k < total) : (k += 1) {
            if (self.env.ctx.stop_requested) break;
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.init_generated += 1;
            if (self.depth == 0) self.depth = 1;
            self.sync_stats(1);
            if (try self.initial_one(r)) |f| return f;
        }
        self.perm_memo.clear();
        self.env.reset_scratch();
        return null;
    }

    fn initial_one(self: *Checker, r: []const ValueId) BfsError!?Failure {
        assert(r.len <= std.math.maxInt(u32));
        assert(self.metadata_valid());
        const env = self.env;
        var unseen = true;
        var id: u32 = no_parent;
        var in_model = self.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            r,
            null,
            null,
        ) catch |err| return try self.spec_eval_failure(err, "", no_parent, r, -1);
        if (in_model and env.loaded_trace_len > 0) {
            in_model = env.loaded_trace_matches(1, r) catch |err| {
                return try self.spec_eval_failure(err, "", no_parent, r, -1);
            };
        }
        if (in_model) {
            const key = self.fingerprint_full(r, 0) catch |err| {
                return try self.spec_eval_failure(err, "", no_parent, r, -1);
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(r, key) catch |err| {
                    return try self.spec_eval_failure(err, "", no_parent, r, -1);
                }
            else
                self.put_fp(key.fp, self.count(), true) catch |err| {
                    return try self.store_failure("Disk fingerprint store failed", err);
                };
            if (existing) |eid| {
                unseen = false;
                id = eid;
            } else {
                id = self.store_state(r, no_parent, 1, -1, 0, key) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        no_parent,
                        r,
                        -1,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                if (self.record) try self.inits.append(self.gpa, id);
            }
            if (try self.check_possible(r, null, no_parent, -1)) |f| return f;
        }
        if (!unseen) return null;
        return self.initial_checks(id, r);
    }

    fn initial_checks(self: *Checker, id: u32, r: []const ValueId) BfsError!?Failure {
        assert(r.len == self.n);
        assert(self.metadata_valid());
        const env = self.env;
        self.sync_stats(1);
        if (self.hooks) |h| {
            if (h.on_init_fn) |cb| {
                if (try cb(h.ctx, id, r, self.states.items, self.n)) |hit| {
                    return try self.temporal_hit_failure(hit, r, -1, true);
                }
            }
        }
        var which: usize = 0;
        const bad = self.first_false_compiled(
            env.invariants.items,
            env.compiled.invariants,
            r,
            null,
            &which,
            null,
            null,
        ) catch |err| {
            const p = env.invariants.items[which];
            const at: Succ = .{ .sid = no_parent, .lvl = 1, .s = r, .t = r, .ai = -1 };
            return try self.invariant_failure(err, p, at, true);
        };
        if (bad and !self.opts.continue_on_error) {
            var f = try self.violation(.invariant, env.invariants.items[which], id, r, -1, 0);
            f.initial_violation = true;
            f.violated_inv_idx = @intCast(which);
            return f;
        }
        const bad_p = self.first_false(env.implied_inits.items, r, null, &which) catch |err| {
            return try self.spec_eval_failure(
                err,
                "Evaluating a property failed.\n",
                no_parent,
                r,
                -1,
            );
        };
        if (bad_p and !self.opts.continue_on_error) {
            var f = try self.violation(.property, env.implied_inits.items[which], id, r, -1, 0);
            f.initial_violation = true;
            return f;
        }
        return null;
    }

    fn temporal_hit_failure(
        self: *Checker,
        hit: TemporalHit,
        extra_row: []const ValueId,
        extra_act: i32,
        is_init: bool,
    ) BfsError!Failure {
        assert(extra_row.len == self.n);
        switch (hit) {
            .eval_error => |msg| {
                const is_undef = std.mem.indexOf(
                    u8,
                    msg,
                    "is either undefined or not an operator.",
                ) != null;
                return .{
                    .status = if (is_undef) .config_error else .runtime_error,
                    .message = msg,
                    .eval_code = if (is_undef) 0 else types.eval_code_spec,
                };
            },
            .violated => |v| {
                defer self.gpa.free(v.states);
                defer self.gpa.free(v.actions);
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(self.gpa);
                for (v.states, v.actions, 0..) |st, act, i| {
                    const cur = if (st == no_parent) extra_row else self.row(st);
                    const nxt: ?[]const ValueId = if (i + 1 < v.states.len) blk: {
                        const ns = v.states[i + 1];
                        break :blk if (ns == no_parent) extra_row else self.row(ns);
                    } else null;
                    const step_act = if (st == no_parent) extra_act else act;
                    const prev: ?[]const ValueId = if (self.opts.diff_trace and i > 0) blk: {
                        const ps = v.states[i - 1];
                        break :blk if (ps == no_parent) extra_row else self.row(ps);
                    } else null;
                    try self.trace_state(&out, i + 1, step_act, cur, nxt, prev);
                }
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Temporal property {s} was violated.",
                    .{v.prop_name},
                );
                errdefer self.gpa.free(msg);
                const trace = try out.toOwnedSlice(self.gpa);
                return .{
                    .status = .invariant,
                    .name = v.prop_name,
                    .message = msg,
                    .initial_violation = is_init and v.states.len == 1,
                    .safety_temporal = true,
                    .custom_trace = trace,
                };
            },
        }
    }

    pub fn violation(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        id: u32,
        r: []const ValueId,
        act: i32,
        adjust: u64,
    ) BfsError!Failure {
        assert(p.node != invalid);
        const name = try self.gpa.dupe(u8, self.env.name_text(p.name));
        errdefer self.gpa.free(name);
        const what: []const u8 = switch (status) {
            .invariant => "Invariant",
            .action_property => "Action property",
            else => "Property",
        };
        const msg = try std.fmt.allocPrint(self.gpa, "{s} {s} is violated.", .{ what, name });
        assert(msg.len > 0);
        if (id != no_parent) return .{
            .status = status,
            .name = name,
            .message = msg,
            .trace_to = id,
            .queue_adjust = adjust,
        };
        return .{
            .status = status,
            .name = name,
            .message = msg,
            .extra_row = r,
            .extra_act = act,
            .queue_adjust = adjust,
        };
    }

    /// Generates and checks the successors of state `sid` (at level `lvl`).
    inline fn prepare_expand_cur(self: *Checker, sid: u32) BfsError![]const ValueId {
        const cur = self.row(sid);
        if (self.frontier != null) return cur;
        try self.expand_row.resize(self.gpa, self.n);
        @memcpy(self.expand_row.items, cur);
        return self.expand_row.items;
    }

    inline fn commit_unpacked_succs(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur: []const ValueId,
        comptime use_por_ords: bool,
    ) BfsError!?Failure {
        const n = self.n;
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            const ord: u32 = if (use_por_ords) self.por_ords.items[k] else @intCast(k);
            if (try self.successor(x, ord, &fresh)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    fn expand(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(sid < self.count());
        assert(sid < level_end);
        assert(level_end <= self.count());
        if (self.por_plan.active()) return self.expand_por(sid, lvl, level_end);
        const n = self.n;
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        const cur = try self.prepare_expand_cur(sid);
        var deferred_err: ?Failure = null;
        errdefer if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
        self.expand_actions(cur) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            deferred_err = try self.spec_eval_failure(err, "", sid, null, -1);
        };
        if (deferred_err != null and self.opts.continue_on_error) return deferred_err.?;
        self.generated += self.env.cdot_extra_generated;
        self.skip_step_hooks = deferred_err != null;
        defer self.skip_step_hooks = false;
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            const step: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor(step, @intCast(k), &fresh)) |f| {
                if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
                return f;
            }
        }
        if (deferred_err) |df| return df;
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    const PorC3Result = union(enum) { pass, fail_c3, failure: Failure };

    fn check_por_c3(
        self: *Checker,
        sid: u32,
        lvl: u32,
        level_end: u32,
        cur: []const ValueId,
    ) BfsError!PorC3Result {
        assert(self.por_plan.active());
        assert(self.acts.items.len > 0);
        const n = self.n;
        self.por_keys.clearRetainingCapacity();
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            const key = self.fingerprint_succ(x) catch |err| {
                return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(t, key) catch |err| {
                    return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
                }
            else
                self.fps.get(key.fp);
            if (existing != null and existing.? < level_end) return .fail_c3;
            try self.por_keys.append(self.gpa, key);
        }
        return .pass;
    }

    fn commit_por_ample(
        self: *Checker,
        sid: u32,
        lvl: u32,
        level_end: u32,
        cur: []const ValueId,
    ) BfsError!?Failure {
        assert(self.por_plan.active());
        assert(self.por_keys.items.len == self.acts.items.len);
        const n = self.n;
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const key = self.por_keys.items[k];
            self.generated += 1;
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(t, key) catch |err| {
                    return try self.spec_eval_failure(err, "", sid, t, ai);
                }
            else
                try self.fps.put(self.gpa, key.fp, self.count());
            var unseen = true;
            var id: u32 = no_parent;
            if (existing) |eid| {
                assert(eid >= level_end);
                unseen = false;
                id = eid;
            } else {
                const ord = self.por_ords.items[k];
                id = self.store_state(t, sid, lvl + 1, ai, ord, key) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        sid,
                        t,
                        ai,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                fresh += 1;
            }
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor_checks(x, id, true, unseen)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    fn expand_por(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(self.por_plan.active());
        assert(sid < level_end);
        assert(level_end <= self.count());
        const n = self.n;
        const cur = try self.prepare_expand_cur(sid);
        for (self.por_plan.ample_order) |comp_idx| {
            self.rows.clearRetainingCapacity();
            self.acts.clearRetainingCapacity();
            self.por_ords.clearRetainingCapacity();
            for (self.por_plan.component_actions(comp_idx)) |ai| {
                self.expand_one_action(ai, cur, true) catch |err| {
                    return try self.spec_eval_failure(err, "", sid, null, -1);
                };
            }
            if (self.acts.items.len == 0) continue;
            switch (try self.check_por_c3(sid, lvl, level_end, cur)) {
                .pass => {
                    self.por_ample_commits += 1;
                    return self.commit_por_ample(sid, lvl, level_end, cur);
                },
                .fail_c3 => {},
                .failure => |f| return f,
            }
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        for (self.env.actions.items, 0..) |_, ai| {
            self.expand_one_action(@intCast(ai), cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
        }
        _ = n;
        return self.commit_unpacked_succs(sid, lvl, cur, true);
    }

    /// One generated successor `t` (by action `ai`) of state `sid` (`s`, at level `lvl`).
    const Succ = struct {
        sid: u32,
        lvl: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    };

    fn successor_constraints(self: *Checker, x: Succ) value.Error!bool {
        assert(x.sid < self.count());
        assert(x.lvl >= 1);
        const env = self.env;
        self.sync_stats(x.lvl + 1);
        var ok = try self.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            x.t,
            null,
            x.s,
        );
        if (ok and env.loaded_trace_len > 0) {
            ok = try env.loaded_trace_matches(x.lvl + 1, x.t);
        }
        self.sync_stats(x.lvl);
        if (ok) ok = try self.all_hold_compiled(
            env.action_constraints.items,
            env.compiled.action_constraints,
            x.s,
            x.t,
            null,
        );
        self.sync_stats(x.lvl + 1);
        return ok;
    }

    pub fn successor(
        self: *Checker,
        x: Succ,
        ordinal: u32,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(x.lvl >= 1);
        const in_model = self.successor_constraints(x) catch |err| {
            return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
        };
        var unseen = true;
        var id: u32 = no_parent;
        if (in_model) {
            const key = self.fingerprint_succ(x) catch |err| {
                return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(x.t, key) catch |err| {
                    return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
                }
            else
                self.put_fp(key.fp, self.count(), true) catch |err| {
                    return try self.store_failure("Disk fingerprint store failed", err);
                };
            if (existing) |eid| {
                unseen = false;
                id = eid;
            } else {
                const stored = self.store_state(x.t, x.sid, x.lvl + 1, x.ai, ordinal, key);
                id = stored catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        x.sid,
                        x.t,
                        x.ai,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                fresh.* += 1;
            }
            if (self.record) try self.add_edge(x.sid, id, x.ai, x.t);
            self.sync_stats(x.lvl + 1);
            if (try self.check_possible(x.s, x.t, x.sid, x.ai)) |f| return f;
        }
        return self.successor_checks(x, id, in_model, unseen);
    }

    /// Invariants on a successor not seen before (also outside the constraint), then the
    /// action properties on the step, then on-the-fly safety temporal monitors.
    fn successor_checks(
        self: *Checker,
        x: Succ,
        id: u32,
        in_model: bool,
        unseen: bool,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        const env = self.env;
        var which: usize = 0;
        if (unseen) {
            self.sync_stats(x.lvl + 1);
            const pins_act: ?general_ir.CompiledAction = if (!self.opts.continue_on_error and
                x.ai >= 0 and @as(usize, @intCast(x.ai)) < env.compiled.actions.len)
                env.compiled.actions[@intCast(x.ai)]
            else
                null;
            const bad = self.first_false_compiled(
                env.invariants.items,
                env.compiled.invariants,
                x.t,
                null,
                &which,
                x.s,
                pins_act,
            ) catch |err| {
                const p = env.invariants.items[which];
                return try self.invariant_failure(err, p, x, in_model);
            };
            if (bad and !self.opts.continue_on_error) {
                const p = env.invariants.items[which];
                var f = try self.violation_at(.invariant, p, x.sid, id, x.t, x.ai, in_model);
                f.violated_inv_idx = @intCast(which);
                return f;
            }
        }
        self.sync_stats(x.lvl);
        const bad = self.first_false_compiled(
            env.implied_actions.items,
            env.compiled.implied_actions,
            x.s,
            x.t,
            &which,
            null,
            null,
        ) catch |err| {
            const what = "Evaluating an action property failed.\n";
            return try self.spec_eval_failure(err, what, x.sid, x.t, x.ai);
        };
        if (bad and !self.opts.continue_on_error) {
            const p = env.implied_actions.items[which];
            return try self.violation_at(
                .action_property,
                p,
                x.sid,
                id,
                x.t,
                x.ai,
                in_model and unseen,
            );
        }
        return self.check_step_hooks(x, id);
    }

    fn check_step_hooks(self: *Checker, x: Succ, id: u32) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        if (self.skip_step_hooks) return null;
        const h = self.hooks orelse return null;
        const cb = h.on_step_fn orelse return null;
        if (try cb(h.ctx, x.sid, id, x.t, x.ai, self.states.items, self.n)) |hit| {
            if (!self.opts.continue_on_error) {
                return try self.temporal_hit_failure(hit, x.t, x.ai, false);
            }
            switch (hit) {
                .violated => |v| {
                    self.gpa.free(v.prop_name);
                    self.gpa.free(v.states);
                    self.gpa.free(v.actions);
                },
                .eval_error => |m| self.gpa.free(m),
            }
        }
        return null;
    }

    /// A violation found on successor `t` of `sid`: the trace ends with `t`.
    fn violation_at(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        sid: u32,
        id: u32,
        t: []const ValueId,
        ai: i32,
        adjust: bool,
    ) BfsError!Failure {
        var f = try self.violation(status, p, no_parent, t, ai, @intFromBool(adjust));
        f.trace_to = sid;
        f.extra_row = t;
        f.extra_act = ai;
        assert(f.extra_row != null);
        assert(id == no_parent or id < self.count());
        return f;
    }

    fn add_edge(self: *Checker, from: u32, to: u32, ai: i32, raw_t: []const ValueId) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        if (!try self.append_edge_meta(from, to, ai)) return;
        if (self.has_symmetry()) {
            assert(raw_t.len == self.n);
            const allow_lazy = self.env.view != null;
            for (raw_t) |v| {
                const kept = (if (allow_lazy)
                    self.env.pool.promote_keep_lazy(v)
                else
                    self.env.pool.promote(v)) catch return error.OutOfMemory;
                try self.edge_raw_rows.append(self.gpa, kept);
            }
        }
    }

    // ---------------------------------------------------------------- results

    fn record_outdegree(self: *Checker, fresh: u32) BfsError!void {
        assert(self.outdeg_count < self.head);
        assert(fresh <= self.count());
        const out = &self.outdeg;
        try tally_outdegree(self.gpa, out, &self.outdeg_count, &self.outdeg_sum, fresh);
    }

    pub fn outdegree(self: *const Checker) types.OutdegreeStats {
        assert(self.outdeg_count <= self.head);
        if (self.outdeg_count == 0) return .{};
        const counts = self.outdeg.items;
        assert(counts[counts.len - 1] > 0);
        const expanded: u64 = self.outdeg_count;
        const rank = (expanded * 95 + 99) / 100;
        var min: ?u32 = null;
        var scanned: u64 = 0;
        for (counts, 0..) |frequency, degree| {
            if (frequency == 0) continue;
            if (min == null) min = @intCast(degree);
            scanned += frequency;
            if (scanned >= rank) return .{
                .min = min.?,
                .avg = @intCast((self.outdeg_sum * 2 + expanded) / (2 * expanded)),
                .p95 = @intCast(degree),
                .max = @intCast(counts.len - 1),
            };
        }
        unreachable;
    }

    pub fn result(self: *Checker, f: Failure) BfsError!types.CheckResult {
        assert(self.metadata_valid());
        if (f.periodic_result) |pr| return pr;
        const queue: u64 = self.count() - @min(self.head, self.count());
        var r: types.CheckResult = .{
            .status = f.status,
            .violated_name = f.name,
            .message = f.message,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = queue -| f.queue_adjust,
            .completed_expands = self.outdeg_count,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
            .eval_code = f.eval_code,
            .eval_nested = f.eval_nested,
            .initial_violation = f.initial_violation,
            .safety_temporal = f.safety_temporal,
            .trace_text = f.custom_trace,
            .por_active = self.por_plan.active(),
            .por_fallback_reason = if (!self.por_plan.active() and self.opts.por)
                self.por_plan.fallback_reason
            else
                null,
            .por_components = if (self.por_plan.active())
                @intCast(self.por_plan.components.len)
            else
                0,
            .por_invisible = if (self.por_plan.active())
                @intCast(self.por_plan.ample_order.len)
            else
                0,
            .por_ample_commits = self.por_ample_commits,
            .perf = self.collect_perf_stats(),
        };
        errdefer r.deinit(self.gpa);
        if (r.trace_text == null and (f.trace_to != no_parent or f.extra_row != null)) {
            r.trace_text = self.trace_text(f) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                if (r.violated_name) |s| self.gpa.free(s);
                if (r.message) |s| self.gpa.free(s);
                r.violated_name = null;
                r.status = .runtime_error;
                r.message = try std.fmt.allocPrint(
                    self.gpa,
                    "Disk trace read failed: {s}.",
                    .{@errorName(err)},
                );
                return r;
            };
        }
        assert(r.distinct == self.count());
        return r;
    }

    fn collect_perf_stats(self: *const Checker) types.PerfStats {
        assert(self.metadata_valid());
        const sum = self.env.compiled.perf_summary();
        const packed_jit = self.packed_code.jit.buf.code_ptr != null or sum.packed_jit_active;
        var fallbacks = self.eval_fallbacks;
        var steps = self.vm.interp_steps;
        if (self.worker_pool) |pool| {
            for (pool.workers) |*w| {
                fallbacks += w.eval_fallbacks;
                steps += w.vm.interp_steps;
            }
        }
        const sym_mode: types.DirectSymMode = if (self.direct_sym.active())
            (if (self.direct_sym.small_m > 0) .direct_small else .direct_general)
        else if (self.perms.items.len > 0)
            .perm_list
        else
            .none;
        const has_vm = sum.ir_actions_compiled > 0 or sum.ir_preds_compiled > 0 or
            sum.ir_guards_compiled > 0 or sum.ir_view_compiled;
        const subtier: types.SubTier = if (self.packed_active and packed_jit)
            .general_packed_jit
        else if (self.packed_active)
            .general_packed_vm
        else if (has_vm)
            .general_unpacked_vm
        else
            .general_ast;
        const dense_bytes = @as(u64, self.dense_bits.len) * @sizeOf(u64) +
            @as(u64, self.dense_flat_table.len) * @sizeOf(u32);
        const table_bytes = self.fps.allocated_bytes() + self.fast_fps.allocated_bytes() +
            dense_bytes;
        assert(sum.ir_actions_compiled <= sum.ir_actions_total);
        return .{
            .subtier = subtier,
            .ir_actions_compiled = sum.ir_actions_compiled,
            .ir_actions_total = sum.ir_actions_total,
            .ir_guards_compiled = sum.ir_guards_compiled,
            .ir_preds_compiled = sum.ir_preds_compiled,
            .ir_preds_total = sum.ir_preds_total,
            .ir_view_compiled = sum.ir_view_compiled,
            .packed_jit_active = packed_jit,
            .parallel_safe = sum.parallel_safe,
            .direct_sym_mode = sym_mode,
            .eval_fallbacks = fallbacks,
            .vm_interp_steps = steps,
            .table_grows = self.fps.table_grows + self.fast_fps.table_grows,
            .peak_table_bytes = table_bytes,
        };
    }

    const TraceStep = struct {
        sid: u32,
        ordinal: u32,
        step_act: u16,
    };

    pub fn trace_text(self: *Checker, f: Failure) disk_store.StoreError![]const u8 {
        assert(self.metadata_valid());
        var steps: std.ArrayList(TraceStep) = .empty;
        defer steps.deinit(self.gpa);
        var i = f.trace_to;
        while (i != no_parent) {
            const rec = try self.get_trace_rec(i);
            try steps.append(self.gpa, .{
                .sid = i,
                .ordinal = rec.ordinal,
                .step_act = rec.step_act,
            });
            i = rec.parent;
        }
        std.mem.reverse(TraceStep, steps.items);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        const total = steps.items.len + @intFromBool(f.extra_row != null);
        assert(steps.items.len <= self.depth);
        if (self.frontier != null and steps.items.len > 0) {
            try self.trace_replay(&out, steps.items, f);
        } else if (self.packed_active and steps.items.len > 0) {
            try self.trace_packed_recorded(&out, steps.items, f);
        } else {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(self.gpa);
            try ids.ensureTotalCapacity(self.gpa, steps.items.len);
            for (steps.items) |st| ids.appendAssumeCapacity(st.sid);
            if (self.por_plan.active() and (f.status == .invariant or f.status == .deadlock)) {
                try self.verify_retained_por_trace(ids.items, f);
            }
            for (ids.items, 0..) |sid, k| {
                const prev_row: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
                    self.row(ids.items[k - 1])
                else
                    null;
                const next_row: ?[]const ValueId = if (k + 1 < ids.items.len)
                    self.row(ids.items[k + 1])
                else
                    f.extra_row;
                try self.trace_state(
                    &out,
                    k + 1,
                    self.act.items[sid],
                    self.row(sid),
                    next_row,
                    prev_row,
                );
            }
            if (f.extra_row) |t| {
                const prev_extra: ?[]const ValueId = if (self.opts.diff_trace and ids.items.len > 0)
                    self.row(ids.items[ids.items.len - 1])
                else
                    null;
                try self.trace_state(&out, total, f.extra_act, t, null, prev_extra);
            }
        }
        assert(total >= 1);
        return out.toOwnedSlice(self.gpa);
    }

    fn trace_packed_recorded(
        self: *Checker,
        out: *std.ArrayList(u8),
        steps: []const TraceStep,
        f: Failure,
    ) BfsError!void {
        assert(self.packed_active);
        assert(self.frontier == null);
        assert(steps.len > 0);
        const total_vals = std.math.mul(usize, steps.len, self.n) catch
            return error.OutOfMemory;
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        try path.ensureTotalCapacity(self.gpa, total_vals);
        var actions: std.ArrayList(i32) = .empty;
        defer actions.deinit(self.gpa);
        try actions.ensureTotalCapacity(self.gpa, steps.len);
        var mat_buf: [packed_row.max_vars]ValueId = undefined;
        var slot_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        for (steps) |st| {
            const row_vals = materialize_row_buf(
                &self.packed_schema,
                &self.packed_leaves,
                null,
                &self.env.pool,
                self.read_packed_row(st.sid, &slot_buf),
                &mat_buf,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            path.appendSliceAssumeCapacity(row_vals);
            actions.appendAssumeCapacity(self.act.items[st.sid]);
        }
        try self.emit_replayed_trace(out, steps.len, path.items, actions.items, f);
    }

    fn verify_retained_por_trace(self: *Checker, ids: []const u32, f: Failure) BfsError!void {
        assert(self.por_plan.active());
        assert(f.status == .invariant or f.status == .deadlock);
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        const total = ids.len + @intFromBool(f.extra_row != null);
        try path.ensureTotalCapacity(self.gpa, total * self.n);
        for (ids) |sid| path.appendSliceAssumeCapacity(self.row(sid));
        if (f.extra_row) |extra| {
            for (extra) |v| {
                const pv = self.env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                path.appendAssumeCapacity(pv);
            }
        }
        try por.verify_counterexample_trace(self.env, path.items, f.status, f.violated_inv_idx);
    }

    fn trace_replay(
        self: *Checker,
        out: *std.ArrayList(u8),
        steps: []const TraceStep,
        f: Failure,
    ) BfsError!void {
        assert(steps[0].sid < self.init_distinct);
        assert(self.frontier != null);
        const env = self.env;
        const extra = f.extra_row;
        const start = @as(usize, steps[0].sid) * self.n;
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        const extra_cnt: usize = @intFromBool(extra != null);
        const total_vals = std.math.mul(usize, steps.len + extra_cnt, self.n) catch
            return error.OutOfMemory;
        try path.ensureTotalCapacity(self.gpa, total_vals);
        path.appendSliceAssumeCapacity(self.states.items[start..][0..self.n]);
        var extra_perm: std.ArrayList(ValueId) = .empty;
        defer extra_perm.deinit(self.gpa);
        const want_verify = self.por_plan.active() and
            (f.status == .invariant or f.status == .deadlock);
        if (want_verify and extra != null) {
            try extra_perm.ensureTotalCapacity(self.gpa, self.n);
            for (extra.?) |v| {
                const pv = env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                extra_perm.appendAssumeCapacity(pv);
            }
        }
        var actions: std.ArrayList(i32) = .empty;
        defer actions.deinit(self.gpa);
        try actions.ensureTotalCapacity(self.gpa, steps.len);
        actions.appendAssumeCapacity(-1);
        // Keep the original expansion alive for a failing successor outside the stored path.
        var bindings: ReplayBindings = .{};
        defer bindings.deinit(self.gpa);
        if (env.alias != null and extra != null) try bindings.save(self.gpa, env);
        var replay_arena: ValueArena = .{};
        std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
        {
            defer {
                env.reset_scratch();
                std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
                bindings.restore(env);
                Frontier.release_arena(&replay_arena, env.gpa);
            }
            env.reset_scratch();
            try self.trace_replay_steps(steps, &path, &actions);
        }
        try self.emit_replayed_trace(out, steps.len, path.items, actions.items, f);
        if (want_verify) {
            path.appendSliceAssumeCapacity(extra_perm.items);
            try por.verify_counterexample_trace(env, path.items, f.status, f.violated_inv_idx);
        }
    }

    fn emit_replayed_trace(
        self: *Checker,
        out: *std.ArrayList(u8),
        step_len: usize,
        path_items: []const ValueId,
        action_items: []const i32,
        f: Failure,
    ) BfsError!void {
        assert(step_len == action_items.len);
        assert(step_len > 0);
        assert(path_items.len >= step_len * self.n);
        for (action_items, 0..) |action, k| {
            const cur = path_items[k * self.n ..][0..self.n];
            const prev: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
                path_items[(k - 1) * self.n ..][0..self.n]
            else
                null;
            const next = if (k + 1 < step_len)
                path_items[(k + 1) * self.n ..][0..self.n]
            else
                f.extra_row;
            try self.trace_state(out, k + 1, action, cur, next, prev);
        }
        if (f.extra_row) |t| {
            const prev_extra: ?[]const ValueId = if (self.opts.diff_trace)
                path_items[(step_len - 1) * self.n ..][0..self.n]
            else
                null;
            try self.trace_state(out, step_len + 1, f.extra_act, t, null, prev_extra);
        }
    }

    inline fn expand_replay_action(
        self: *Checker,
        ai: u32,
        cur: []const ValueId,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
    ) value.Error!void {
        return SharedEval.expand_action_into(self, ai, cur, rows, acts, false);
    }

    fn trace_replay_steps(
        self: *Checker,
        steps: []const TraceStep,
        path: *std.ArrayList(ValueId),
        actions: *std.ArrayList(i32),
    ) BfsError!void {
        assert(steps.len > 0);
        assert(path.items.len == self.n);
        const env = self.env;
        var rows: std.ArrayList(ValueId) = .empty;
        var acts: std.ArrayList(u32) = .empty;
        defer rows.deinit(env.gpa);
        defer acts.deinit(env.gpa);
        for (steps[1..], 0..) |st, k| {
            const cur = path.items[k * self.n ..][0..self.n];
            rows.clearRetainingCapacity();
            acts.clearRetainingCapacity();
            if (self.por_plan.active()) {
                self.expand_replay_action(st.step_act, cur, &rows, &acts) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => @panic("Next failed while replaying a counterexample"),
                };
            } else {
                for (0..env.actions.items.len) |ai| {
                    const idx: u32 = @intCast(ai);
                    self.expand_replay_action(idx, cur, &rows, &acts) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => @panic("Next failed while replaying a counterexample"),
                    };
                }
            }
            const ordinal = st.ordinal;
            if (ordinal >= acts.items.len) @panic("Missing successor while replaying a trace");
            const next = rows.items[@as(usize, ordinal) * self.n ..][0..self.n];
            for (next) |v| path.appendAssumeCapacity(env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => @panic("Could not store a replayed counterexample state"),
            });
            actions.appendAssumeCapacity(@intCast(acts.items[ordinal]));
            env.reset_scratch();
        }
    }

    fn trace_state(
        self: *Checker,
        out: *std.ArrayList(u8),
        num: usize,
        act: i32,
        r: []const ValueId,
        nxt: ?[]const ValueId,
        prev: ?[]const ValueId,
    ) BfsError!void {
        assert(num >= 1);
        assert(r.len == self.n);
        const env = self.env;
        if (num == 1) env.ce_clear();
        try env.ce_push(act, r);
        if (num > 1) try out.append(self.gpa, '\n');
        try out.print(self.gpa, "State {d}: ", .{num});
        if (act < 0) {
            try out.appendSlice(self.gpa, "<Initial predicate>\n");
        } else {
            const a = env.actions.items[@intCast(act)];
            try out.print(self.gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
            try self.location_text(a.node, out);
            try out.appendSlice(self.gpa, ">\n");
        }
        if (env.alias) |al| {
            if (self.alias_text(out, al, r, nxt)) {
                return;
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
        }
        if (prev) |pr| return self.trace_diff_vars(out, r, pr);
        for (env.vars.items, 0..) |v, k| {
            try self.emit_trace_var_line(out, v, r[k], self.n > 1);
        }
        assert(out.items.len > 0);
    }

    inline fn emit_trace_var_line(
        self: *Checker,
        out: *std.ArrayList(u8),
        v: intern.StrId,
        val: ValueId,
        conj: bool,
    ) BfsError!void {
        if (conj) try out.appendSlice(self.gpa, "/\\ ");
        try out.print(self.gpa, "{s} = ", .{self.env.name_text(v)});
        try self.format_trace_value(val, out);
        try out.append(self.gpa, '\n');
    }

    fn trace_diff_vars(
        self: *Checker,
        out: *std.ArrayList(u8),
        r: []const ValueId,
        pr: []const ValueId,
    ) BfsError!void {
        assert(r.len == self.n);
        assert(pr.len == self.n);
        var changed: usize = 0;
        for (r, pr) |rv, pv| {
            if (rv != pv and !(self.env.pool.value_eq(rv, pv) catch |e|
                if (e == error.OutOfMemory) return error.OutOfMemory else false)) changed += 1;
        }
        if (changed == 0) {
            try out.appendSlice(self.gpa, "(unchanged)\n");
            return;
        }
        for (self.env.vars.items, 0..) |v, k| {
            if (r[k] == pr[k] or (self.env.pool.value_eq(r[k], pr[k]) catch |e|
                if (e == error.OutOfMemory) return error.OutOfMemory else false)) continue;
            try self.emit_trace_var_line(out, v, r[k], changed > 1);
        }
        assert(out.items.len > 0);
    }

    fn location_text(self: *Checker, node: ast.NodeId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(env.frozen);
        assert(env.store.locs.items.len == env.store.nodes.items.len);
        if (node == invalid or node >= env.store.locs.items.len) return;
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.loc_text(node, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.loc_text(node, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    fn format_trace_value(self: *Checker, id: ValueId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(id != none);
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.pool.format_value(id, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.pool.format_value(id, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    /// With an ALIAS, a trace state prints the fields of the alias record instead.
    fn alias_text(
        self: *Checker,
        out: *std.ArrayList(u8),
        al: Pred,
        r: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!void {
        assert(r.len == self.n);
        const env = self.env;
        const rec = try env.eval_value(al, r, nxt orelse r);
        const p = &env.pool;
        if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
        var k: u32 = 0;
        while (k < p.fcn_len(rec)) : (k += 1) {
            if (p.fcn_len(rec) > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
            try self.format_trace_value(p.fcn_val_at(rec, k), out);
            try out.append(self.gpa, '\n');
        }
        assert(k == p.fcn_len(rec));
    }

    fn fill_offsets(self: *const Checker, n: u32, e: u32, offsets: []u32) void {
        assert(offsets.len == @as(usize, n) + 1);
        assert(self.edge_deg.items.len <= n);
        offsets[0] = 0;
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const deg = if (k < self.edge_deg.items.len) self.edge_deg.items[k] else 0;
            offsets[k + 1] = offsets[k] + deg;
        }
        assert(offsets[n] == e);
    }

    fn build_graph(self: *Checker, g: *types.CsrGraph) BfsError!void {
        assert(self.record);
        assert(self.frontier == null);
        try self.emit_graph(self.count(), g, false);
    }

    /// Fills `g` from the recorded lists: copies them, or moves them out when `take`.
    fn emit_graph(self: *Checker, n: u32, g: *types.CsrGraph, comptime take: bool) BfsError!void {
        assert(n == self.total_distinct);
        if (n == 0) {
            g.* = types.CsrGraph.init_empty();
            return;
        }
        assert(self.parent.items.len == n);
        assert(self.level.items.len == n);
        assert(self.act.items.len == n);
        const e: u32 = @intCast(self.edge_to.items.len);
        const offsets = try self.gpa.alloc(u32, n + 1);
        errdefer self.gpa.free(offsets);
        self.fill_offsets(n, e, offsets);
        if (take) self.edge_deg.clearAndFree(self.gpa);
        const init_indices = try self.graph_slice(u32, &self.inits, take);
        errdefer self.gpa.free(init_indices);
        const edges = try self.graph_slice(u32, &self.edge_to, take);
        errdefer self.gpa.free(edges);
        const edge_acts = try self.graph_slice(i32, &self.edge_act, take);
        errdefer self.gpa.free(edge_acts);
        const parent = try self.graph_slice(u32, &self.parent, take);
        errdefer self.gpa.free(parent);
        const level = try self.graph_slice(u32, &self.level, take);
        errdefer self.gpa.free(level);
        const in_act = try self.graph_slice(i32, &self.act, take);
        errdefer self.gpa.free(in_act);
        const empty_u32: []u32 = &.{};
        const sym_rows = if (self.edge_raw_rows.items.len > 0)
            try self.graph_slice(u32, &self.edge_raw_rows, take)
        else
            empty_u32;
        const graph: types.CsrGraph = .{
            .state_count = n,
            .init_indices = init_indices,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .sym_succ_rows = sym_rows,
        };
        graph.validate();
        g.* = graph;
    }

    inline fn graph_slice(
        self: *Checker,
        comptime T: type,
        list: *std.ArrayList(T),
        comptime take: bool,
    ) std.mem.Allocator.Error![]T {
        assert(list.items.len <= list.capacity);
        assert(list.items.len < no_parent);
        return if (take) list.toOwnedSlice(self.gpa) else self.gpa.dupe(T, list.items);
    }

    fn release_search_scratch(self: *Checker) void {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        if (self.worker_pool) |pool| {
            pool.deinit();
            self.worker_pool = null;
        }
        self.fps.deinit(self.gpa);
        self.outdeg.clearAndFree(self.gpa);
        self.state_accs.clearAndFree(self.gpa);
        self.record_curr_accs.clearAndFree(self.gpa);
        self.record_next_accs.clearAndFree(self.gpa);
        self.expand_row.clearAndFree(self.gpa);
        self.leaf_pred_cache.deinit(self.gpa);
        if (self.fast_con_slots.len > 0) {
            self.gpa.free(self.fast_con_slots);
            self.fast_con_slots = &.{};
        }
        self.fast_con_mask = packed_row.slot_mask_empty;
        self.fast_constraints_only = false;
        self.packed_code.deinit(self.gpa);
        self.packed_dispatch.deinit(self.gpa);
        self.packed_type_cache.deinit(self.gpa);
        self.leaf_range_cache.deinit(self.gpa);
        self.vm.inv_memo_model = null;
        self.packed_rows.clearAndFree(self.gpa);
    }

    fn take_packed_graph(self: *Checker, n: u32, out: *PackedGraph) BfsError!void {
        assert(self.packed_active);
        assert(self.record);
        assert(self.packed_all.count == n);
        out.* = .{
            .schema = self.packed_schema,
            .leaves = self.packed_leaves,
            .store = self.packed_all,
        };
        self.packed_schema = .empty;
        self.packed_leaves = .empty;
        self.packed_all = .empty;
        self.packed_active = false;
    }

    fn take_graph(self: *Checker, n: u32, g: *types.CsrGraph) BfsError!void {
        assert(self.record);
        assert(self.frontier == null);
        try self.emit_graph(n, g, true);
    }
};

/// Runs the general breadth-first search. Evaluation errors are reported in the result (status
/// `runtime_error` or `assertion`); only running out of memory is returned as an error.
/// With `graph`, the reachable state graph is also returned (in-model edges, in generation order).
pub fn run_general_bfs(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    return run_general_bfs_with_rows(gpa, env, opts, graph, null);
}

/// `run_general_bfs`, and with `out_rows` the stored state rows (`var_count` permanent values
/// per state, state `k` at `k * var_count`; the states of `graph`) are appended to it, so the
/// temporal check needs no second expansion.
pub fn run_general_bfs_with_rows(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
) BfsError!types.CheckResult {
    return run_general_bfs_ext(gpa, env, opts, graph, out_rows, null);
}

pub fn run_general_bfs_ext(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    return run_general_bfs_packed(gpa, env, opts, graph, out_rows, null, hooks);
}

pub fn run_general_bfs_packed(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    var dummy_cap = false;
    return run_general_bfs_impl(
        gpa,
        env,
        opts,
        graph,
        out_rows,
        out_packed,
        hooks,
        null,
        0,
        &dummy_cap,
    );
}

/// Runs a general BFS seeded from explicit promoted rows `seed_rows` instead of `Init`.
/// Stops early and sets `hit_cap_out.* = true` if `max_distinct_cap > 0` is exceeded.
pub fn run_general_bfs_seeds(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    seed_rows: []const ValueId,
    max_distinct_cap: u32,
    hit_cap_out: *bool,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(seed_rows.len > 0);
    return run_general_bfs_impl(
        gpa,
        env,
        opts,
        graph,
        out_rows,
        out_packed,
        null,
        seed_rows,
        max_distinct_cap,
        hit_cap_out,
    );
}

fn run_general_bfs_impl(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    hooks: ?TemporalHooks,
    seed_rows: ?[]const ValueId,
    max_distinct_cap: u32,
    hit_cap_out: *bool,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (out_rows) |rows| assert(rows.items.len == 0);
    if (out_packed) |pg| assert(!pg.active());
    hit_cap_out.* = false;
    const record = opts.record_graph or graph != null;
    const ck = try Checker.create(gpa, env, opts, record, record or out_rows != null, hooks);
    defer {
        ck.deinit();
        gpa.destroy(ck);
    }
    ck.allow_packed_record = out_packed != null;
    ck.seed_rows = seed_rows;
    ck.max_distinct_cap = if (max_distinct_cap > 0) max_distinct_cap else opts.max_states;
    defer if (env.drivers.items.len == 0) env.reset_scratch();
    const f = try ck.run();
    hit_cap_out.* = ck.hit_distinct_cap;
    var r = try ck.result(f);
    errdefer r.deinit(gpa);
    r.used_bitpack = false;
    r.hit_state_limit = ck.hit_distinct_cap;
    r.cancelled = ck.cancelled;
    if (out_rows != null or graph != null or out_packed != null) {
        const n_states = ck.count();
        ck.release_search_scratch();
        if (graph) |g| try ck.take_graph(n_states, g);
        if (ck.packed_active) {
            if (out_packed) |pg| try ck.take_packed_graph(n_states, pg);
        } else if (out_rows) |rows| {
            // Stored rows are promoted (permanent), so they outlive the scratch resets below.
            rows.* = ck.states;
            ck.states = .empty;
            assert(rows.items.len == @as(usize, n_states) * ck.n);
        }
        ck.total_distinct = 0;
        ck.init_distinct = 0;
        ck.head = 0;
        ck.states.clearAndFree(gpa);
        ck.packed_all.deinit(gpa);
        ck.parent.clearAndFree(gpa);
        ck.level.clearAndFree(gpa);
        ck.act.clearAndFree(gpa);
    }
    assert(r.generated >= r.distinct or r.status != .ok);
    return r;
}

// ==================================================================== tests

test {
    _ = packed_row;
    _ = @import("general_bfs_tests_core.zig");
    _ = @import("general_bfs_tests_sym.zig");
    _ = @import("general_bfs_tests_parallel.zig");
    _ = @import("general_bfs_tests_ckpt.zig");
    _ = @import("general_bfs_tests_waves1.zig");
    _ = @import("general_bfs_tests_waves2.zig");
}
