//! Packed `direct_general` (`|G| > 48`) symmetry canonicalization over packed rows.
//!
//! Pre-flattens schema keys, bitset universes, and global `PackedLeafPool` entries once,
//! flattens packed rows without materializing `ValueId`s, and reuses `DirectSym`'s
//! color refinement, interchangeable-atom certifier, and flat permutation search.
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const gb_checker = @import("general_bfs_checker.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_dsym_canon = @import("general_bfs_dsym_canon.zig");
const gb_dsym_search = @import("general_bfs_dsym_search.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_psym_general_flat = @import("general_bfs_psym_general_flat.zig");
const gb_psym_lazy = @import("general_bfs_psym_lazy.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");

const Checker = gb_checker.Checker;
const DirectSym = gb_dsym.DirectSym;
const PackedSymPlan = gb_psym.PackedSymPlan;
const FlatNode = gb_sym_util.FlatNode;
const PackedOrbitDelta = gb_sym_util.PackedOrbitDelta;
const BfsError = general_bfs.BfsError;
const Source = gb_psym_lazy.Source;
const LeafId = packed_row.LeafId;
const Fp128 = value.Fp128;
const ValueId = value.ValueId;

pub const FlatEntryKind = enum(u8) {
    const_val,
    sym_elem,
    compound_sym,
    unsupported,
};

pub const FlatEntry = struct {
    kind: FlatEntryKind = .unsupported,
    elem_idx: u8 = 0,
    node_start: u32 = 0,
    node_len: u16 = 0,
    child_start: u32 = 0,
    child_len: u16 = 0,
    meta_start: u32 = 0,
    meta_len: u16 = 0,
    val_id: ValueId = value.none,
    fp: Fp128 = .zero,
    used_mask: u64 = 0,
};

pub const Plan = struct {
    empty_set_fp: Fp128 = .zero,
    field_name_fps: []Fp128 = &.{},
    fcn_key_off: []u32 = &.{},
    fcn_key_has_sym: []bool = &.{},
    fcn_keys: []FlatEntry = &.{},
    univ_off: []u32 = &.{},
    univ_sym_words: [][packed_row.max_bitset_words]u32 = &.{},
    univ_elems: []FlatEntry = &.{},
    tmpl_nodes: std.ArrayList(FlatNode) = .empty,
    tmpl_children: std.ArrayList(u32) = .empty,
    tmpl_meta: std.ArrayList(u32) = .empty,
    leaf_entries: std.ArrayList(FlatEntry) = .empty,
    synced_leaves: u32 = 0,

    pub fn deinit(self: *Plan, gpa: std.mem.Allocator) void {
        assert(self.synced_leaves <= self.leaf_entries.items.len);
        assert(self.fcn_key_off.len == self.fcn_key_has_sym.len);
        if (self.field_name_fps.len > 0) gpa.free(self.field_name_fps);
        if (self.fcn_key_off.len > 0) gpa.free(self.fcn_key_off);
        if (self.fcn_key_has_sym.len > 0) gpa.free(self.fcn_key_has_sym);
        if (self.fcn_keys.len > 0) gpa.free(self.fcn_keys);
        if (self.univ_off.len > 0) gpa.free(self.univ_off);
        if (self.univ_sym_words.len > 0) gpa.free(self.univ_sym_words);
        if (self.univ_elems.len > 0) gpa.free(self.univ_elems);
        self.tmpl_nodes.deinit(gpa);
        self.tmpl_children.deinit(gpa);
        self.tmpl_meta.deinit(gpa);
        self.leaf_entries.deinit(gpa);
        gpa.destroy(self);
    }

    pub fn sync_global_leaves(
        self: *Plan,
        gpa: std.mem.Allocator,
        leaves: *const packed_row.PackedLeafPool,
        dsym: *DirectSym,
        pool: *value.ValuePool,
    ) value.Error!void {
        const target = leaves.count();
        assert(self.synced_leaves <= target);
        assert(dsym.active());
        if (self.synced_leaves == target) return;
        try self.leaf_entries.ensureTotalCapacity(gpa, target);
        var lid = self.synced_leaves;
        while (lid < target) : (lid += 1) {
            const vid = leaves.val_of(lid);
            const ent = try compile_value_entry(self, gpa, dsym, pool, vid);
            self.leaf_entries.appendAssumeCapacity(ent);
            self.synced_leaves = lid + 1;
        }
    }
};

fn store_compound_template(
    self: *Plan,
    gpa: std.mem.Allocator,
    dsym: *const DirectSym,
    used_mask: u64,
) error{OutOfMemory}!FlatEntry {
    const n_nodes = dsym.flat_nodes.items.len;
    const n_ch = dsym.flat_children.items.len;
    const n_meta = dsym.flat_meta.items.len;
    assert(used_mask != 0);
    assert(n_nodes > 0);
    if (n_nodes > std.math.maxInt(u16) or n_ch > std.math.maxInt(u16) or
        n_meta > std.math.maxInt(u16)) return .{ .kind = .unsupported };
    assert(dsym.build_out.items[0] == n_nodes - 1);
    const ns: u32 = @intCast(self.tmpl_nodes.items.len);
    const cs: u32 = @intCast(self.tmpl_children.items.len);
    const ms: u32 = @intCast(self.tmpl_meta.items.len);
    try self.tmpl_nodes.appendSlice(gpa, dsym.flat_nodes.items);
    try self.tmpl_children.appendSlice(gpa, dsym.flat_children.items);
    try self.tmpl_meta.appendSlice(gpa, dsym.flat_meta.items);
    return .{
        .kind = .compound_sym,
        .node_start = ns,
        .node_len = @intCast(n_nodes),
        .child_start = cs,
        .child_len = @intCast(n_ch),
        .meta_start = ms,
        .meta_len = @intCast(n_meta),
        .used_mask = used_mask,
    };
}

fn compile_value_entry(
    self: *Plan,
    gpa: std.mem.Allocator,
    dsym: *DirectSym,
    pool: *value.ValuePool,
    vid: ValueId,
) value.Error!FlatEntry {
    assert(vid != value.none);
    assert(dsym.active());
    const e = pool.get(vid);
    switch (e.tag) {
        .bool_v, .int_v, .str_v, .interval => {
            return .{
                .kind = .const_val,
                .val_id = vid,
                .fp = try Checker.fingerprint_value(pool, vid),
            };
        },
        .model_v => {
            if (dsym.lookup_sym(e.a)) |idx| {
                return .{
                    .kind = .sym_elem,
                    .elem_idx = idx,
                    .used_mask = @as(u64, 1) << @intCast(idx),
                };
            }
            return .{
                .kind = .const_val,
                .val_id = vid,
                .fp = try Checker.fingerprint_value(pool, vid),
            };
        },
        else => {},
    }
    dsym.clear_flat_bufs();
    try gb_dsym_search.ensure_flat_const_cache(dsym, gpa);
    var used_mask: u64 = 0;
    if (!(try gb_dsym_search.flatten_value_pool(dsym, gpa, pool, vid, &used_mask))) {
        return .{ .kind = .unsupported };
    }
    if (used_mask == 0) {
        assert(dsym.flat_nodes.items.len == 1);
        assert(dsym.flat_nodes.items[0].kind == .const_val);
        return .{
            .kind = .const_val,
            .val_id = vid,
            .fp = dsym.flat_nodes.items[0].fp,
        };
    }
    return store_compound_template(self, gpa, dsym, used_mask);
}

fn init_fcn_keys(
    plan: *Plan,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    dsym: *DirectSym,
    pool: *value.ValuePool,
) value.Error!bool {
    assert(schema.active);
    assert(dsym.active());
    const fcn_off = try gpa.alloc(u32, schema.nodes.len);
    errdefer gpa.free(fcn_off);
    @memset(fcn_off, 0);
    const fcn_sym = try gpa.alloc(bool, schema.nodes.len);
    errdefer gpa.free(fcn_sym);
    @memset(fcn_sym, false);
    var keys: std.ArrayList(FlatEntry) = .empty;
    errdefer keys.deinit(gpa);
    for (schema.nodes, 0..) |nd, ni| {
        if (nd.kind != .fixed_fcn) continue;
        fcn_off[ni] = @intCast(keys.items.len);
        var any_s = false;
        for (0..nd.len) |c| {
            const kv = try schema.slot_key_val(pool, @intCast(ni), @intCast(c));
            const ent = try compile_value_entry(plan, gpa, dsym, pool, kv);
            if (ent.kind == .unsupported) {
                gpa.free(fcn_off);
                gpa.free(fcn_sym);
                keys.deinit(gpa);
                return false;
            }
            if (ent.kind != .const_val) any_s = true;
            try keys.append(gpa, ent);
        }
        fcn_sym[ni] = any_s;
    }
    const owned_keys = try keys.toOwnedSlice(gpa);
    plan.fcn_key_off = fcn_off;
    plan.fcn_key_has_sym = fcn_sym;
    plan.fcn_keys = owned_keys;
    return true;
}

fn init_bitset_univs(
    plan: *Plan,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    dsym: *DirectSym,
    pool: *value.ValuePool,
) value.Error!bool {
    assert(schema.active);
    assert(dsym.active());
    const nu = schema.bitset_univs.len;
    if (nu == 0) return true;
    const uoff = try gpa.alloc(u32, nu);
    errdefer gpa.free(uoff);
    const sym_words = try gpa.alloc([packed_row.max_bitset_words]u32, nu);
    errdefer gpa.free(sym_words);
    @memset(sym_words, @splat(0));
    var elems: std.ArrayList(FlatEntry) = .empty;
    errdefer elems.deinit(gpa);
    for (schema.bitset_univs, 0..) |bu, ui| {
        uoff[ui] = @intCast(elems.items.len);
        for (bu.elems, 0..) |ev, bit| {
            const ent = try compile_value_entry(plan, gpa, dsym, pool, ev);
            if (ent.kind == .unsupported) {
                gpa.free(uoff);
                gpa.free(sym_words);
                elems.deinit(gpa);
                return false;
            }
            if (ent.kind != .const_val) {
                sym_words[ui][bit >> 5] |= @as(u32, 1) << @intCast(bit & 31);
            }
            try elems.append(gpa, ent);
        }
    }
    const owned_elems = try elems.toOwnedSlice(gpa);
    plan.univ_off = uoff;
    plan.univ_sym_words = sym_words;
    plan.univ_elems = owned_elems;
    return true;
}

fn init_field_fps(
    plan: *Plan,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    pool: *value.ValuePool,
) value.Error!void {
    assert(schema.active);
    assert(plan.field_name_fps.len == 0);
    if (schema.field_names.len == 0) return;
    const ffps = try gpa.alloc(Fp128, schema.field_names.len);
    errdefer gpa.free(ffps);
    for (schema.field_names, 0..) |fnm, i| {
        ffps[i] = try pool.str_hash(fnm);
    }
    plan.field_name_fps = ffps;
}

pub fn init(
    ck: *Checker,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    out: *PackedSymPlan,
) BfsError!bool {
    assert(ck.has_symmetry());
    assert(ck.direct_sym.active());
    assert(ck.direct_sym.small_m < 2);
    const gpa = ck.gpa;
    const pool = &ck.env.pool;
    const plan = try gpa.create(Plan);
    plan.* = .{};
    errdefer plan.deinit(gpa);
    const ok = init_plan_body(plan, gpa, schema, leaves, &ck.direct_sym, pool) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => false,
        };
    if (!ok) {
        plan.deinit(gpa);
        return false;
    }
    out.* = .{ .active = true, .m = 0, .general = plan };
    return true;
}

fn init_plan_body(
    plan: *Plan,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    dsym: *DirectSym,
    pool: *value.ValuePool,
) value.Error!bool {
    assert(schema.active);
    assert(dsym.active());
    plan.empty_set_fp = try Checker.fingerprint_value(pool, pool.empty_set);
    try init_field_fps(plan, gpa, schema, pool);
    if (!try init_fcn_keys(plan, gpa, schema, dsym, pool)) return false;
    if (!try init_bitset_univs(plan, gpa, schema, dsym, pool)) return false;
    try plan.sync_global_leaves(gpa, leaves, dsym, pool);
    return true;
}

fn canonicalize_packed_fallback(
    ck: anytype,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    slots: []const LeafId,
) value.Error!Fp128 {
    assert(schema.active);
    assert(slots.len == schema.total_slots);
    const pool = &ck.env.pool;
    const mark = pool.push_scratch_mark();
    defer {
        pool.rewind_scratch(mark);
        pool.pop_scratch_mark(mark);
    }
    var mat_buf: [packed_row.max_vars]ValueId = undefined;
    const row = try dispatch_mod.materialize_row_buf(schema, leaves, wbuf, pool, slots, &mat_buf);
    const canon = try ck.direct_sym.canonicalize(ck, row);
    var acc: Fp128 = .zero;
    for (canon, 0..) |x, i| {
        const term = fast_fpset_mod.var_term128(
            @intCast(i),
            try Checker.fingerprint_value(pool, x),
        );
        acc = fast_fpset_mod.fp128_add(acc, term);
    }
    return fast_fpset_mod.mix128(acc);
}

pub fn fingerprint_full(
    ck: anytype,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    plan: *const PackedSymPlan,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    slots: []const LeafId,
) value.Error!Fp128 {
    const gen = plan.general.?;
    assert(plan.active);
    assert(slots.len == schema.total_slots);
    const src: Source = .{
        .gpa = ck.gpa,
        .pool = &ck.env.pool,
        .leaves = leaves,
        .worker = wbuf,
    };
    if (try gb_psym_general_flat.flatten_packed_row(
        gen,
        &ck.direct_sym,
        &src,
        schema,
        slots,
    )) |used_mask| {
        if (try gb_dsym_canon.solve_flat_canonical_fp(
            &ck.direct_sym,
            ck.gpa,
            used_mask,
            &ck.env.pool,
            schema,
            slots,
        )) |fp| return fp;
    }
    return canonicalize_packed_fallback(ck, schema, leaves, wbuf, slots);
}

pub fn fingerprint_delta(
    ck: anytype,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    plan: *const PackedSymPlan,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    sid: u32,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
) value.Error!PackedOrbitDelta {
    assert(plan.active);
    assert(s_slots.len == schema.total_slots);
    assert(t_slots.len == s_slots.len);
    var cm: u64 = 0;
    var dmask = packed_row.slot_mask_empty;
    for (s_slots, t_slots, 0..) |s, t, si| {
        if (s == t) continue;
        cm |= @as(u64, 1) << @intCast(schema.slot_var_idx[si]);
        packed_row.slot_mask_set(&dmask, si);
    }
    if (cm == 0) {
        const ds = &ck.direct_sym;
        if (ds.orbit_parent_sid == sid and ds.orbit_parent_level == ds.orbit_level_epoch) {
            return .{ .fp = ds.orbit_parent_min_fp, .changed_mask = 0, .dirty_mask = dmask };
        }
        const fp = try fingerprint_full(ck, schema, leaves, plan, wbuf, s_slots);
        ds.orbit_parent_sid = sid;
        ds.orbit_parent_level = ds.orbit_level_epoch;
        ds.orbit_parent_min_fp = fp;
        return .{ .fp = fp, .changed_mask = 0, .dirty_mask = dmask };
    }
    const fp = try fingerprint_full(ck, schema, leaves, plan, wbuf, t_slots);
    return .{ .fp = fp, .changed_mask = cm, .dirty_mask = dmask };
}
