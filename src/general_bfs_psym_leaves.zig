//! Packed symmetry plan leaf headers, orbit entries and worker leaf sync.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;

const gb_dsym = @import("general_bfs_dsym.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const DirectSym = gb_dsym.DirectSym;
const PackedSymPlan = gb_psym.PackedSymPlan;
const OrbRes = gb_sym_util.OrbRes;
const WorkerLocalSym = gb_sym_util.WorkerLocalSym;
const ensure_len_uninit = gb_sym_util.ensure_len_uninit;
const max_small_group = gb_sym_util.max_small_group;

pub fn init_flat_perm(
    self: *PackedSymPlan,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
) error{OutOfMemory}!void {
    const m: usize = self.m;
    const ts: usize = schema.total_slots;
    assert(self.active);
    assert(m >= 2);
    assert(ts > 0);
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

pub fn append_orb_entry(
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

pub fn sync_global_leaves(
    self: *PackedSymPlan,
    gpa: std.mem.Allocator,
    leaves: *const packed_row.PackedLeafPool,
    dsym: *DirectSym,
    pool: *value.ValuePool,
) value.Error!bool {
    assert(self.active);
    if (self.general) |gen| {
        try gen.sync_global_leaves(gpa, leaves, dsym, pool);
        return true;
    }
    assert(self.m >= 2);
    const target = leaves.count();
    assert(self.synced_leaves <= target);
    if (self.synced_leaves == target) return true;
    try dsym.ensure_orbit_cache(gpa);
    try self.leaf_orbs.ensureTotalCapacity(gpa, target);
    var lid = self.synced_leaves;
    while (lid < target) : (lid += 1) {
        const vid = leaves.val_of(lid);
        const orb = try @import("general_bfs_psym_lazy.zig").header(dsym, gpa, pool, vid);
        self.leaf_orbs.appendAssumeCapacity(orb orelse return false);
        self.synced_leaves = lid + 1;
    }
    return true;
}

pub fn copy_from_worker(
    self: *PackedSymPlan,
    gpa: std.mem.Allocator,
    lsym: *const WorkerLocalSym,
    li: usize,
) error{OutOfMemory}!void {
    assert(self.active);
    if (self.general != null) return;
    assert(self.m >= 2);
    assert(li < lsym.orbs.items.len);
    assert(self.synced_leaves == self.leaf_orbs.items.len);
    // A lazy descriptor carries no worker-local identity. The destination
    // leaf ID names the promoted value in the global pool.
    try self.leaf_orbs.append(gpa, lsym.orbs.items[li]);
    self.synced_leaves += 1;
}
