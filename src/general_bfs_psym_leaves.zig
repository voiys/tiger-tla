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
const orbit_sym_tag = gb_sym_util.orbit_sym_tag;
const pad_group_m = gb_sym_util.pad_group_m;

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

pub inline fn append_compact_leaf_header(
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

pub fn append_compact_leaf(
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

pub fn append_compact_leaf_flat(
    gpa: std.mem.Allocator,
    dsym: *const DirectSym,
    orb: OrbRes,
    m: usize,
    m_pad: usize,
    orbs: *std.ArrayList(OrbRes),
    pm_lo: *std.ArrayList(u64),
    pm_hi: *std.ArrayList(u64),
) error{OutOfMemory}!void {
    assert(m >= 2);
    assert(m <= max_small_group);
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

pub fn sync_global_leaves(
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

pub inline fn copy_orbit_leaf(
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

pub fn copy_from_worker(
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
