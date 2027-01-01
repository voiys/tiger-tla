//! Packed symmetry plan construction: universes, flat bitsets and slot orbits.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const mem_util = @import("mem_util.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;

const gb_sym_util = @import("general_bfs_sym_util.zig");
const Checker = @import("general_bfs_checker.zig").Checker;
const DirectSym = @import("general_bfs_dsym.zig").DirectSym;
const PackedSymPlan = @import("general_bfs_psym.zig").PackedSymPlan;
const max_small_group = gb_sym_util.max_small_group;
const pad_group_m = gb_sym_util.pad_group_m;

const max_slot_orb = PackedSymPlan.max_slot_orb;
const FlatWalkFrame = PackedSymPlan.FlatWalkFrame;
const append_orb_entry = PackedSymPlan.append_orb_entry;

pub fn deinit(self: *PackedSymPlan, gpa: std.mem.Allocator) void {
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
    if (self.view) |view| {
        for (view.bits) |bits| gpa.free(bits);
        gpa.destroy(view);
    }
    if (self.general) |gen| gen.deinit(gpa);
    mem_util.deinit_fields(self, gpa);
    self.* = .{};
}

pub fn init(
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    dsym: *DirectSym,
    pool: *value.ValuePool,
) value.Error!PackedSymPlan {
    assert(schema.active);
    assert(dsym.small_m >= 2);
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

pub fn init_univs(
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

pub fn match_orbit_bijection(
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

pub fn walk_flat_fcn(
    self: *const PackedSymPlan,
    schema: *const packed_row.PackedSchema,
    fr: FlatWalkFrame,
    nd: packed_row.ShapeNode,
    kperm: *[packed_row.max_dom_len * max_small_group]u16,
    stk: *[packed_row.max_flat_slots]FlatWalkFrame,
    sp: *usize,
) bool {
    const m: usize = self.m;
    assert(nd.kind == .fixed_fcn);
    assert(m >= 2);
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

pub fn walk_flat_var(
    self: *const PackedSymPlan,
    schema: *const packed_row.PackedSchema,
    vi: u16,
    slot_perm: []u16,
    raw_ui: *[packed_row.max_flat_slots]u8,
    raw_word: *[packed_row.max_flat_slots]u8,
) bool {
    const m: usize = self.m;
    assert(vi < schema.n_vars);
    assert(m >= 2);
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

pub fn init_flat_bitsets(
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

pub fn build_flat_soa(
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
    assert(m >= 2);
    assert(m_pad <= max_small_group);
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

pub fn free_flat_soa(self: *PackedSymPlan, gpa: std.mem.Allocator) void {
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

pub fn build_slot_orbits(
    self: *PackedSymPlan,
    gpa: std.mem.Allocator,
    ts: usize,
    sperm: []const u16,
) error{OutOfMemory}!void {
    const m: usize = self.m;
    const m_pad: usize = self.m_pad;
    assert(m >= 2);
    assert(m_pad == pad_group_m(m));
    assert(ts > 0);
    assert(ts <= packed_row.max_flat_slots);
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
