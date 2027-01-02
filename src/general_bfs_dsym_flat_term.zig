//! Direct symmetry flat term cache and incremental orbit deltas.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const no_parent = fpset_mod.no_parent;
const var_term128 = fast_fpset_mod.var_term128;
const fp128_add = fast_fpset_mod.fp128_add;
const fp128_delta = fast_fpset_mod.fp128_delta;

const gb_dsym = @import("general_bfs_dsym.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const DirectSym = gb_dsym.DirectSym;
const PackedSymPlan = gb_psym.PackedSymPlan;
const PackedOrbRes = gb_sym_util.PackedOrbRes;
const WorkerLocalSym = gb_sym_util.WorkerLocalSym;
const direct_fp_salt_hi = gb_sym_util.direct_fp_salt_hi;
const direct_fp_salt_lo = gb_sym_util.direct_fp_salt_lo;
const ensure_len_uninit = gb_sym_util.ensure_len_uninit;
const max_small_group = gb_sym_util.max_small_group;
const pad_group_m = gb_sym_util.pad_group_m;

const term_cache_size = DirectSym.term_cache_size;
const min_orbit_acc = DirectSym.min_orbit_acc;
const packed_leaf_orb = DirectSym.packed_leaf_orb;
const FlatV4 = DirectSym.FlatV4;
const FlatAcc = DirectSym.FlatAcc;
const mix64_v4 = DirectSym.mix64_v4;
const mix64_b_v4 = DirectSym.mix64_b_v4;
const flat_premix = DirectSym.flat_premix;
const flat_term_premixed = DirectSym.flat_term_premixed;
const flat_term = DirectSym.flat_term;
const flat_v4_add = DirectSym.flat_v4_add;
const flat_v4_sub = DirectSym.flat_v4_sub;
const flat_add_const_all = DirectSym.flat_add_const_all;
const min_orbit_acc_flat = DirectSym.min_orbit_acc_flat;
const flat_bitset_word_from = DirectSym.flat_bitset_word_from;
const flat_bitset_word = DirectSym.flat_bitset_word;
const term_cache_idx = DirectSym.term_cache_idx;

pub fn compute_flat_const_term(
    plan: *const PackedSymPlan,
    si: usize,
    const_fp: value.Fp128,
    out_lo: [*]u64,
    out_hi: [*]u64,
) void {
    const m_pad: usize = plan.m_pad;
    assert(plan.flat_active);
    assert(m_pad >= 4);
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

pub fn compute_flat_leaf_term(
    self: *DirectSym,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    si: usize,
    orb: PackedOrbRes,
    out_lo: [*]u64,
    out_hi: [*]u64,
) value.Error!void {
    const m: usize = self.small_m;
    const m_pad: usize = plan.m_pad;
    assert(plan.flat_active);
    assert(m >= 2);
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
    _ = lsym;
    const pm = try self.packed_orb_pm_ptrs(si, orb);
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

pub inline fn fill_term_cache_slot(
    self: *DirectSym,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    si: usize,
    lid: packed_row.LeafId,
    cidx: usize,
) value.Error!usize {
    const m_pad: usize = plan.m_pad;
    assert(cidx < self.term_cache_keys.len);
    assert(self.term_cache_m_pad == m_pad);
    assert((lid & packed_row.ephem_leaf_bit) == 0);
    const ep = self.term_leaf_epoch(lid);
    const off = cidx * m_pad;
    const k = self.term_cache_keys[cidx];
    if (k.lid == lid and k.si == @as(u16, @intCast(si)) and k.epoch == ep) {
        self.term_cache_hits += 1;
        return off;
    }
    self.term_cache_misses += 1;
    const orb = packed_leaf_orb(plan, lsym, lid);
    try self.compute_flat_leaf_term(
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

pub inline fn flat_add_one_slice(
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

pub inline fn flat_delta_two_slices(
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

pub inline fn flat_add_leaf_one(
    self: *DirectSym,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    si: usize,
    lid: packed_row.LeafId,
    acc: *FlatAcc,
) value.Error!void {
    const m_pad: usize = plan.m_pad;
    assert(plan.flat_active);
    assert(m_pad >= 4);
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
    try self.compute_flat_leaf_term(plan, lsym, si, orb, &tlo, &thi);
    flat_add_one_slice(acc, acc, m_pad, false, &tlo, &thi);
}

pub fn flat_delta_leaf_uncached(
    self: *DirectSym,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    si: usize,
    old_lid: packed_row.LeafId,
    new_lid: packed_row.LeafId,
    src: *const FlatAcc,
    dst: *FlatAcc,
) value.Error!void {
    const m_pad: usize = plan.m_pad;
    assert(plan.flat_active);
    assert(m_pad >= 4);
    assert(m_pad <= max_small_group);
    assert(si < packed_row.max_flat_slots);
    var olo: [max_small_group]u64 = undefined;
    var ohi: [max_small_group]u64 = undefined;
    var nlo: [max_small_group]u64 = undefined;
    var nhi: [max_small_group]u64 = undefined;
    try self.compute_flat_leaf_term(
        plan,
        lsym,
        si,
        packed_leaf_orb(plan, lsym, old_lid),
        &olo,
        &ohi,
    );
    try self.compute_flat_leaf_term(
        plan,
        lsym,
        si,
        packed_leaf_orb(plan, lsym, new_lid),
        &nlo,
        &nhi,
    );
    flat_delta_two_slices(src, dst, m_pad, &olo, &ohi, &nlo, &nhi);
}

pub inline fn flat_delta_leaf_cached(
    self: *DirectSym,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    si: usize,
    old_lid: packed_row.LeafId,
    new_lid: packed_row.LeafId,
    src: *const FlatAcc,
    dst: *FlatAcc,
) value.Error!void {
    const m_pad: usize = plan.m_pad;
    assert(plan.flat_active);
    assert(m_pad >= 4);
    assert(m_pad <= max_small_group);
    assert(self.term_cache_keys.len == term_cache_size);
    if (((old_lid | new_lid) & packed_row.ephem_leaf_bit) != 0) {
        try self.flat_delta_leaf_uncached(plan, lsym, si, old_lid, new_lid, src, dst);
        return;
    }
    const idx0 = term_cache_idx(si, old_lid);
    const idx1 = term_cache_idx(si, new_lid);
    if (idx0 != idx1) {
        const o_off = try self.fill_term_cache_slot(plan, lsym, si, old_lid, idx0);
        const n_off = try self.fill_term_cache_slot(plan, lsym, si, new_lid, idx1);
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
    const o_off = try self.fill_term_cache_slot(plan, lsym, si, old_lid, idx0);
    flat_add_one_slice(
        src,
        dst,
        m_pad,
        true,
        self.term_cache_lo.ptr + o_off,
        self.term_cache_hi.ptr + o_off,
    );
    const n_off = try self.fill_term_cache_slot(plan, lsym, si, new_lid, idx1);
    flat_add_one_slice(
        dst,
        dst,
        m_pad,
        false,
        self.term_cache_lo.ptr + n_off,
        self.term_cache_hi.ptr + n_off,
    );
}

pub fn flat_full_acc(
    self: *DirectSym,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    slots: []const packed_row.LeafId,
    acc: *FlatAcc,
) value.Error!void {
    const m_pad: usize = plan.m_pad;
    assert(plan.flat_active);
    assert(m_pad >= 4);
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
        try self.flat_add_leaf_one(plan, lsym, si, lid, acc);
    }
    flat_add_const_all(acc, m_pad, fixed.lo, fixed.hi);
}

pub inline fn flat_apply_slot_delta_core(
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
) value.Error!bool {
    assert(plan.flat_active);
    assert(si < schema.total_slots);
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
    try self.flat_delta_leaf_cached(plan, lsym, si, old_lid, new_lid, base_src, dst);
    return true;
}

pub fn flat_step_parent_slot(
    self: *DirectSym,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    si: usize,
    old_lid: packed_row.LeafId,
    new_lid: packed_row.LeafId,
    fixed_delta: *value.Fp128,
) value.Error!void {
    _ = try self.flat_apply_slot_delta_core(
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

pub fn flat_step_parent_acc(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    s_slots: []const packed_row.LeafId,
) value.Error!void {
    const m_pad: usize = plan.m_pad;
    const n = s_slots.len;
    assert(plan.flat_active);
    assert(m_pad >= 4);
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
                try self.flat_step_parent_slot(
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
    try self.flat_full_acc(schema, plan, lsym, s_slots, &self.orbit_parent_flat);
    @memcpy(self.orbit_parent_slots[0..n], s_slots);
    self.orbit_parent_slots_len = @intCast(n);
}

pub fn seed_packed_orbit_var(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    vi: u16,
    s_slots: []const packed_row.LeafId,
    delta: bool,
) value.Error!void {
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

pub fn seed_packed_orbit_parent(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    sid: u32,
    s_slots: []const packed_row.LeafId,
) value.Error!void {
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
