//! Direct symmetry canonical fingerprints for packed and flat rows.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const var_term128 = fast_fpset_mod.var_term128;
const fp128_add = fast_fpset_mod.fp128_add;
const fp128_delta = fast_fpset_mod.fp128_delta;
const mix128 = fast_fpset_mod.mix128;

const gb_dsym = @import("general_bfs_dsym.zig");
const gb_dsym_cert = @import("general_bfs_dsym_cert.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const Source = @import("general_bfs_psym_lazy.zig").Source;
const PackedSymPlan = gb_psym.PackedSymPlan;
const PackedOrbitDelta = gb_sym_util.PackedOrbitDelta;
const WorkerLocalSym = gb_sym_util.WorkerLocalSym;
const direct_fp_salt_hi = gb_sym_util.direct_fp_salt_hi;
const direct_fp_salt_lo = gb_sym_util.direct_fp_salt_lo;
const ensure_len_uninit = gb_sym_util.ensure_len_uninit;
const max_small_group = gb_sym_util.max_small_group;

const apply_cell_perm = DirectSym.apply_cell_perm;
const min_orbit_acc = DirectSym.min_orbit_acc;
const FlatAcc = DirectSym.FlatAcc;
const min_orbit_acc_flat_add = DirectSym.min_orbit_acc_flat_add;
const min_orbit_acc_flat = DirectSym.min_orbit_acc_flat;
const FlatDeltaState = DirectSym.FlatDeltaState;

pub inline fn flat_apply_delta_slot(
    self: *DirectSym,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    si: usize,
    sl: packed_row.LeafId,
    tl: packed_row.LeafId,
    st: *FlatDeltaState,
) value.Error!void {
    assert(plan.flat_active);
    assert(si < schema.total_slots);
    assert(sl != tl);
    st.changed_mask |= @as(u64, 1) << @intCast(schema.slot_var_idx[si]);
    packed_row.slot_mask_set(&st.dmask, si);
    const src: *const FlatAcc = if (st.has_work)
        &self.orbit_work_flat
    else
        &self.orbit_parent_flat;
    if (try self.flat_apply_slot_delta_core(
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

pub fn packed_orbit_delta_flat(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
) value.Error!PackedOrbitDelta {
    const m: usize = self.small_m;
    assert(plan.flat_active);
    assert(m >= 2);
    assert(s_slots.len == schema.total_slots);
    assert(t_slots.len == s_slots.len);
    if (self.orbit_parent_sid != sid or self.orbit_parent_level != self.orbit_level_epoch) {
        self.lazy.prefixes.clearRetainingCapacity();
        try self.flat_step_parent_acc(gpa, schema, plan, lsym, s_slots);
        self.orbit_parent_min_fp = min_orbit_acc_flat(&self.orbit_parent_flat, m);
        self.orbit_parent_sid = sid;
        self.orbit_parent_level = self.orbit_level_epoch;
    } else {
        try self.ensure_term_cache(gpa, plan.m_pad);
    }
    self.lazy.in_delta = true;
    defer self.lazy.in_delta = false;
    var st: FlatDeltaState = .{};
    var s_base: usize = 0;
    while (s_base + 8 <= s_slots.len) : (s_base += 8) {
        const va: @Vector(8, u32) = s_slots[s_base..][0..8].*;
        const vb: @Vector(8, u32) = t_slots[s_base..][0..8].*;
        var diff: u8 = @bitCast(va != vb);
        while (diff != 0) {
            const si = s_base + @ctz(diff);
            diff &= diff - 1;
            try self.flat_apply_delta_slot(schema, plan, lsym, si, s_slots[si], t_slots[si], &st);
        }
    }
    while (s_base < s_slots.len) : (s_base += 1) {
        const sl = s_slots[s_base];
        const tl = t_slots[s_base];
        if (sl != tl) {
            try self.flat_apply_delta_slot(schema, plan, lsym, s_base, sl, tl, &st);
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
    src: *const Source,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    sid: u32,
    s_slots: []const packed_row.LeafId,
    t_slots: []const packed_row.LeafId,
) value.Error!PackedOrbitDelta {
    const gpa = src.gpa;
    assert(self.lazy.source == null);
    self.lazy.source = src;
    defer self.lazy.source = null;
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

pub fn mark_changed_var_slots(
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
    src: *const Source,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    slots: []const packed_row.LeafId,
) value.Error!value.Fp128 {
    const gpa = src.gpa;
    assert(self.lazy.source == null);
    self.lazy.source = src;
    defer self.lazy.source = null;
    const m: usize = self.small_m;
    assert(m >= 2);
    assert(m == plan.m);
    assert(slots.len == schema.total_slots);
    if (plan.flat_active) {
        var facc: FlatAcc = undefined;
        try self.flat_full_acc(schema, plan, null, slots, &facc);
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

pub fn flat_stationary_acc(self: *const DirectSym) value.Fp128 {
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

fn eval_flat_perm_ranks(
    self: *DirectSym,
    perm_cells: []const gb_sym_util.PermCell,
    fwd: *[general_bfs.max_sym_elems]u8,
    p_used: u32,
    moving_mask: u64,
) value.Fp128 {
    assert(p_used >= 1);
    assert(self.fp_buf.items.len == self.flat_nodes.items.len);
    var best_acc: value.Fp128 = .{
        .lo = std.math.maxInt(u64),
        .hi = std.math.maxInt(u64),
    };
    var fixed_acc: value.Fp128 = .zero;
    var rank: u32 = 0;
    while (rank < p_used) : (rank += 1) {
        var rem = rank;
        for (perm_cells) |pc| {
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

pub fn solve_flat_canonical_fp(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    used_mask: u64,
    pool: ?*const value.ValuePool,
    schema: ?*const packed_row.PackedSchema,
    slots: ?[]const packed_row.LeafId,
) BfsError!?value.Fp128 {
    assert(self.block_count > 0);
    assert(self.flat_roots.items.len > 0);
    const color = &self.color_buf;
    const order = &self.order_buf;
    try self.refine_colors(gpa, used_mask, color, order);
    const fwd = &self.fwd_buf;
    @memset(fwd[0..self.elem_count], 0);
    const perm_cells = &self.perm_cells_buf;
    var n_perm: usize = 0;
    const p_orig = self.build_perm_cells(used_mask, color, order, fwd, perm_cells, &n_perm);
    if (p_orig > 256) return null;
    const p_used = gb_dsym_cert.certify_interchangeable_cells(
        self,
        pool,
        schema,
        slots,
        perm_cells,
        &n_perm,
        fwd,
        p_orig,
    );
    try ensure_len_uninit(gpa, &self.fp_buf, self.flat_nodes.items.len);
    var moving_mask: u64 = 0;
    if (p_used > 1) {
        for (perm_cells[0..n_perm]) |pc| {
            for (pc.src[0..pc.len]) |ei| moving_mask |= @as(u64, 1) << @intCast(ei);
        }
        if (moving_mask != 0) try self.build_moving_nodes(gpa, moving_mask);
    }
    return eval_flat_perm_ranks(self, perm_cells[0..n_perm], fwd, p_used, moving_mask);
}

pub fn canonical_fp_flat(
    self: *DirectSym,
    checker: anytype,
    r: []const ValueId,
) value.Error!?value.Fp128 {
    assert(r.len == checker.n);
    assert(self.block_count > 0);
    const used_mask = (try self.flatten_row(checker, r)) orelse return null;
    return solve_flat_canonical_fp(
        self,
        checker.gpa,
        used_mask,
        &checker.env.pool,
        null,
        null,
    );
}
