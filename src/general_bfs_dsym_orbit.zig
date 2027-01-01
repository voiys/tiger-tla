//! Direct symmetry orbit computation over unpacked values.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const no_parent = fpset_mod.no_parent;
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;
const var_term128 = fast_fpset_mod.var_term128;
const fp128_add = fast_fpset_mod.fp128_add;
const fp128_delta = fast_fpset_mod.fp128_delta;
const mix128 = fast_fpset_mod.mix128;

const gb_checker = @import("general_bfs_checker.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const PackedSymPlan = gb_psym.PackedSymPlan;
const OrbFrame = gb_sym_util.OrbFrame;
const OrbRes = gb_sym_util.OrbRes;
const PackedOrbRes = gb_sym_util.PackedOrbRes;
const WorkerLocalSym = gb_sym_util.WorkerLocalSym;
const direct_fp_salt_hi = gb_sym_util.direct_fp_salt_hi;
const direct_fp_salt_lo = gb_sym_util.direct_fp_salt_lo;
const ensure_len_uninit = gb_sym_util.ensure_len_uninit;
const max_flat_nodes = gb_sym_util.max_flat_nodes;
const max_small_group = gb_sym_util.max_small_group;
const orbit_sym_tag = gb_sym_util.orbit_sym_tag;

const ordered_salts = DirectSym.ordered_salts;
const ordered_init = DirectSym.ordered_init;
const UnorderedOrbAcc = DirectSym.UnorderedOrbAcc;

pub inline fn orb_res_slice(self: *const DirectSym, r: OrbRes) [*]const value.Fp128 {
    assert(r.is_sym);
    assert(self.small_m >= 2);
    if ((r.fp_off & orbit_sym_tag) != 0) {
        return &self.small_elem_fps[r.fp_off & ~orbit_sym_tag];
    }
    return self.orb_fp_stk.items.ptr + r.fp_off;
}

pub inline fn compute_ordered_orbs(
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
            const vp = orb_res_slice(self, kr);
            for (0..m) |p| {
                lo[p] = mix64(lo[p] ^ vp[p].lo ^ s.lo);
                hi[p] = mix64_b(hi[p] ^ vp[p].hi ^ s.hi);
            }
        }
    }
    for (0..m) |p| out[p] = .{ .lo = lo[p] | 1, .hi = hi[p] | 1 };
}

pub fn orb_compute_ordered(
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

pub inline fn mix_set_elem(fp: value.Fp128) struct { lo: u64, hi: u64 } {
    return .{ .lo = mix64(fp.lo ^ 0x5345_5431), .hi = mix64_b(fp.hi ^ 0x5345_5432) };
}

pub inline fn mix_fcn_pair(kf: value.Fp128, vf: value.Fp128) struct { lo: u64, hi: u64 } {
    return .{
        .lo = mix64(kf.lo ^ std.math.rotl(u64, vf.lo, 23) ^ 0x4643_4E31),
        .hi = mix64_b(kf.hi ^ std.math.rotl(u64, vf.hi, 37) ^ 0x4643_4E32),
    };
}

inline fn orb_add_block_table(
    self: *const DirectSym,
    acc: *UnorderedOrbAcc,
    m: usize,
    e: u32,
    mlo_t: *const [4]u64,
    mhi_t: *const [4]u64,
    add_t: *const [4]u128,
) void {
    assert(m <= max_small_group);
    assert(e < self.elem_count);
    const imgs = &self.small_elem_img[e];
    for (0..m) |p| {
        const j = imgs[p];
        acc.sums[p] +%= add_t[j];
        acc.x_lo[p] ^= mlo_t[j];
        acc.x_hi[p] ^= mhi_t[j];
    }
}

pub fn orb_compute_set(
    self: *const DirectSym,
    kids: []const OrbRes,
    out: *[max_small_group]value.Fp128,
) void {
    const m: usize = self.small_m;
    assert(m >= 2);
    assert(m <= max_small_group);
    assert(kids.len > 0);
    var acc = UnorderedOrbAcc.init(m);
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
            orb_add_block_table(self, &acc, m, e, &mlo_t, &mhi_t, &add_t);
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

inline fn orb_fcn_add_sym_const(
    self: *const DirectSym,
    acc: *UnorderedOrbAcc,
    m: usize,
    e: u32,
    fixed_fp: value.Fp128,
    comptime sym_is_key: bool,
) void {
    const b = self.elem_block[e];
    const boff = self.block_off[b];
    const blen = self.block_len[b];
    assert(blen <= 4);
    assert(m <= max_small_group);
    var mlo_t: [4]u64 = undefined;
    var mhi_t: [4]u64 = undefined;
    var add_t: [4]u128 = undefined;
    for (0..blen) |j| {
        const ef = self.elem_fps[boff + j];
        const mx = if (sym_is_key) mix_fcn_pair(ef, fixed_fp) else mix_fcn_pair(fixed_fp, ef);
        mlo_t[j] = mx.lo;
        mhi_t[j] = mx.hi;
        add_t[j] = (@as(u128, mx.hi) << 64) | mx.lo;
    }
    orb_add_block_table(self, acc, m, e, &mlo_t, &mhi_t, &add_t);
}

pub fn orb_compute_fcn(
    self: *const DirectSym,
    kids: []const OrbRes,
    out: *[max_small_group]value.Fp128,
) void {
    const m: usize = self.small_m;
    assert(m >= 2);
    assert(m <= max_small_group);
    assert(kids.len >= 2);
    assert((kids.len & 1) == 0);
    var acc = UnorderedOrbAcc.init(m);
    const half = kids.len / 2;
    for (kids[0..half], kids[half..kids.len]) |kr, vr| {
        if (!kr.is_sym and !vr.is_sym) {
            const mx = mix_fcn_pair(kr.const_fp, vr.const_fp);
            acc.add_const(mx.lo, mx.hi);
        } else if (kr.is_sym and !vr.is_sym) {
            if ((kr.fp_off & orbit_sym_tag) != 0) {
                orb_fcn_add_sym_const(self, &acc, m, kr.fp_off & ~orbit_sym_tag, vr.const_fp, true);
            } else {
                const kp = orb_res_slice(self, kr);
                for (0..m) |p| {
                    const mx = mix_fcn_pair(kp[p], vr.const_fp);
                    acc.add_lane(p, mx.lo, mx.hi);
                }
            }
        } else if (!kr.is_sym and vr.is_sym) {
            if ((vr.fp_off & orbit_sym_tag) != 0) {
                orb_fcn_add_sym_const(
                    self,
                    &acc,
                    m,
                    vr.fp_off & ~orbit_sym_tag,
                    kr.const_fp,
                    false,
                );
            } else {
                const vp = orb_res_slice(self, vr);
                for (0..m) |p| {
                    const mx = mix_fcn_pair(kr.const_fp, vp[p]);
                    acc.add_lane(p, mx.lo, mx.hi);
                }
            }
        } else {
            const kp = orb_res_slice(self, kr);
            const vp = orb_res_slice(self, vr);
            for (0..m) |p| {
                const mx = mix_fcn_pair(kp[p], vp[p]);
                acc.add_lane(p, mx.lo, mx.hi);
            }
        }
    }
    acc.finish_all(m, @as(u64, half), 13, 29, 43, out[0..m]);
}

pub fn orb_pop_compound(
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

pub fn orb_expand_node(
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

pub fn orb_eval_value(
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

pub inline fn min_orbit_acc(acc: *const [max_small_group]value.Fp128, m: usize) value.Fp128 {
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
            const vp = orb_res_slice(self, orb);
            for (0..m) |p| {
                const term = var_term128(@intCast(v_idx), vp[p]);
                acc[p] = fp128_add(acc[p], term);
            }
        }
    }
    return min_orbit_acc(&acc, m);
}

pub fn seed_orbit_parent_var(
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
        const vp = orb_res_slice(self, orb);
        for (0..m) |p| {
            const term = var_term128(@intCast(v_idx), vp[p]);
            const prev = if (delta) dst[p] else value.Fp128.zero;
            dst[p] = term;
            self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
        }
    }
    return true;
}

pub fn seed_orbit_parent(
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
    assert(s.len == checker.n);
    assert(t.len == checker.n);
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
            const vp = orb_res_slice(self, orb);
            for (0..m) |p| {
                const nt = var_term128(@intCast(v_idx), vp[p]);
                acc[p] = fp128_delta(acc[p], old[p], nt);
            }
        }
    }
    return min_orbit_acc(&acc, m);
}

pub inline fn packed_orb_slice(
    self: *const DirectSym,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    r: PackedOrbRes,
) [*]const value.Fp128 {
    _ = lsym;
    assert(r.src != .const_fp);
    assert(self.small_m >= 2);
    assert(self.small_m == plan.m);
    return switch (r.src) {
        .sym_elem => &self.small_elem_fps[r.off],
        .lazy => unreachable,
        .tmp_stk => self.packed_orb_fps.items.ptr + r.off,
        .const_fp => unreachable,
    };
}

pub inline fn packed_leaf_orb(
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    lid: packed_row.LeafId,
) PackedOrbRes {
    assert(plan.active);
    assert(lid != packed_row.leaf_none);
    const o = if ((lid & packed_row.local_leaf_bit) != 0) blk: {
        const ls = lsym orelse unreachable;
        const li: usize = lid & packed_row.leaf_idx_mask;
        const is_ephem = (lid & packed_row.ephem_leaf_bit) != 0;
        break :blk if (is_ephem) ls.ephem_orbs.items[li] else ls.orbs.items[li];
    } else plan.leaf_orbs.items[lid];
    return @import("general_bfs_psym_lazy.zig").descriptor(o, lid);
}

pub fn packed_eval_bitset_const(
    plan: *const PackedSymPlan,
    u_off: u32,
    words: []const packed_row.LeafId,
) PackedOrbRes {
    const m: usize = plan.m;
    assert(m >= 2);
    assert(words.len <= packed_row.max_bitset_words);
    var acc = UnorderedOrbAcc.init(m);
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

pub fn packed_eval_bitset_sym(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    plan: *const PackedSymPlan,
    u_off: u32,
    words: []const packed_row.LeafId,
) BfsError!PackedOrbRes {
    const m: usize = plan.m;
    assert(m >= 2);
    assert(m <= max_small_group);
    assert(words.len <= packed_row.max_bitset_words);
    var acc = UnorderedOrbAcc.init(m);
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
