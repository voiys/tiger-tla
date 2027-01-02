//! Direct symmetry orbit evaluation over packed rows and flat term mixing.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const packed_row = @import("packed_row.zig");
const pr_types = @import("packed_row_types.zig");
const value = @import("value.zig");
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;
const fp128_add = fast_fpset_mod.fp128_add;
const mix128 = fast_fpset_mod.mix128;

const gb_dsym = @import("general_bfs_dsym.zig");
const gb_psym = @import("general_bfs_psym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const PackedSymPlan = gb_psym.PackedSymPlan;
const PackedOrbFrame = gb_sym_util.PackedOrbFrame;
const PackedOrbRes = gb_sym_util.PackedOrbRes;
const WorkerLocalSym = gb_sym_util.WorkerLocalSym;
const max_small_group = gb_sym_util.max_small_group;

const term_cache_size = DirectSym.term_cache_size;
const term_cache_mask = DirectSym.term_cache_mask;
const TermCacheKey = DirectSym.TermCacheKey;
const UnorderedOrbAcc = DirectSym.UnorderedOrbAcc;
const mix_fcn_pair = DirectSym.mix_fcn_pair;
const lazy = @import("general_bfs_psym_lazy.zig");
const packed_eval_bitset_const = DirectSym.packed_eval_bitset_const;
const FlatV4 = DirectSym.FlatV4;
const FlatAcc = DirectSym.FlatAcc;
const flat_rot_a = DirectSym.flat_rot_a;
const flat_rot_b = DirectSym.flat_rot_b;
const FlatV4Pair = DirectSym.FlatV4Pair;
const FlatPmPtrs = DirectSym.FlatPmPtrs;
const flat_add_one_slice = DirectSym.flat_add_one_slice;

pub fn packed_eval_bitset(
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

pub fn packed_compute_ordered_const(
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

pub fn packed_compute_ordered(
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

pub fn packed_compute_fcn_const(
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

pub fn packed_compute_fcn(
    self: *const DirectSym,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    node_idx: u16,
    kids: []const PackedOrbRes,
    out: *[max_small_group]value.Fp128,
) void {
    const m: usize = self.small_m;
    const k_off = plan.node_meta_off[node_idx];
    assert(m >= 2);
    assert(m <= max_small_group);
    assert(kids.len > 0);
    var acc = UnorderedOrbAcc.init(m);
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

pub fn packed_eval_compound(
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

pub fn packed_eval_step_child(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    slots: []const packed_row.LeafId,
    stack: *[packed_row.max_shape_depth + 2]PackedOrbFrame,
    sp: *usize,
) value.Error!bool {
    assert(sp.* > 0);
    assert(sp.* <= stack.len);
    const fr = &stack[sp.* - 1];
    const nd = schema.nodes[fr.node_idx];
    assert(fr.next_child < nd.len);
    if (nd.uniform and schema.nodes[nd.child_node].kind == .leaf) {
        try self.packed_orb_res.ensureUnusedCapacity(gpa, nd.len);
        for (slots[fr.slot_base..][0..nd.len]) |lid| {
            self.packed_orb_res.appendAssumeCapacity(try lazy.raw(self, plan, lsym, lid));
        }
        fr.next_child = nd.len;
        return false;
    }
    const step = schema.child_at(fr.node_idx, fr.next_child);
    fr.next_child += 1;
    const cslot = fr.slot_base + step.rel_slot;
    const cnd = schema.nodes[step.child_node];
    if (cnd.kind == .leaf) {
        try self.packed_orb_res.append(gpa, try lazy.raw(self, plan, lsym, slots[cslot]));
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

pub fn packed_eval_node(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    plan: *const PackedSymPlan,
    lsym: ?*const WorkerLocalSym,
    root_idx: u16,
    slot_base: u16,
    slots: []const packed_row.LeafId,
) value.Error!PackedOrbRes {
    assert(schema.active);
    assert(plan.active);
    assert(root_idx < schema.nodes.len);
    assert(slot_base < slots.len);
    const nd0 = schema.nodes[root_idx];
    value.truncate_list(&self.packed_orb_res, 0);
    value.truncate_list(&self.packed_orb_fps, 0);
    if (nd0.kind == .leaf) return lazy.raw(self, plan, lsym, slots[slot_base]);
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

pub inline fn mix64_v4(x0: FlatV4) FlatV4 {
    comptime assert(@bitSizeOf(FlatV4) == 256);
    var x = x0;
    x = (x ^ (x >> @as(FlatV4, @splat(30)))) *% @as(FlatV4, @splat(0xBF58_476D_1CE4_E5B9));
    x = (x ^ (x >> @as(FlatV4, @splat(27)))) *% @as(FlatV4, @splat(0x94D0_49BB_1331_11EB));
    return x ^ (x >> @as(FlatV4, @splat(31)));
}

pub inline fn mix64_b_v4(x0: FlatV4) FlatV4 {
    comptime assert(@bitSizeOf(FlatV4) == 256);
    var x = x0;
    x = (x ^ (x >> @as(FlatV4, @splat(32)))) *% @as(FlatV4, @splat(0xD6E8_FEB8_6659_FD93));
    x = (x ^ (x >> @as(FlatV4, @splat(29)))) *% @as(FlatV4, @splat(0xA076_1D64_78BD_642F));
    return x ^ (x >> @as(FlatV4, @splat(32)));
}

pub inline fn flat_premix(fp: value.Fp128) value.Fp128 {
    comptime {
        assert(((flat_rot_a + flat_rot_b) & 1) == 1);
        assert(flat_rot_a > 0);
        assert(flat_rot_b > 0);
        assert(flat_rot_a != flat_rot_b);
    }
    const u = fp.lo ^ std.math.rotl(u64, fp.hi, flat_rot_a);
    const v = fp.hi ^ std.math.rotl(u64, u, flat_rot_b);
    return .{ .lo = u, .hi = v };
}

pub inline fn flat_term_premixed(basis: value.Fp128, pm: value.Fp128) value.Fp128 {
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

pub inline fn flat_v4_add(alo: FlatV4, ahi: FlatV4, blo: FlatV4, bhi: FlatV4) FlatV4Pair {
    comptime assert(@sizeOf(FlatV4) == 32);
    comptime assert(@bitSizeOf(u64) == 64);
    const nlo = alo +% blo;
    const carry = @select(u64, nlo < alo, @as(FlatV4, @splat(1)), @as(FlatV4, @splat(0)));
    return .{ .lo = nlo, .hi = ahi +% bhi +% carry };
}

pub inline fn flat_v4_sub(alo: FlatV4, ahi: FlatV4, blo: FlatV4, bhi: FlatV4) FlatV4Pair {
    comptime assert(@sizeOf(FlatV4) == 32);
    comptime assert(@bitSizeOf(u64) == 64);
    const nlo = alo -% blo;
    const borrow = @select(u64, alo < blo, @as(FlatV4, @splat(1)), @as(FlatV4, @splat(0)));
    return .{ .lo = nlo, .hi = ahi -% bhi -% borrow };
}

pub inline fn flat_add_const_all_from(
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

pub inline fn flat_add_const_all(acc: *FlatAcc, m_pad: usize, dlo: u64, dhi: u64) void {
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

pub inline fn min_orbit_acc_flat(acc: *const FlatAcc, m: usize) value.Fp128 {
    assert(m >= 2);
    assert(m <= max_small_group);
    assert(acc.lo.len == max_small_group);
    return min_orbit_acc_flat_add(acc, m, .zero);
}

pub inline fn flat_bitset_word_from(
    plan: *const PackedSymPlan,
    si: usize,
    bits: packed_row.LeafId,
    comptime is_sub: bool,
    src0: *const FlatAcc,
    dst: *FlatAcc,
) void {
    const m_pad: usize = plan.m_pad;
    assert(plan.flat_active);
    assert(m_pad >= 4);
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

pub inline fn flat_bitset_word(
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

pub inline fn packed_orb_pm_ptrs(
    self: *DirectSym,
    si: usize,
    r: PackedOrbRes,
) value.Error!FlatPmPtrs {
    assert(r.src != .const_fp);
    assert(self.small_m >= 2);
    return switch (r.src) {
        .sym_elem => .{
            .lo = &self.small_elem_pm_lo[r.off],
            .hi = &self.small_elem_pm_hi[r.off],
        },
        .lazy => lazy.premix(self, si, r.off),
        .const_fp, .tmp_stk => unreachable,
    };
}

pub fn ensure_term_cache(self: *DirectSym, gpa: std.mem.Allocator, m_pad: usize) BfsError!void {
    assert(m_pad >= 4);
    assert(m_pad <= max_small_group);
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

pub inline fn term_cache_idx(si: usize, lid: packed_row.LeafId) usize {
    comptime {
        assert(term_cache_size == 512);
        assert(pr_types.shard_id_shift == 24);
        assert(pr_types.local_leaf_bit == 0x8000_0000);
    }
    assert(si < packed_row.max_flat_slots);
    assert(lid != packed_row.leaf_none);
    const low: u32 = lid & pr_types.shard_slot_mask;
    const folded: u32 = low ^ (low >> 9) ^ (low >> 18);
    const ns: u32 = lid >> pr_types.shard_id_shift;
    // Map bit 31 (local/shard bit) to MSB (bit 8) and bijectively mix shard/ephem bits into 0..7.
    const ns_salt: u32 = ((ns & 0x80) << 1) | (((ns & 0x7F) *% 0x9D) & 0xFF);
    const h: u32 = (@as(u32, @intCast(si)) *% 0x0A5) ^ (folded *% 0x13B) ^ ns_salt;
    return @as(usize, h) & term_cache_mask;
}

pub inline fn term_leaf_epoch(self: *const DirectSym, lid: packed_row.LeafId) u16 {
    assert((lid & packed_row.ephem_leaf_bit) == 0);
    assert(self.term_local_epoch != 0);
    return if ((lid & packed_row.local_leaf_bit) == 0) 0 else self.term_local_epoch;
}
