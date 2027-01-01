//! Direct symmetry color refinement, cell permutations and flat fingerprints.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;
const var_term128 = fast_fpset_mod.var_term128;
const fp128_add = fast_fpset_mod.fp128_add;
const mix128 = fast_fpset_mod.mix128;

const gb_checker = @import("general_bfs_checker.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const max_sym_elems = general_bfs.max_sym_elems;
const FlatNode = gb_sym_util.FlatNode;
const OrbRes = gb_sym_util.OrbRes;
const OrbitSlot = gb_sym_util.OrbitSlot;
const PermCell = gb_sym_util.PermCell;
const direct_fp_salt_hi = gb_sym_util.direct_fp_salt_hi;
const direct_fp_salt_lo = gb_sym_util.direct_fp_salt_lo;
const ensure_len_uninit = gb_sym_util.ensure_len_uninit;
const max_perm_cells = gb_sym_util.max_perm_cells;
const max_small_elems = gb_sym_util.max_small_elems;
const max_small_group = gb_sym_util.max_small_group;
const orbit_cache_size = gb_sym_util.orbit_cache_size;
const orbit_sym_tag = gb_sym_util.orbit_sym_tag;
const sat_factorial = gb_sym_util.sat_factorial;

inline fn refine_top_down_fcn(
    nodes: []const FlatNode,
    nh: []const u64,
    ctxs: []u64,
    chs: []const u32,
    nd: FlatNode,
    rev: usize,
    pctx: u64,
) void {
    assert(nd.kind == .fcn);
    assert((nd.child_len & 1) == 0);
    const half = nd.child_len / 2;
    const ks = chs[nd.child_start .. nd.child_start + half];
    const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
    for (ks, vs) |kc, vc| {
        if (nodes[kc].kind != .const_val) {
            ctxs[kc] = mix64(
                pctx ^ mix64(0x464B_0001 ^ nh[vc] ^ std.math.rotl(u64, nh[rev], 13)),
            );
        }
        if (nodes[vc].kind != .const_val) {
            ctxs[vc] = mix64(
                pctx ^ mix64(0x4656_0002 ^ nh[kc] ^ std.math.rotl(u64, nh[rev], 29)),
            );
        }
    }
}

pub fn refine_top_down(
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
                    if (nodes[c].kind == .const_val) continue;
                    const km = @as(u64, k) *% 0x9E37_79B9_7F4A_7C15;
                    ctxs[c] = mix64(pctx ^ mix64(0x5455_5001 ^ km ^ nh[rev]));
                }
            },
            .record => {
                const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
                const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
                for (rc, rf) |c, fd| {
                    if (nodes[c].kind == .const_val) continue;
                    const fm = @as(u64, fd) *% 0x9E37_79B9_7F4A_7C15;
                    ctxs[c] = mix64(pctx ^ mix64(0x5245_4301 ^ fm ^ nh[rev]));
                }
            },
            .set_enum => {
                const sc = mix64(0x5345_5401 ^ nh[rev]);
                for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                    if (nodes[c].kind == .const_val) continue;
                    ctxs[c] = mix64(pctx ^ sc);
                }
            },
            .fcn => refine_top_down_fcn(nodes, nh, ctxs, chs, nd, rev, pctx),
        }
    }
}

pub fn elem_key_less(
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

pub fn same_elem_key(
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

pub fn sort_and_recolor_blocks(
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

pub fn refine_colors(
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

pub fn build_perm_cells(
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

pub fn apply_cell_perm(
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

pub fn fp_flat_ordered(self: *const DirectSym, nd: FlatNode) value.Fp128 {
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

pub inline fn eval_flat_node_permuted(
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

pub fn fp_flat_permuted(self: *DirectSym, fwd: *const [max_sym_elems]u8) value.Fp128 {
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

pub fn build_moving_nodes(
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
    try self.moving_idx.ensureTotalCapacity(gpa, nodes.len);
    try self.moving_roots.ensureTotalCapacity(gpa, self.flat_roots.items.len);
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
        if (mv != 0) self.moving_idx.appendAssumeCapacity(@intCast(i));
    }
    for (self.flat_roots.items, 0..) |root_idx, v_idx| {
        if (self.moving_flags.items[root_idx] != 0) {
            self.moving_roots.appendAssumeCapacity(@intCast(v_idx));
        }
    }
}

pub fn fp_flat_permuted_subset(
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

pub fn ensure_orbit_cache(self: *DirectSym, gpa: std.mem.Allocator) BfsError!void {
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

pub inline fn orbit_epoch(self: *const DirectSym, pool: *const value.ValuePool, id: ValueId) u64 {
    assert(id != none);
    assert(self.orbit_level_epoch > 0);
    if (!value.ValuePool.is_scratch(id)) return 1;
    if (pool.curr_entries > 0 and (id & ~value.scratch_bit) < pool.curr_entries) {
        return 2 +% (self.orbit_level_epoch << 1);
    }
    return (@as(u64, 1) << 63) | ((self.orbit_level_epoch << 32) ^ pool.scratch_epoch);
}

pub inline fn orbit_slot_idx(id: ValueId) usize {
    assert(id != none);
    comptime assert(std.math.isPowerOfTwo(orbit_cache_size));
    const shift = 32 - @ctz(@as(u32, orbit_cache_size));
    comptime assert(std.math.maxInt(u32) >> shift == orbit_cache_size - 1);
    return (id *% 0x9E37_79B1) >> shift;
}

pub inline fn orb_res_fp(self: *const DirectSym, r: OrbRes, p: usize) value.Fp128 {
    assert(p < self.small_m);
    if (!r.is_sym) return r.const_fp;
    if ((r.fp_off & orbit_sym_tag) != 0) {
        return self.small_elem_fps[r.fp_off & ~orbit_sym_tag][p];
    }
    return self.orb_fp_stk.items[r.fp_off + p];
}

pub fn orb_try_fast(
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

pub fn orb_store_cache(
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

pub inline fn ordered_salts(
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

pub inline fn ordered_init(is_tup: bool, len: usize) struct { lo: u64, hi: u64 } {
    const base_lo: u64 = if (is_tup) 0x5455_504C_4500_0000 else 0x5245_434F_5244_0000;
    const base_hi: u64 = if (is_tup) 0x5455_504C_4511_1111 else 0x5245_434F_5244_1111;
    return .{
        .lo = mix64(base_lo ^ @as(u64, len)),
        .hi = mix64_b(base_hi ^ (@as(u64, len) << 7)),
    };
}
