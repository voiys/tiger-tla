//! Syntactic interchangeable-atom certifier for direct-symmetry flat canonicalization.
//!
//! If every occurrence of every atom in a post-refinement permutation cell `C` appears solely
//! as a direct key of `.fcn` nodes covering all of `C` with syntactically provably identical
//! payloads, then all `|C|!` permutations of `C` produce bit-identical `Fp128` fingerprints
//! for every perm assignment of the remaining cells. Such cells can be fixed in sorted order.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const gb_dsym = @import("general_bfs_dsym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const DirectSym = gb_dsym.DirectSym;
const FlatNode = gb_sym_util.FlatNode;
const PermCell = gb_sym_util.PermCell;
const max_perm_cells = gb_sym_util.max_perm_cells;
const max_sym_elems = general_bfs.max_sym_elems;
const invalid = intern.invalid_id;

/// Tag values stored in `FlatNode.meta_start` for `.const_val` nodes to certify exact identity.
pub const const_key_none: u32 = 0;
pub const const_key_vid: u32 = 1;
pub const const_key_base_leaf: u32 = 2;
pub const const_key_packed_bit: u32 = 0x8000_0000;

fn scalar_vid_eq(pool: *const value.ValuePool, va: value.ValueId, vb: value.ValueId) bool {
    assert(va != value.none);
    assert(vb != value.none);
    if (va == vb) return true;
    const ea = pool.get(va);
    const eb = pool.get(vb);
    if (ea.tag != eb.tag) return false;
    return switch (ea.tag) {
        .bool_v, .int_v => ea.i == eb.i,
        .str_v => ea.a == eb.a,
        .model_v => ea.a == eb.a and ea.b == eb.b,
        .interval => ea.i == eb.i and pool.interval_hi(va) == pool.interval_hi(vb),
        .tuple, .record, .fcn => ea.n == 0 and eb.n == 0,
        .set_enum => ea.b == 0 and eb.b == 0 and ea.n == 0 and eb.n == 0,
        else => false,
    };
}

fn const_nodes_provably_eq(
    na: FlatNode,
    nb: FlatNode,
    pool: ?*const value.ValuePool,
    schema: ?*const packed_row.PackedSchema,
    slots: ?[]const packed_row.LeafId,
) bool {
    assert(na.kind == .const_val);
    assert(nb.kind == .const_val);
    if (!na.fp.eql(nb.fp)) return false;
    if (na.meta_start == const_key_none or nb.meta_start == const_key_none) return false;
    if (na.meta_start == const_key_vid and nb.meta_start == const_key_vid) {
        if (na.child_start == nb.child_start) return true;
        if (pool) |p| return scalar_vid_eq(p, na.child_start, nb.child_start);
        return false;
    }
    if (na.meta_start == const_key_base_leaf and nb.meta_start == const_key_base_leaf) {
        return na.child_start == nb.child_start;
    }
    if ((na.meta_start & const_key_packed_bit) != 0 and
        na.meta_start == nb.meta_start and na.child_len == nb.child_len)
    {
        const sc = schema orelse return false;
        const sl = slots orelse return false;
        const a_sl = sl[na.child_start..][0..na.child_len];
        const b_sl = sl[nb.child_start..][0..nb.child_len];
        if (!std.mem.eql(packed_row.LeafId, a_sl, b_sl)) return false;
        for (a_sl, 0..) |lid, off| {
            if (!sc.slot_is_raw[na.child_start + off] and !packed_row.is_base_leaf(lid)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

/// Iterative bounded syntactic equivalence of two flat subtrees (no fingerprint-only trust).
pub fn flat_node_provably_eq(
    dsym: *const DirectSym,
    pool: ?*const value.ValuePool,
    schema: ?*const packed_row.PackedSchema,
    slots: ?[]const packed_row.LeafId,
    a0: u32,
    b0: u32,
) bool {
    const nodes = dsym.flat_nodes.items;
    assert(a0 < nodes.len);
    assert(b0 < nodes.len);
    if (a0 == b0) return true;
    const chs = dsym.flat_children.items;
    const meta = dsym.flat_meta.items;
    const Pair = struct { a: u32, b: u32 };
    var stk: [32]Pair = undefined;
    var sp: usize = 1;
    stk[0] = .{ .a = a0, .b = b0 };
    while (sp > 0) {
        sp -= 1;
        const pair = stk[sp];
        if (pair.a == pair.b) continue;
        const na = nodes[pair.a];
        const nb = nodes[pair.b];
        if (na.kind != nb.kind) return false;
        switch (na.kind) {
            .const_val => if (!const_nodes_provably_eq(na, nb, pool, schema, slots)) return false,
            .sym_elem => if (na.elem_idx != nb.elem_idx) return false,
            .tuple, .set_enum, .fcn, .record => {
                if (na.child_len != nb.child_len) return false;
                if (na.kind == .record) {
                    const ma = meta[na.meta_start..][0..na.child_len];
                    const mb = meta[nb.meta_start..][0..nb.child_len];
                    if (!std.mem.eql(u32, ma, mb)) return false;
                }
                if (sp + na.child_len > stk.len) return false;
                for (0..na.child_len) |k| {
                    stk[sp] = .{
                        .a = chs[na.child_start + k],
                        .b = chs[nb.child_start + k],
                    };
                    sp += 1;
                }
            },
        }
    }
    return true;
}

const CellMap = struct {
    cell_of: [max_sym_elems]u8 = @splat(0xFF),
    pos_of: [max_sym_elems]u8 = @splat(0),
    alive_mask: u8 = 0,
    n_perm: usize = 0,

    inline fn disq(self: *CellMap, ci: usize) void {
        assert(ci < self.n_perm);
        assert(self.n_perm <= max_perm_cells);
        self.alive_mask &= ~(@as(u8, 1) << @intCast(ci));
    }

    inline fn is_alive(self: *const CellMap, ci: usize) bool {
        assert(ci < self.n_perm);
        assert(self.n_perm <= max_perm_cells);
        return (self.alive_mask & (@as(u8, 1) << @intCast(ci))) != 0;
    }

    inline fn mark_disq(self: *CellMap, nd: FlatNode) void {
        assert(self.n_perm <= max_perm_cells);
        if (nd.kind != .sym_elem) return;
        assert(nd.elem_idx < max_sym_elems);
        const ci = self.cell_of[nd.elem_idx];
        if (ci != 0xFF) self.disq(ci);
    }
};

fn scan_fcn_node(
    dsym: *const DirectSym,
    nd: FlatNode,
    pool: ?*const value.ValuePool,
    schema: ?*const packed_row.PackedSchema,
    slots: ?[]const packed_row.LeafId,
    perm_cells: *const [max_perm_cells]PermCell,
    cm: *CellMap,
) void {
    assert(nd.kind == .fcn);
    assert((nd.child_len & 1) == 0);
    const nodes = dsym.flat_nodes.items;
    const chs = dsym.flat_children.items;
    const half = nd.child_len / 2;
    const ks = chs[nd.child_start .. nd.child_start + half];
    const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
    var seen: [max_perm_cells]u8 = @splat(0);
    var rep: [max_perm_cells]u32 = @splat(invalid);
    for (ks, vs) |kc, vc| {
        cm.mark_disq(nodes[vc]);
        const kn = nodes[kc];
        if (kn.kind != .sym_elem) continue;
        const ci = cm.cell_of[kn.elem_idx];
        if (ci == 0xFF or !cm.is_alive(ci)) continue;
        const bit: u8 = @as(u8, 1) << @intCast(cm.pos_of[kn.elem_idx]);
        if ((seen[ci] & bit) != 0) {
            cm.disq(ci);
            continue;
        }
        seen[ci] |= bit;
        if (rep[ci] == invalid) {
            rep[ci] = vc;
        } else if (!flat_node_provably_eq(dsym, pool, schema, slots, rep[ci], vc)) {
            cm.disq(ci);
        }
    }
    for (0..cm.n_perm) |ci| {
        const full: u8 = (@as(u8, 1) << @intCast(perm_cells[ci].len)) - 1;
        if (seen[ci] != 0 and seen[ci] != full) cm.disq(ci);
    }
}

/// Drops provably interchangeable cells from `perm_cells[0..n_perm.*]`, fixes their `fwd`
/// mapping in sorted order, and returns the reduced permutation count `<= p_used`.
pub fn certify_interchangeable_cells(
    dsym: *const DirectSym,
    pool: ?*const value.ValuePool,
    schema: ?*const packed_row.PackedSchema,
    slots: ?[]const packed_row.LeafId,
    perm_cells: *[max_perm_cells]PermCell,
    n_perm: *usize,
    fwd: *[max_sym_elems]u8,
    p_used: u32,
) u32 {
    assert(p_used >= 1);
    assert(n_perm.* <= max_perm_cells);
    if (p_used <= 1 or n_perm.* == 0) return p_used;
    const full_alive: u8 = if (n_perm.* == 8) 0xFF else (@as(u8, 1) << @intCast(n_perm.*)) - 1;
    var cm: CellMap = .{ .n_perm = n_perm.*, .alive_mask = full_alive };
    for (perm_cells[0..n_perm.*], 0..) |pc, ci| {
        for (pc.src[0..pc.len], 0..) |ei, j| {
            cm.cell_of[ei] = @intCast(ci);
            cm.pos_of[ei] = @intCast(j);
        }
    }
    const nodes = dsym.flat_nodes.items;
    const chs = dsym.flat_children.items;
    for (dsym.flat_roots.items) |r| cm.mark_disq(nodes[r]);
    if (cm.alive_mask == 0) return p_used;
    for (nodes) |nd| {
        switch (nd.kind) {
            .const_val, .sym_elem => continue,
            .tuple, .record, .set_enum => {
                for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                    cm.mark_disq(nodes[c]);
                }
            },
            .fcn => scan_fcn_node(dsym, nd, pool, schema, slots, perm_cells, &cm),
        }
        if (cm.alive_mask == 0) return p_used;
    }
    var new_n: usize = 0;
    var reduced: u32 = p_used;
    for (0..n_perm.*) |ci| {
        const pc = perm_cells[ci];
        if (!cm.is_alive(ci)) {
            perm_cells[new_n] = pc;
            new_n += 1;
        } else {
            for (pc.src[0..pc.len], 0..) |ei, j| fwd[ei] = pc.dst_start + @as(u8, @intCast(j));
            const fac: u32 = switch (pc.len) {
                2 => 2,
                3 => 6,
                4 => 24,
                5 => 120,
                else => unreachable,
            };
            assert(reduced % fac == 0);
            reduced /= fac;
        }
    }
    n_perm.* = new_n;
    return reduced;
}
