//! Tier-2 static shape inference, sub-slot flattening, leaf interning, and packed-ID state rows.
//! Infers fixed variable shapes (scalars, fixed-domain functions, records, fixed tuples) after
//! Init, flattens them into compact `LeafId` (`u32`) rows, computes exact bit-for-bit `ValuePool`
//! 128-bit fingerprints directly over the flat row, and triggers sound fallback on shape changes.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Fp128 = value.Fp128;
const none = value.none;

pub const LeafId = u32;
pub const leaf_none: LeafId = 0xFFFF_FFFF;
pub const local_leaf_bit: LeafId = 0x8000_0000;
pub const ephem_leaf_bit: LeafId = 0x4000_0000;
pub const leaf_idx_mask: LeafId = 0x3FFF_FFFF;
pub const max_global_leaves: u32 = 1 << 24;
pub const max_local_leaves: u32 = 1 << 20;
pub const max_leaf_cache_entries: u32 = 131_072;
pub const max_flat_slots: u16 = 256;
pub const SlotMask = [4]u64;

pub const slot_mask_empty: SlotMask = .{ 0, 0, 0, 0 };
pub const slot_mask_all: SlotMask = .{
    std.math.maxInt(u64),
    std.math.maxInt(u64),
    std.math.maxInt(u64),
    std.math.maxInt(u64),
};

pub inline fn slot_mask_set(m: *SlotMask, si: usize) void {
    assert(si < max_flat_slots);
    assert(m.len == 4);
    m[si >> 6] |= (@as(u64, 1) << @intCast(si & 63));
}

pub inline fn slot_mask_has(m: SlotMask, si: usize) bool {
    assert(si < max_flat_slots);
    assert(m.len == 4);
    return (m[si >> 6] & (@as(u64, 1) << @intCast(si & 63))) != 0;
}

pub inline fn slot_mask_disjoint(a: SlotMask, b: SlotMask) bool {
    assert(a.len == 4);
    assert(b.len == 4);
    return ((a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3])) == 0;
}

pub inline fn slot_mask_is_all(m: SlotMask) bool {
    assert(m.len == 4);
    assert(@sizeOf(SlotMask) == 32);
    return (m[0] & m[1] & m[2] & m[3]) == std.math.maxInt(u64);
}

pub inline fn slot_mask_single(m: SlotMask) ?u16 {
    assert(m.len == 4);
    assert(@sizeOf(SlotMask) == 32);
    const total: u32 = @as(u32, @popCount(m[0])) + @as(u32, @popCount(m[1])) +
        @as(u32, @popCount(m[2])) + @as(u32, @popCount(m[3]));
    if (total != 1) return null;
    if (m[0] != 0) return @intCast(@ctz(m[0]));
    if (m[1] != 0) return @intCast(64 + @as(u16, @ctz(m[1])));
    if (m[2] != 0) return @intCast(128 + @as(u16, @ctz(m[2])));
    return @intCast(192 + @as(u16, @ctz(m[3])));
}

pub fn slot_mask_add_range(m: *SlotMask, start: usize, cnt: usize) void {
    assert(start + cnt <= max_flat_slots);
    assert(m.len == 4);
    var i: usize = 0;
    while (i < cnt) : (i += 1) slot_mask_set(m, start + i);
}

pub fn slot_mask_from_var_mask(schema: *const PackedSchema, vmask: u64) SlotMask {
    assert(schema.active);
    assert(schema.total_slots <= max_flat_slots);
    var out = slot_mask_empty;
    var rem = vmask;
    while (rem != 0) {
        const vi: usize = @intCast(@ctz(rem));
        rem &= rem - 1;
        if (vi >= schema.n_vars) continue;
        slot_mask_add_range(&out, schema.var_slot_start[vi], schema.var_slot_count[vi]);
    }
    return out;
}
pub const max_shape_nodes: u16 = 256;
pub const max_shape_depth: u8 = 3;
pub const max_dom_len: u16 = 64;
pub const max_rec_fields: u16 = 32;
pub const max_vars: u16 = 64;
pub const max_bitset_elems: u16 = 512;
pub const max_bitset_words: u16 = max_bitset_elems / 32;
pub const max_bitset_univs: u8 = 8;

pub const PackError = error{
    OutOfMemory,
    ShapeMismatch,
    LeafTableFull,
    EvalFailed,
};

pub const DomainKind = enum(u8) {
    int_range,
    perm_keys,
    rec_fields,
    tuple_idx,
};

pub const ShapeKind = enum(u8) {
    leaf,
    fixed_tuple,
    fixed_record,
    fixed_fcn,
    bitset_set,
};

/// Compact L1-resident hash slot mapping a record's `(shape_id, sorted field ValueIds)` to its
/// bitset index in a `BitsetUniv`. Avoids allocating temporary records in `ValuePool`.
pub const RecBitSlot = extern struct {
    hash: u32 = 0,
    vals_off: u32 = 0,
    bit_idx: u16 = BitsetUniv.bit_none,
    shape_id: u16 = 0,
    pad: u32 = 0,
};

pub const RecShape = struct {
    names: [8]StrId = .{0} ** 8,
    n_fields: u8 = 0,
};

comptime {
    assert(@sizeOf(RecBitSlot) == 16);
}

/// Immutable universe table for a `.bitset_set` variable (`v \in SUBSET U`, `1 <= |U| <= 512`).
pub const BitsetUniv = struct {
    univ_set: ValueId = none,
    elems: []ValueId = &.{},
    elem_fps: []Fp128 = &.{},
    fp_buckets: []u16 = &.{},
    fp_mask: usize = 0,
    perm_to_bit: []u16 = &.{},
    rec_shapes: []RecShape = &.{},
    rec_slots: []RecBitSlot = &.{},
    rec_vals: []ValueId = &.{},
    rec_mask: u32 = 0,

    pub const empty: BitsetUniv = .{};
    pub const bit_none: u16 = 0xFFFF;
    pub const rec_hash_seed: u32 = 0x811c9dc5;
    pub const rec_hash_prime: u32 = 0x01000193;

    pub inline fn hash_rec_vals(shape_id: u16, vals: []const ValueId) u32 {
        assert(vals.len >= 1 and vals.len <= 8);
        assert(rec_hash_prime == 0x01000193);
        var h: u32 = (rec_hash_seed ^ shape_id) *% rec_hash_prime;
        for (vals) |v| h = (h ^ v) *% rec_hash_prime;
        return h;
    }

    pub fn find_rec_shape(self: *const BitsetUniv, sorted_names: []const StrId) ?u16 {
        assert(sorted_names.len >= 1 and sorted_names.len <= 8);
        assert(self.rec_shapes.len <= max_bitset_elems);
        for (self.rec_shapes, 0..) |sh, idx| {
            if (sh.n_fields != sorted_names.len) continue;
            if (std.mem.eql(StrId, sh.names[0..sh.n_fields], sorted_names)) {
                return @intCast(idx);
            }
        }
        return null;
    }

    pub fn init(
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        univ_set: ValueId,
    ) value.Error!BitsetUniv {
        assert(univ_set != none and !ValuePool.is_scratch(univ_set));
        assert(pool.is_sorted_set(univ_set));
        const ks = pool.set_kids_slice(univ_set);
        assert(ks.len >= 1 and ks.len <= max_bitset_elems);
        const elems = try gpa.dupe(ValueId, ks);
        errdefer gpa.free(elems);
        const fps = try gpa.alloc(Fp128, elems.len);
        errdefer gpa.free(fps);
        var max_perm: u32 = 0;
        for (elems, 0..) |eid, idx| {
            assert(!ValuePool.is_scratch(eid));
            fps[idx] = try pool.value_fp(eid);
            if (eid > max_perm) max_perm = eid;
        }
        const cap_raw: usize = @max(elems.len * 4, 16);
        const cap = std.math.ceilPowerOfTwo(usize, cap_raw) catch return error.OutOfMemory;
        const buckets = try gpa.alloc(u16, cap);
        errdefer gpa.free(buckets);
        @memset(buckets, bit_none);
        const mask = cap - 1;
        for (fps, 0..) |fp, idx| {
            var pos: usize = @intCast(fp.lo & mask);
            while (buckets[pos] != bit_none) : (pos = (pos + 1) & mask) {}
            buckets[pos] = @intCast(idx);
        }
        var p2b: []u16 = &.{};
        if (max_perm < 65536) {
            p2b = try gpa.alloc(u16, @as(usize, max_perm) + 1);
            @memset(p2b, bit_none);
            for (elems, 0..) |eid, idx| p2b[eid] = @intCast(idx);
        }
        var univ: BitsetUniv = .{
            .univ_set = univ_set,
            .elems = elems,
            .elem_fps = fps,
            .fp_buckets = buckets,
            .fp_mask = mask,
            .perm_to_bit = p2b,
        };
        errdefer univ.deinit(gpa);
        try univ.init_rec_table(gpa, pool);
        return univ;
    }

    fn init_rec_table(
        self: *BitsetUniv,
        gpa: std.mem.Allocator,
        pool: *const ValuePool,
    ) error{OutOfMemory}!void {
        assert(self.elems.len >= 1 and self.elems.len <= max_bitset_elems);
        assert(self.rec_slots.len == 0);
        var shapes: std.ArrayList(RecShape) = .empty;
        defer shapes.deinit(gpa);
        var vals: std.ArrayList(ValueId) = .empty;
        errdefer vals.deinit(gpa);
        var rec_count: usize = 0;
        for (self.elems) |eid| {
            const kids = pool.record_kids(eid) orelse continue;
            const nf = kids.len / 2;
            if (nf >= 1 and nf <= 8) rec_count += 1;
        }
        if (rec_count == 0) return;
        const cap_raw: usize = @max(rec_count * 4, 16);
        const cap = std.math.ceilPowerOfTwo(usize, cap_raw) catch return error.OutOfMemory;
        const slots = try gpa.alloc(RecBitSlot, cap);
        errdefer gpa.free(slots);
        @memset(slots, .{});
        const rmask: u32 = @intCast(cap - 1);
        for (self.elems, 0..) |eid, bit_idx| {
            const kids = pool.record_kids(eid) orelse continue;
            const nf = kids.len / 2;
            if (nf == 0 or nf > 8) continue;
            const fnames = kids[0..nf];
            const fvals = kids[nf..][0..nf];
            const sid = try find_or_add_shape(gpa, &shapes, fnames);
            const voff: u32 = @intCast(vals.items.len);
            try vals.appendSlice(gpa, fvals);
            const h = hash_rec_vals(sid, fvals);
            var pos: u32 = h & rmask;
            while (slots[pos].bit_idx != bit_none) : (pos = (pos + 1) & rmask) {}
            slots[pos] = .{
                .hash = h,
                .vals_off = voff,
                .bit_idx = @intCast(bit_idx),
                .shape_id = sid,
            };
        }
        self.rec_shapes = try shapes.toOwnedSlice(gpa);
        self.rec_slots = slots;
        self.rec_vals = try vals.toOwnedSlice(gpa);
        self.rec_mask = rmask;
    }

    fn find_or_add_shape(
        gpa: std.mem.Allocator,
        shapes: *std.ArrayList(RecShape),
        fnames: []const StrId,
    ) error{OutOfMemory}!u16 {
        assert(fnames.len >= 1 and fnames.len <= 8);
        assert(shapes.items.len <= max_bitset_elems);
        for (shapes.items, 0..) |sh, idx| {
            if (sh.n_fields == fnames.len and
                std.mem.eql(StrId, sh.names[0..sh.n_fields], fnames))
            {
                return @intCast(idx);
            }
        }
        var sh: RecShape = .{ .n_fields = @intCast(fnames.len) };
        @memcpy(sh.names[0..fnames.len], fnames);
        const idx: u16 = @intCast(shapes.items.len);
        try shapes.append(gpa, sh);
        return idx;
    }

    pub fn deinit(self: *BitsetUniv, gpa: std.mem.Allocator) void {
        assert(self.elems.len == self.elem_fps.len);
        assert(self.fp_buckets.len == 0 or std.math.isPowerOfTwo(self.fp_buckets.len));
        if (self.elems.len > 0) gpa.free(self.elems);
        if (self.elem_fps.len > 0) gpa.free(self.elem_fps);
        if (self.fp_buckets.len > 0) gpa.free(self.fp_buckets);
        if (self.perm_to_bit.len > 0) gpa.free(self.perm_to_bit);
        if (self.rec_shapes.len > 0) gpa.free(self.rec_shapes);
        if (self.rec_slots.len > 0) gpa.free(self.rec_slots);
        if (self.rec_vals.len > 0) gpa.free(self.rec_vals);
        self.* = .empty;
    }

    /// Maps `vid` to its bit index `0..elems.len-1`, or `null` if `vid` is not in the universe.
    pub fn lookup(self: *const BitsetUniv, pool: *ValuePool, vid: ValueId) value.Error!?u16 {
        assert(vid != none);
        assert(self.fp_buckets.len > 0);
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_bit.len) {
            const b = self.perm_to_bit[vid];
            if (b != bit_none) return b;
        }
        const vfp = pool.value_fp(vid) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                pool.err_msg.clearRetainingCapacity();
                return null;
            },
        };
        var pos: usize = @intCast(vfp.lo & self.fp_mask);
        while (true) : (pos = (pos + 1) & self.fp_mask) {
            const b = self.fp_buckets[pos];
            if (b == bit_none) return null;
            if (!self.elem_fps[b].eql(vfp)) continue;
            if (try pool.value_eq(vid, self.elems[b])) return b;
        }
    }

    pub inline fn test_bit(slots: []const LeafId, bit: u16) bool {
        const wi: usize = bit >> 5;
        assert(wi < slots.len);
        assert(bit < max_bitset_elems);
        return (slots[wi] & (@as(LeafId, 1) << @intCast(bit & 31))) != 0;
    }

    pub inline fn next_set_bit(slots: []const LeafId, start_bit: u16) ?u16 {
        assert(slots.len <= max_bitset_words);
        const total: u16 = @intCast(slots.len * 32);
        assert(start_bit <= total);
        if (start_bit >= total) return null;
        var wi: usize = start_bit >> 5;
        var word: LeafId = slots[wi] >> @intCast(start_bit & 31);
        if (word != 0) return start_bit + @as(u16, @ctz(word));
        wi += 1;
        while (wi < slots.len) : (wi += 1) {
            word = slots[wi];
            if (word != 0) return @as(u16, @intCast(wi * 32)) + @as(u16, @ctz(word));
        }
        return null;
    }

    pub inline fn next_set_bit_masked(
        slots: []const LeafId,
        mask: []const LeafId,
        start_bit: u16,
    ) ?u16 {
        assert(slots.len == mask.len and slots.len <= max_bitset_words);
        const total: u16 = @intCast(slots.len * 32);
        assert(start_bit <= total);
        if (start_bit >= total) return null;
        var wi: usize = start_bit >> 5;
        var word: LeafId = (slots[wi] & mask[wi]) >> @intCast(start_bit & 31);
        if (word != 0) return start_bit + @as(u16, @ctz(word));
        wi += 1;
        while (wi < slots.len) : (wi += 1) {
            word = slots[wi] & mask[wi];
            if (word != 0) return @as(u16, @intCast(wi * 32)) + @as(u16, @ctz(word));
        }
        return null;
    }
};

pub const ShapeNode = struct {
    kind: ShapeKind = .leaf,
    dom_kind: DomainKind = .int_range,
    /// For fixed_tuple/fixed_fcn: all children share the single `child_node`.
    uniform: bool = true,
    from_fcn: bool = false,
    len: u16 = 1,
    /// Offset relative to parent node (for variable root: absolute slot offset in row).
    slot_offset: u16 = 0,
    slot_count: u16 = 1,
    child_node: u16 = 0,
    key_start: u16 = 0,
    fp_start: u16 = 0,
    int_lo: i64 = 0,
};

pub const ChildStep = struct {
    child_node: u16,
    rel_slot: u16,
};

/// Immutable variable shape layout inferred from initial state(s).
pub const PackedSchema = struct {
    active: bool = false,
    n_vars: u16 = 0,
    total_slots: u16 = 0,
    var_roots: [max_vars]u16 = .{0} ** max_vars,
    var_slot_start: [max_vars]u16 = .{0} ** max_vars,
    var_slot_count: [max_vars]u16 = .{0} ** max_vars,
    slot_var_idx: [max_flat_slots]u8 = .{0} ** max_flat_slots,
    slot_is_raw: [max_flat_slots]bool = .{false} ** max_flat_slots,
    has_raw_slots: bool = false,
    view_var_mask: u64 = std.math.maxInt(u64),
    nodes: []ShapeNode = &.{},
    dom_keys: []ValueId = &.{},
    dom_fps: []Fp128 = &.{},
    field_names: []StrId = &.{},
    bitset_univs: []BitsetUniv = &.{},

    pub const empty: PackedSchema = .{};

    pub fn deinit(self: *PackedSchema, gpa: std.mem.Allocator) void {
        assert(self.n_vars <= max_vars);
        assert(self.total_slots <= max_flat_slots);
        if (self.nodes.len > 0) gpa.free(self.nodes);
        if (self.dom_keys.len > 0) gpa.free(self.dom_keys);
        if (self.dom_fps.len > 0) gpa.free(self.dom_fps);
        if (self.field_names.len > 0) gpa.free(self.field_names);
        for (self.bitset_univs) |*bu| bu.deinit(gpa);
        if (self.bitset_univs.len > 0) gpa.free(self.bitset_univs);
        self.* = .empty;
    }

    pub inline fn bitset_univ_of_var(self: *const PackedSchema, vi: u16) ?*const BitsetUniv {
        assert(self.active);
        assert(vi < self.n_vars);
        const nd = self.nodes[self.var_roots[vi]];
        if (nd.kind != .bitset_set) return null;
        return &self.bitset_univs[nd.key_start];
    }

    pub inline fn child_at(self: *const PackedSchema, node_idx: u16, dom_idx: u16) ChildStep {
        assert(node_idx < self.nodes.len);
        const nd = self.nodes[node_idx];
        assert(dom_idx < nd.len);
        if (nd.uniform) {
            const c = self.nodes[nd.child_node];
            return .{ .child_node = nd.child_node, .rel_slot = dom_idx * c.slot_count };
        }
        const ci: u16 = nd.child_node + dom_idx;
        return .{ .child_node = ci, .rel_slot = self.nodes[ci].slot_offset };
    }

    /// Maps a key `ValueId` to domain index `0..nd.len-1`, or `null` if out-of-domain.
    pub inline fn lookup_key(
        self: *const PackedSchema,
        node_idx: u16,
        pool: *const ValuePool,
        key_vid: ValueId,
    ) ?u16 {
        assert(node_idx < self.nodes.len);
        assert(key_vid != none);
        const nd = self.nodes[node_idx];
        switch (nd.dom_kind) {
            .int_range, .tuple_idx => {
                const iv = if (ValuePool.is_small_int(key_vid))
                    ValuePool.small_int_of(key_vid)
                else blk: {
                    const e = pool.get(key_vid);
                    if (e.tag != .int_v) return null;
                    break :blk e.i;
                };
                const diff = iv - nd.int_lo;
                if (diff < 0 or diff >= nd.len) return null;
                return @intCast(diff);
            },
            .rec_fields => {
                const e = pool.get(key_vid);
                if (e.tag != .str_v) return null;
                return self.lookup_field(node_idx, e.a);
            },
            .perm_keys => {
                const keys = self.dom_keys[nd.key_start..][0..nd.len];
                if (!ValuePool.is_scratch(key_vid)) {
                    for (keys, 0..) |kv, idx| {
                        if (kv == key_vid) return @intCast(idx);
                    }
                }
                return lookup_key_scalar_slow(keys, pool, key_vid);
            },
        }
    }

    /// Resolves `(var_idx, key1, key2)` to a flat leaf slot index, or `null` if non-leaf/OOB.
    pub fn resolve_leaf_slot(
        self: *const PackedSchema,
        pool: *const ValuePool,
        var_idx: u16,
        key1: ValueId,
        key2: ValueId,
    ) ?u16 {
        assert(self.active);
        assert(var_idx < self.n_vars);
        var ni = self.var_roots[var_idx];
        var slot = self.var_slot_start[var_idx];
        if (key1 != none) {
            if (self.nodes[ni].kind == .leaf or self.nodes[ni].kind == .bitset_set) return null;
            const d1 = self.lookup_key(ni, pool, key1) orelse return null;
            const st1 = self.child_at(ni, d1);
            ni = st1.child_node;
            slot += st1.rel_slot;
            if (key2 != none) {
                if (self.nodes[ni].kind == .leaf or self.nodes[ni].kind == .bitset_set) return null;
                const d2 = self.lookup_key(ni, pool, key2) orelse return null;
                const st2 = self.child_at(ni, d2);
                ni = st2.child_node;
                slot += st2.rel_slot;
            }
        }
        return if (self.nodes[ni].kind == .leaf) slot else null;
    }

    /// Resolves `(var_idx, opt_key1, field_str)` to a flat leaf slot, or `null` if non-leaf/OOB.
    pub fn resolve_field_leaf_slot(
        self: *const PackedSchema,
        pool: *const ValuePool,
        var_idx: u16,
        key1: ValueId,
        field: intern.StrId,
    ) ?u16 {
        assert(self.active);
        assert(var_idx < self.n_vars);
        var ni = self.var_roots[var_idx];
        var slot = self.var_slot_start[var_idx];
        if (key1 != none) {
            if (self.nodes[ni].kind == .leaf or self.nodes[ni].kind == .bitset_set) return null;
            const d1 = self.lookup_key(ni, pool, key1) orelse return null;
            const st1 = self.child_at(ni, d1);
            ni = st1.child_node;
            slot += st1.rel_slot;
        }
        if (self.nodes[ni].kind != .fixed_record) return null;
        const df = self.lookup_field(ni, field) orelse return null;
        const stf = self.child_at(ni, df);
        ni = stf.child_node;
        slot += stf.rel_slot;
        return if (self.nodes[ni].kind == .leaf) slot else null;
    }

    /// Resolves `(var_idx, key1, key2, field_str)` to a flat leaf slot, or `null` if non-leaf/OOB.
    pub fn resolve_idx2_field_leaf_slot(
        self: *const PackedSchema,
        pool: *const ValuePool,
        var_idx: u16,
        key1: ValueId,
        key2: ValueId,
        field: intern.StrId,
    ) ?u16 {
        assert(self.active);
        assert(var_idx < self.n_vars);
        var ni = self.var_roots[var_idx];
        var slot = self.var_slot_start[var_idx];
        if (self.nodes[ni].kind == .leaf or self.nodes[ni].kind == .bitset_set) return null;
        const d1 = self.lookup_key(ni, pool, key1) orelse return null;
        const st1 = self.child_at(ni, d1);
        ni = st1.child_node;
        slot += st1.rel_slot;
        if (self.nodes[ni].kind == .leaf or self.nodes[ni].kind == .bitset_set) return null;
        const d2 = self.lookup_key(ni, pool, key2) orelse return null;
        const st2 = self.child_at(ni, d2);
        ni = st2.child_node;
        slot += st2.rel_slot;
        if (self.nodes[ni].kind != .fixed_record) return null;
        const df = self.lookup_field(ni, field) orelse return null;
        const stf = self.child_at(ni, df);
        ni = stf.child_node;
        slot += stf.rel_slot;
        return if (self.nodes[ni].kind == .leaf) slot else null;
    }

    /// Returns the domain key `ValueId` for element `elem_idx` of a container node.
    pub fn slot_key_val(
        self: *const PackedSchema,
        pool: *ValuePool,
        node_idx: u16,
        elem_idx: u16,
    ) value.Error!ValueId {
        assert(node_idx < self.nodes.len);
        const nd = self.nodes[node_idx];
        assert(elem_idx < nd.len);
        return switch (nd.kind) {
            .fixed_tuple => pool.mk_int(@as(i64, elem_idx) + 1),
            .fixed_record => pool.mk_str(self.field_names[nd.key_start + elem_idx]),
            .fixed_fcn => switch (nd.dom_kind) {
                .int_range => pool.mk_int(nd.int_lo + @as(i64, elem_idx)),
                .perm_keys => self.dom_keys[nd.key_start + elem_idx],
                else => unreachable,
            },
            .leaf, .bitset_set => unreachable,
        };
    }

    pub inline fn lookup_field(
        self: *const PackedSchema,
        node_idx: u16,
        field: StrId,
    ) ?u16 {
        assert(node_idx < self.nodes.len);
        assert(field != intern.invalid_id);
        const nd = self.nodes[node_idx];
        if (nd.kind != .fixed_record) return null;
        const names = self.field_names[nd.key_start..][0..nd.len];
        for (names, 0..) |nm, idx| {
            if (nm == field) return @intCast(idx);
        }
        return null;
    }

    /// Maps a 2-tuple key `(k1, k2)` to domain index `0..nd.len-1` without allocating a tuple.
    pub fn lookup_key_pair(
        self: *const PackedSchema,
        node_idx: u16,
        pool: *const ValuePool,
        k1: ValueId,
        k2: ValueId,
    ) ?u16 {
        assert(node_idx < self.nodes.len);
        assert(k1 != none and k2 != none);
        const nd = self.nodes[node_idx];
        if (nd.dom_kind != .perm_keys) return null;
        const keys = self.dom_keys[nd.key_start..][0..nd.len];
        for (keys, 0..) |kv, idx| {
            const ek = pool.get(kv);
            if (ek.tag != .tuple or ek.n != 2) continue;
            const ks = pool.kids_slice(kv);
            if (pool.try_cmp_scalar(ks[0], k1) == .eq and
                pool.try_cmp_scalar(ks[1], k2) == .eq)
            {
                return @intCast(idx);
            }
        }
        return null;
    }

    fn lookup_key_scalar_slow(
        keys: []const ValueId,
        pool: *const ValuePool,
        key_vid: ValueId,
    ) ?u16 {
        assert(keys.len <= max_dom_len);
        assert(key_vid != none);
        const ek = pool.get(key_vid);
        for (keys, 0..) |kv, idx| {
            if (kv == key_vid) return @intCast(idx);
            const ev = pool.get(kv);
            if (ev.tag != ek.tag) continue;
            switch (ev.tag) {
                .int_v, .bool_v => if (ev.i == ek.i) return @intCast(idx),
                .str_v => if (ev.a == ek.a) return @intCast(idx),
                .model_v => if (ev.a == ek.a and ev.b == ek.b) return @intCast(idx),
                .tuple => if (ev.n == ek.n) {
                    const ks1 = pool.kids_slice(kv)[0..ev.n];
                    const ks2 = pool.kids_slice(key_vid)[0..ek.n];
                    var same = true;
                    for (ks1, ks2) |a, b| {
                        if (pool.try_cmp_scalar(a, b) != .eq) {
                            same = false;
                            break;
                        }
                    }
                    if (same) return @intCast(idx);
                },
                else => {},
            }
        }
        return null;
    }

    pub fn var_tree_depth(self: *const PackedSchema, vi: u16) u8 {
        assert(self.active);
        assert(vi < self.n_vars);
        const root = self.var_roots[vi];
        const rnd = self.nodes[root];
        if (rnd.kind == .leaf) return 0;
        if (rnd.kind == .bitset_set) return 1;
        var stack: [max_shape_depth + 2]struct { ni: u16, d: u8 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .ni = root, .d = 0 };
        var max_d: u8 = 0;
        while (sp > 0) {
            sp -= 1;
            const cur = stack[sp];
            const nd = self.nodes[cur.ni];
            if (nd.kind == .leaf) {
                if (cur.d > max_d) max_d = cur.d;
                continue;
            }
            if (nd.kind == .bitset_set) {
                if (cur.d + 1 > max_d) max_d = cur.d + 1;
                continue;
            }
            if (nd.uniform) {
                assert(sp < stack.len);
                stack[sp] = .{ .ni = nd.child_node, .d = cur.d + 1 };
                sp += 1;
            } else {
                var k: u16 = 0;
                while (k < nd.len) : (k += 1) {
                    const ci = nd.child_node + k;
                    const cnd = self.nodes[ci];
                    if (cnd.kind == .leaf) {
                        if (cur.d + 1 > max_d) max_d = cur.d + 1;
                    } else if (cnd.kind == .bitset_set) {
                        if (cur.d + 2 > max_d) max_d = cur.d + 2;
                    } else {
                        assert(sp < stack.len);
                        stack[sp] = .{ .ni = ci, .d = cur.d + 1 };
                        sp += 1;
                    }
                }
            }
        }
        return max_d;
    }

    /// Infers a sound static schema from all initial state rows (row-major `n_vars` stride).
    pub fn infer_from_inits(
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        init_rows: []const ValueId,
        n_vars: u32,
    ) value.Error!PackedSchema {
        assert(pool.empty_set != none);
        assert(n_vars == 0 or init_rows.len % n_vars == 0);
        return infer_from_inits_ext(gpa, pool, init_rows, n_vars, &.{}, null);
    }

    pub fn infer_from_inits_with_univs(
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        init_rows: []const ValueId,
        n_vars: u32,
        subset_univs: []const ValueId,
    ) value.Error!PackedSchema {
        assert(pool.empty_set != none);
        assert(n_vars == 0 or init_rows.len % n_vars == 0);
        return infer_from_inits_ext(gpa, pool, init_rows, n_vars, subset_univs, null);
    }

    pub fn infer_from_inits_ext(
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        init_rows: []const ValueId,
        n_vars: u32,
        subset_univs: []const ValueId,
        var_max_depth: ?*const [max_vars]u8,
    ) value.Error!PackedSchema {
        assert(pool.empty_set != none);
        assert(n_vars == 0 or init_rows.len % n_vars == 0);
        if (n_vars == 0 or n_vars > max_vars or init_rows.len == 0) return .empty;
        const n_inits = init_rows.len / n_vars;
        var b: SchemaBuilder = .{ .gpa = gpa, .pool = pool };
        defer b.deinit();
        var schema: PackedSchema = .{ .n_vars = @intCast(n_vars) };
        var has_compound = false;
        var any_demoted = false;
        var v: u16 = 0;
        while (v < schema.n_vars) : (v += 1) {
            const md: u8 = if (var_max_depth) |m| m[v] else max_shape_depth;
            if (md < max_shape_depth) any_demoted = true;
            b.cur_max_depth = md;
            const univ = if (v < subset_univs.len) subset_univs[v] else none;
            const rem_vars = schema.n_vars - 1 - v;
            const root_idx = if (md == 0)
                try b.add_leaf(schema.total_slots)
            else
                (try b.try_infer_bitset_var(
                    init_rows,
                    n_inits,
                    n_vars,
                    v,
                    schema.total_slots,
                    max_flat_slots - rem_vars,
                    univ,
                )) orelse try b.infer_and_verify_var(
                    init_rows,
                    n_inits,
                    n_vars,
                    v,
                    schema.total_slots,
                );
            const nd = b.nodes.items[root_idx];
            if (nd.kind != .leaf) has_compound = true;
            if (nd.kind == .bitset_set) {
                @memset(schema.slot_is_raw[schema.total_slots..][0..nd.slot_count], true);
                schema.has_raw_slots = true;
            }
            schema.var_roots[v] = root_idx;
            schema.var_slot_start[v] = schema.total_slots;
            schema.var_slot_count[v] = nd.slot_count;
            @memset(schema.slot_var_idx[schema.total_slots..][0..nd.slot_count], @intCast(v));
            schema.total_slots += nd.slot_count;
        }
        if (schema.total_slots == 0 or schema.total_slots > max_flat_slots) return .empty;
        if (!has_compound and any_demoted) return .empty;
        return finish_schema(gpa, &b, &schema);
    }

    fn finish_schema(
        gpa: std.mem.Allocator,
        b: *SchemaBuilder,
        schema: *PackedSchema,
    ) error{OutOfMemory}!PackedSchema {
        assert(schema.n_vars > 0 and schema.total_slots <= max_flat_slots);
        assert(b.nodes.items.len > 0);
        schema.nodes = try b.nodes.toOwnedSlice(gpa);
        errdefer gpa.free(schema.nodes);
        schema.dom_keys = try b.dom_keys.toOwnedSlice(gpa);
        errdefer gpa.free(schema.dom_keys);
        schema.dom_fps = try b.dom_fps.toOwnedSlice(gpa);
        errdefer gpa.free(schema.dom_fps);
        schema.field_names = try b.field_names.toOwnedSlice(gpa);
        errdefer gpa.free(schema.field_names);
        schema.bitset_univs = try b.bitset_univs.toOwnedSlice(gpa);
        schema.active = true;
        return schema.*;
    }
};

const SchemaBuilder = struct {
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur_max_depth: u8 = max_shape_depth,
    nodes: std.ArrayList(ShapeNode) = .empty,
    dom_keys: std.ArrayList(ValueId) = .empty,
    dom_fps: std.ArrayList(Fp128) = .empty,
    field_names: std.ArrayList(StrId) = .empty,
    bitset_univs: std.ArrayList(BitsetUniv) = .empty,

    fn deinit(self: *SchemaBuilder) void {
        assert(self.nodes.items.len <= max_shape_nodes);
        assert(self.dom_keys.items.len <= 2048);
        self.nodes.deinit(self.gpa);
        self.dom_keys.deinit(self.gpa);
        self.dom_fps.deinit(self.gpa);
        self.field_names.deinit(self.gpa);
        for (self.bitset_univs.items) |*bu| bu.deinit(self.gpa);
        self.bitset_univs.deinit(self.gpa);
    }

    fn try_infer_bitset_var(
        self: *SchemaBuilder,
        init_rows: []const ValueId,
        n_inits: usize,
        n_vars: u32,
        v: u16,
        slot_start: u16,
        slot_cap: u16,
        univ_set: ValueId,
    ) value.Error!?u16 {
        assert(n_inits > 0 and v < n_vars);
        assert(slot_start < slot_cap);
        if (univ_set == none or ValuePool.is_scratch(univ_set)) return null;
        if (self.bitset_univs.items.len >= max_bitset_univs) return null;
        if (self.nodes.items.len + 1 >= max_shape_nodes) return null;
        if (!self.pool.is_sorted_set(univ_set)) return null;
        const n_elems = self.pool.get(univ_set).n;
        if (n_elems == 0 or n_elems > max_bitset_elems) return null;
        const n_words: u16 = @intCast((n_elems + 31) / 32);
        if (slot_start + n_words > slot_cap) return null;
        var bu = try BitsetUniv.init(self.gpa, self.pool, univ_set);
        errdefer bu.deinit(self.gpa);
        var tmp_words: [max_bitset_words]LeafId = undefined;
        var k: usize = 0;
        while (k < n_inits) : (k += 1) {
            const iv = init_rows[k * n_vars + v];
            pack_bitset_words(&bu, self.pool, iv, tmp_words[0..n_words]) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => {
                    bu.deinit(self.gpa);
                    return null;
                },
            };
        }
        const ui: u16 = @intCast(self.bitset_univs.items.len);
        try self.bitset_univs.append(self.gpa, bu);
        const ni: u16 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, .{
            .kind = .bitset_set,
            .uniform = false,
            .len = @intCast(n_elems),
            .slot_offset = slot_start,
            .slot_count = n_words,
            .key_start = ui,
        });
        return ni;
    }

    fn rollback(self: *SchemaBuilder, nn: usize, nk: usize, nf: usize, ns: usize) void {
        assert(nn <= self.nodes.items.len and nk <= self.dom_keys.items.len);
        assert(nf <= self.dom_fps.items.len and ns <= self.field_names.items.len);
        self.nodes.shrinkRetainingCapacity(nn);
        self.dom_keys.shrinkRetainingCapacity(nk);
        self.dom_fps.shrinkRetainingCapacity(nf);
        self.field_names.shrinkRetainingCapacity(ns);
    }

    fn infer_and_verify_var(
        self: *SchemaBuilder,
        init_rows: []const ValueId,
        n_inits: usize,
        n_vars: u32,
        v: u16,
        slot_start: u16,
    ) value.Error!u16 {
        assert(n_inits > 0 and v < n_vars);
        assert(slot_start < max_flat_slots);
        const sn = self.nodes.items.len;
        const sk = self.dom_keys.items.len;
        const sf = self.dom_fps.items.len;
        const ss = self.field_names.items.len;
        const root_idx = try self.infer_var_tree(init_rows[v], slot_start, max_flat_slots);
        if (self.nodes.items[root_idx].kind != .leaf) {
            var k: usize = 1;
            while (k < n_inits) : (k += 1) {
                if (!self.matches_node(root_idx, init_rows[k * n_vars + v])) {
                    self.rollback(sn, sk, sf, ss);
                    return self.add_leaf(slot_start);
                }
            }
        }
        return root_idx;
    }

    fn add_leaf(self: *SchemaBuilder, slot_off: u16) error{OutOfMemory}!u16 {
        assert(self.nodes.items.len < max_shape_nodes);
        assert(slot_off < max_flat_slots);
        const idx: u16 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, .{
            .kind = .leaf,
            .slot_offset = slot_off,
            .slot_count = 1,
        });
        return idx;
    }

    fn can_flatten_val(self: *const SchemaBuilder, v: ValueId, depth: u8) bool {
        assert(v != none);
        assert(depth <= max_shape_depth);
        if (depth >= self.cur_max_depth) return false;
        const e = self.pool.get(v);
        if (!e.deep or !e.fin) return false;
        return switch (e.tag) {
            .tuple => e.n > 0 and e.n <= max_dom_len,
            .record => e.n > 0 and e.n <= max_rec_fields,
            .fcn => e.n > 0 and e.n <= max_dom_len and self.all_scalar_dom(v, e.n),
            else => false,
        };
    }

    fn all_scalar_dom(self: *const SchemaBuilder, f: ValueId, n: u32) bool {
        assert(f != none);
        assert(n > 0 and n <= max_dom_len);
        const dom = self.pool.kids_slice(f)[0..n];
        for (dom) |k| {
            const ek = self.pool.get(k);
            switch (ek.tag) {
                .int_v, .bool_v, .str_v, .model_v => {},
                else => return false,
            }
        }
        return true;
    }

    fn infer_var_tree(
        self: *SchemaBuilder,
        root_val: ValueId,
        slot_start: u16,
        slot_cap: u16,
    ) value.Error!u16 {
        assert(root_val != none);
        assert(slot_start < slot_cap);
        const save_n = self.nodes.items.len;
        const save_k = self.dom_keys.items.len;
        const save_f = self.dom_fps.items.len;
        const save_s = self.field_names.items.len;
        const budget = slot_cap - slot_start;
        if (self.nodes.items.len + 16 >= max_shape_nodes or
            !self.can_flatten_val(root_val, 0))
        {
            return self.add_leaf(slot_start);
        }
        if (try self.build_node_iter(root_val, slot_start, budget)) |idx| return idx;
        self.rollback(save_n, save_k, save_f, save_s);
        return self.add_leaf(slot_start);
    }

    const BuildFrame = struct {
        node_idx: u16,
        val: ValueId,
        depth: u8,
        rel_off: u16,
        child_budget: u16,
        next_child: u16,
    };

    fn build_node_iter(
        self: *SchemaBuilder,
        root_val: ValueId,
        slot_start: u16,
        budget: u16,
    ) value.Error!?u16 {
        assert(root_val != none);
        assert(budget > 0);
        const root_idx = (try self.init_node_head(root_val, slot_start, 0, budget)) orelse {
            return null;
        };
        var stack: [max_shape_depth + 2]BuildFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{
            .node_idx = root_idx,
            .val = root_val,
            .depth = 0,
            .rel_off = 0,
            .child_budget = budget,
            .next_child = 0,
        };
        while (sp > 0) {
            const fr = &stack[sp - 1];
            const nd = self.nodes.items[fr.node_idx];
            if (nd.kind == .leaf) {
                sp -= 1;
                continue;
            }
            if (nd.uniform) {
                if (!try self.step_uniform(&stack, &sp)) return null;
                continue;
            }
            if (!try self.step_nonuniform(&stack, &sp)) return null;
        }
        return root_idx;
    }

    fn step_uniform(
        self: *SchemaBuilder,
        stack: *[max_shape_depth + 2]BuildFrame,
        sp: *usize,
    ) value.Error!bool {
        assert(sp.* > 0);
        const fr = &stack[sp.* - 1];
        const nd = self.nodes.items[fr.node_idx];
        assert(nd.uniform and nd.len > 0);
        if (fr.next_child == 0) {
            fr.next_child = 1;
            const c_val = self.pool.fcn_val_at(fr.val, 0);
            const c_budget = fr.child_budget / nd.len;
            if (c_budget == 0) return false;
            const c_idx = (try self.init_node_head(
                c_val,
                0,
                fr.depth + 1,
                c_budget,
            )) orelse return false;
            self.nodes.items[fr.node_idx].child_node = c_idx;
            stack[sp.*] = .{
                .node_idx = c_idx,
                .val = c_val,
                .depth = fr.depth + 1,
                .rel_off = 0,
                .child_budget = c_budget,
                .next_child = 0,
            };
            sp.* += 1;
            return true;
        }
        const c_idx = self.nodes.items[fr.node_idx].child_node;
        const c_cnt = self.nodes.items[c_idx].slot_count;
        if (!self.all_uniform_match(fr.val, nd.len, c_idx)) return false;
        const total = @as(u32, nd.len) * @as(u32, c_cnt);
        if (total > fr.child_budget) return false;
        self.nodes.items[fr.node_idx].slot_count = @intCast(total);
        sp.* -= 1;
        return true;
    }

    fn step_nonuniform(
        self: *SchemaBuilder,
        stack: *[max_shape_depth + 2]BuildFrame,
        sp: *usize,
    ) value.Error!bool {
        assert(sp.* > 0);
        const fr = &stack[sp.* - 1];
        const nd = self.nodes.items[fr.node_idx];
        assert(nd.kind == .fixed_record and !nd.uniform);
        if (fr.next_child == 0) {
            if (self.nodes.items.len + nd.len >= max_shape_nodes) return false;
            const c_base: u16 = @intCast(self.nodes.items.len);
            self.nodes.items[fr.node_idx].child_node = c_base;
            var k: u16 = 0;
            while (k < nd.len) : (k += 1) {
                try self.nodes.append(self.gpa, .{ .kind = .leaf, .slot_count = 1 });
            }
        }
        const c_base = self.nodes.items[fr.node_idx].child_node;
        if (fr.next_child > 0) {
            fr.rel_off += self.nodes.items[c_base + fr.next_child - 1].slot_count;
            if (fr.rel_off > fr.child_budget) return false;
        }
        if (fr.next_child >= nd.len) {
            self.nodes.items[fr.node_idx].slot_count = fr.rel_off;
            sp.* -= 1;
            return true;
        }
        const ci = c_base + fr.next_child;
        const c_val = self.pool.fcn_val_at(fr.val, fr.next_child);
        const rem_slots = fr.child_budget - fr.rel_off;
        const rem_fields = nd.len - fr.next_child;
        if (rem_slots < rem_fields) return false;
        const c_budget = rem_slots - (rem_fields - 1);
        fr.next_child += 1;
        try self.fill_node_in_place(ci, c_val, fr.rel_off, fr.depth + 1, c_budget);
        if (self.nodes.items[ci].kind != .leaf) {
            stack[sp.*] = .{
                .node_idx = ci,
                .val = c_val,
                .depth = fr.depth + 1,
                .rel_off = 0,
                .child_budget = c_budget,
                .next_child = 0,
            };
            sp.* += 1;
        }
        return true;
    }

    fn init_node_head(
        self: *SchemaBuilder,
        v: ValueId,
        slot_off: u16,
        depth: u8,
        budget: u16,
    ) value.Error!?u16 {
        assert(v != none);
        assert(depth <= max_shape_depth);
        if (self.nodes.items.len >= max_shape_nodes) return null;
        const idx: u16 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, .{ .kind = .leaf, .slot_offset = slot_off });
        try self.fill_node_in_place(idx, v, slot_off, depth, budget);
        return idx;
    }

    fn fill_node_in_place(
        self: *SchemaBuilder,
        idx: u16,
        v: ValueId,
        slot_off: u16,
        depth: u8,
        budget: u16,
    ) value.Error!void {
        assert(idx < self.nodes.items.len);
        assert(v != none);
        if (!self.can_flatten_val(v, depth) or self.pool.get(v).n > budget) {
            self.nodes.items[idx] = .{ .kind = .leaf, .slot_offset = slot_off, .slot_count = 1 };
            return;
        }
        const e = self.pool.get(v);
        switch (e.tag) {
            .tuple => {
                self.nodes.items[idx] = .{
                    .kind = .fixed_tuple,
                    .dom_kind = .tuple_idx,
                    .uniform = true,
                    .from_fcn = e.b != 0,
                    .len = @intCast(e.n),
                    .slot_offset = slot_off,
                    .slot_count = @intCast(e.n),
                    .int_lo = 1,
                };
            },
            .record => {
                const ks: u16 = @intCast(self.field_names.items.len);
                const fs: u16 = @intCast(self.dom_fps.items.len);
                const names = self.pool.kids_slice(v)[0..e.n];
                for (names) |nm| {
                    try self.field_names.append(self.gpa, nm);
                    try self.dom_fps.append(self.gpa, try self.pool.str_hash(nm));
                }
                self.nodes.items[idx] = .{
                    .kind = .fixed_record,
                    .dom_kind = .rec_fields,
                    .uniform = false,
                    .len = @intCast(e.n),
                    .slot_offset = slot_off,
                    .slot_count = @intCast(e.n),
                    .key_start = ks,
                    .fp_start = fs,
                };
            },
            .fcn => try self.fill_fcn_node(idx, v, e.n, slot_off),
            else => unreachable,
        }
    }

    fn fill_fcn_node(
        self: *SchemaBuilder,
        idx: u16,
        v: ValueId,
        n: u32,
        slot_off: u16,
    ) value.Error!void {
        assert(idx < self.nodes.items.len);
        assert(n > 0 and n <= max_dom_len);
        const ks: u16 = @intCast(self.dom_keys.items.len);
        const fs: u16 = @intCast(self.dom_fps.items.len);
        var is_range = true;
        var int_lo: i64 = 0;
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const pdk = try self.pool.promote(self.pool.kid(v, k));
            const dfp = try self.pool.value_fp(pdk);
            try self.dom_keys.append(self.gpa, pdk);
            try self.dom_fps.append(self.gpa, dfp);
            const ed = self.pool.get(pdk);
            if (ed.tag != .int_v) {
                is_range = false;
            } else if (k == 0) {
                int_lo = ed.i;
            } else if (ed.i != int_lo + @as(i64, @intCast(k))) {
                is_range = false;
            }
        }
        self.nodes.items[idx] = .{
            .kind = .fixed_fcn,
            .dom_kind = if (is_range) .int_range else .perm_keys,
            .uniform = true,
            .len = @intCast(n),
            .slot_offset = slot_off,
            .slot_count = @intCast(n),
            .key_start = ks,
            .fp_start = fs,
            .int_lo = if (is_range) int_lo else 0,
        };
    }

    fn all_uniform_match(self: *const SchemaBuilder, parent_v: ValueId, len: u16, c_idx: u16) bool {
        assert(parent_v != none);
        assert(c_idx < self.nodes.items.len);
        var k: u16 = 1;
        while (k < len) : (k += 1) {
            if (!self.matches_node(c_idx, self.pool.fcn_val_at(parent_v, k))) return false;
        }
        return true;
    }

    fn matches_node(self: *const SchemaBuilder, root_idx: u16, root_val: ValueId) bool {
        assert(root_idx < self.nodes.items.len);
        assert(root_val != none);
        var stack: [max_shape_depth + 2]struct { ni: u16, val: ValueId, k: u16 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .ni = root_idx, .val = root_val, .k = 0 };
        while (sp > 0) {
            const fr = &stack[sp - 1];
            const nd = self.nodes.items[fr.ni];
            if (nd.kind == .leaf) {
                const ev = self.pool.get(fr.val);
                if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
                    return false;
                }
                sp -= 1;
                continue;
            }
            if (fr.k == 0 and !self.node_header_matches(nd, fr.val)) return false;
            if (fr.k >= nd.len) {
                sp -= 1;
                continue;
            }
            const ci: u16 = if (nd.uniform) nd.child_node else nd.child_node + fr.k;
            const cv = self.pool.fcn_val_at(fr.val, fr.k);
            fr.k += 1;
            stack[sp] = .{ .ni = ci, .val = cv, .k = 0 };
            sp += 1;
        }
        return true;
    }

    fn node_header_matches(self: *const SchemaBuilder, nd: ShapeNode, v: ValueId) bool {
        assert(v != none);
        assert(nd.kind != .leaf);
        return header_matches_slices(
            self.pool,
            nd,
            v,
            self.dom_keys.items,
            self.field_names.items,
        );
    }
};

fn header_matches_slices(
    pool: *const ValuePool,
    nd: ShapeNode,
    v: ValueId,
    dom_keys: []const ValueId,
    field_names: []const StrId,
) bool {
    assert(v != none);
    assert(nd.kind != .leaf);
    const e = pool.get(v);
    if (!e.deep or !e.fin or e.n != nd.len) return false;
    switch (nd.kind) {
        .fixed_tuple => return e.tag == .tuple,
        .fixed_record => {
            if (e.tag != .record) return false;
            const names = field_names[nd.key_start..][0..nd.len];
            return std.mem.eql(StrId, pool.kids_slice(v)[0..e.n], names);
        },
        .fixed_fcn => {
            if (e.tag != .fcn) return false;
            const keys = dom_keys[nd.key_start..][0..nd.len];
            const vdom = pool.kids_slice(v)[0..e.n];
            for (keys, vdom) |dk, vk| {
                if (dk == vk) continue;
                const ed = pool.get(dk);
                const ev = pool.get(vk);
                if (ed.tag != ev.tag) return false;
                switch (ed.tag) {
                    .int_v, .bool_v => if (ed.i != ev.i) return false,
                    .str_v => if (ed.a != ev.a) return false,
                    .model_v => if (ed.a != ev.a or ed.b != ev.b) return false,
                    else => return false,
                }
            }
            return true;
        },
        .leaf, .bitset_set => unreachable,
    }
}

// ==================================================================== leaf interning

/// Global permanent leaf table owned by `Checker`. Immutable/read-only during parallel worker
/// expansion; newly discovered leaves are staged in each worker `WorkerLeafBuf` and merged once
/// per level before commit.
pub const PackedLeafPool = struct {
    val_ids: std.ArrayList(ValueId) = .empty,
    val_fps: std.ArrayList(Fp128) = .empty,
    var_masks: std.ArrayList(u64) = .empty,
    perm_to_leaf: std.ArrayList(LeafId) = .empty,
    fp_buckets: []LeafId = &.{},
    fp_mask: usize = 0,

    pub const empty: PackedLeafPool = .{};

    pub fn deinit(self: *PackedLeafPool, gpa: std.mem.Allocator) void {
        assert(self.val_ids.items.len == self.val_fps.items.len);
        assert(self.val_ids.items.len == self.var_masks.items.len);
        assert(self.fp_buckets.len == 0 or std.math.isPowerOfTwo(self.fp_buckets.len));
        self.val_ids.deinit(gpa);
        self.val_fps.deinit(gpa);
        self.var_masks.deinit(gpa);
        self.perm_to_leaf.deinit(gpa);
        if (self.fp_buckets.len > 0) gpa.free(self.fp_buckets);
        self.* = .empty;
    }

    pub inline fn mark_var(self: *PackedLeafPool, lid: LeafId, vi: u16) void {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len and vi < max_vars);
        self.var_masks.items[lid] |= (@as(u64, 1) << @intCast(vi));
    }

    pub inline fn mark_var_mask(self: *PackedLeafPool, lid: LeafId, mask: u64) void {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        self.var_masks.items[lid] |= mask;
    }

    pub inline fn var_mask_of(self: *const PackedLeafPool, lid: LeafId) u64 {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.var_masks.items.len);
        return self.var_masks.items[lid];
    }

    pub inline fn count(self: *const PackedLeafPool) u32 {
        assert(self.val_ids.items.len == self.val_fps.items.len);
        assert(self.val_ids.items.len <= max_global_leaves);
        return @intCast(self.val_ids.items.len);
    }

    pub inline fn val_of(self: *const PackedLeafPool, lid: LeafId) ValueId {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.val_ids.items.len);
        return self.val_ids.items[lid];
    }

    pub inline fn fp_of(self: *const PackedLeafPool, lid: LeafId) Fp128 {
        assert((lid & local_leaf_bit) == 0);
        assert(lid < self.val_fps.items.len);
        return self.val_fps.items[lid];
    }

    pub inline fn fast_perm_leaf(self: *const PackedLeafPool, vid: ValueId) ?LeafId {
        assert(vid != none);
        assert(self.val_ids.items.len <= max_global_leaves);
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const lid = self.perm_to_leaf.items[vid];
            if (lid != leaf_none) return lid;
        }
        return null;
    }

    /// Lock-free read-only lookup of a `ValueId` with a precomputed `vfp`.
    pub fn lookup_frozen_fp(
        self: *const PackedLeafPool,
        pool: *ValuePool,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        assert(vid != none);
        assert(self.val_ids.items.len == self.val_fps.items.len);
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const lid = self.perm_to_leaf.items[vid];
            if (lid != leaf_none) return lid;
        }
        if (self.fp_buckets.len == 0) return null;
        var slot: usize = @intCast(vfp.lo & self.fp_mask);
        while (true) {
            const lid = self.fp_buckets[slot];
            if (lid == leaf_none) return null;
            if (self.val_fps.items[lid].eql(vfp)) {
                if (try pool.value_eq(vid, self.val_ids.items[lid])) return lid;
            }
            slot = (slot + 1) & self.fp_mask;
        }
    }

    /// Lock-free read-only lookup of a `ValueId` in the frozen global leaf table.
    pub fn lookup_frozen(
        self: *const PackedLeafPool,
        pool: *ValuePool,
        vid: ValueId,
    ) value.Error!?LeafId {
        assert(vid != none);
        assert(self.val_ids.items.len == self.val_fps.items.len);
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const lid = self.perm_to_leaf.items[vid];
            if (lid != leaf_none) return lid;
        }
        if (self.fp_buckets.len == 0) return null;
        const vfp = try pool.value_fp(vid);
        return self.lookup_frozen_fp(pool, vid, vfp);
    }

    /// Promotes `vid` to master permanent arena (`arenas[0]`) and interns its `LeafId`.
    pub fn intern_master(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        vid: ValueId,
    ) PackError!LeafId {
        assert(vid != none);
        assert(pool.shared_perm == null);
        const ev = pool.get(vid);
        if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
            return error.ShapeMismatch;
        }
        if (!ValuePool.is_scratch(vid) and vid < self.perm_to_leaf.items.len) {
            const existing = self.perm_to_leaf.items[vid];
            if (existing != leaf_none) return existing;
        }
        const pvid = try pool.promote(vid);
        return self.intern_perm(gpa, pool, pvid);
    }

    /// Interns an already-permanent `ValueId` (in `master.arenas[0]`).
    pub fn intern_perm(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        pvid: ValueId,
    ) PackError!LeafId {
        assert(pvid != none and !ValuePool.is_scratch(pvid));
        assert(pool.shared_perm == null);
        if (pvid < self.perm_to_leaf.items.len) {
            const existing = self.perm_to_leaf.items[pvid];
            if (existing != leaf_none) return existing;
        }
        const vfp = try pool.value_fp(pvid);
        if (self.fp_buckets.len > 0) {
            var slot: usize = @intCast(vfp.lo & self.fp_mask);
            while (true) {
                const lid = self.fp_buckets[slot];
                if (lid == leaf_none) break;
                if (self.val_fps.items[lid].eql(vfp) and
                    try pool.value_eq(pvid, self.val_ids.items[lid]))
                {
                    try self.set_perm_map(gpa, pvid, lid);
                    return lid;
                }
                slot = (slot + 1) & self.fp_mask;
            }
        }
        if (self.val_ids.items.len >= max_global_leaves) return error.LeafTableFull;
        if (self.fp_buckets.len == 0 or (self.val_ids.items.len + 1) * 2 > self.fp_buckets.len) {
            try self.grow_fp_buckets(gpa);
        }
        const lid: LeafId = @intCast(self.val_ids.items.len);
        try self.val_ids.ensureUnusedCapacity(gpa, 1);
        try self.val_fps.ensureUnusedCapacity(gpa, 1);
        try self.var_masks.ensureUnusedCapacity(gpa, 1);
        self.val_ids.appendAssumeCapacity(pvid);
        self.val_fps.appendAssumeCapacity(vfp);
        self.var_masks.appendAssumeCapacity(0);
        self.insert_fp_bucket(vfp, lid);
        try self.set_perm_map(gpa, pvid, lid);
        return lid;
    }

    fn set_perm_map(
        self: *PackedLeafPool,
        gpa: std.mem.Allocator,
        pvid: ValueId,
        lid: LeafId,
    ) error{OutOfMemory}!void {
        assert(!ValuePool.is_scratch(pvid));
        assert(lid < max_global_leaves);
        if (pvid >= self.perm_to_leaf.items.len) {
            const old = self.perm_to_leaf.items.len;
            const want = @max(@as(usize, pvid) + 1, old * 2 + 256);
            try self.perm_to_leaf.resize(gpa, want);
            @memset(self.perm_to_leaf.items[old..], leaf_none);
        }
        self.perm_to_leaf.items[pvid] = lid;
    }

    fn insert_fp_bucket(self: *PackedLeafPool, fp: Fp128, lid: LeafId) void {
        assert(self.fp_buckets.len > 0 and std.math.isPowerOfTwo(self.fp_buckets.len));
        assert(lid < max_global_leaves);
        var slot: usize = @intCast(fp.lo & self.fp_mask);
        while (self.fp_buckets[slot] != leaf_none) {
            slot = (slot + 1) & self.fp_mask;
        }
        self.fp_buckets[slot] = lid;
    }

    fn grow_fp_buckets(self: *PackedLeafPool, gpa: std.mem.Allocator) error{OutOfMemory}!void {
        assert(self.val_ids.items.len == self.val_fps.items.len);
        const cap: usize = if (self.fp_buckets.len == 0) 256 else self.fp_buckets.len * 2;
        assert(std.math.isPowerOfTwo(cap));
        const next = try gpa.alloc(LeafId, cap);
        @memset(next, leaf_none);
        if (self.fp_buckets.len > 0) gpa.free(self.fp_buckets);
        self.fp_buckets = next;
        self.fp_mask = cap - 1;
        for (self.val_fps.items, 0..) |fp, idx| {
            self.insert_fp_bucket(fp, @intCast(idx));
        }
    }
};

/// Per-worker staging buffer for brand-new leaf values discovered during a parallel level.
/// Leaves already in `PackedLeafPool` resolve lock-free with `lid < local_leaf_bit`; only newly
/// seen leaf values are appended here and merged into `PackedLeafPool` once per level.
pub const WorkerLeafBuf = struct {
    /// Staged ValueIds residing in the worker `kept_arena` (or perm arena), for commit merge.
    vals: std.ArrayList(ValueId) = .empty,
    /// Live ValueIds in the worker `pool.arenas[1]` (or perm arena) valid for `cur_epoch`.
    live_vals: std.ArrayList(ValueId) = .empty,
    live_epochs: std.ArrayList(u32) = .empty,
    fps: std.ArrayList(Fp128) = .empty,
    remap: std.ArrayList(LeafId) = .empty,
    var_masks: std.ArrayList(u64) = .empty,
    fp_buckets: []u32 = &.{},
    fp_mask: usize = 0,
    cur_epoch: u32 = 1,
    /// Per-parent ephemeral scratch leaves; promoted to `vals` only when a succ is unseen.
    ephem_live_vals: std.ArrayList(ValueId) = .empty,
    ephem_fps: std.ArrayList(Fp128) = .empty,
    ephem_promoted: std.ArrayList(LeafId) = .empty,

    pub const empty: WorkerLeafBuf = .{};

    pub fn deinit(self: *WorkerLeafBuf, gpa: std.mem.Allocator) void {
        assert(self.vals.items.len == self.fps.items.len);
        assert(self.vals.items.len == self.live_vals.items.len);
        self.vals.deinit(gpa);
        self.live_vals.deinit(gpa);
        self.live_epochs.deinit(gpa);
        self.fps.deinit(gpa);
        self.remap.deinit(gpa);
        self.var_masks.deinit(gpa);
        self.ephem_live_vals.deinit(gpa);
        self.ephem_fps.deinit(gpa);
        self.ephem_promoted.deinit(gpa);
        if (self.fp_buckets.len > 0) gpa.free(self.fp_buckets);
        self.* = .empty;
    }

    pub fn reset(self: *WorkerLeafBuf) void {
        assert(self.vals.items.len == self.fps.items.len);
        assert(self.vals.items.len == self.live_vals.items.len);
        if (self.vals.items.len > 0 and self.fp_buckets.len > 0) {
            @memset(self.fp_buckets, leaf_none);
        }
        value.truncate_list(&self.vals, 0);
        value.truncate_list(&self.live_vals, 0);
        value.truncate_list(&self.live_epochs, 0);
        value.truncate_list(&self.fps, 0);
        value.truncate_list(&self.remap, 0);
        value.truncate_list(&self.var_masks, 0);
        self.clear_ephem();
        self.cur_epoch = 1;
    }

    pub fn clear_ephem(self: *WorkerLeafBuf) void {
        assert(self.ephem_live_vals.items.len == self.ephem_fps.items.len);
        assert(self.ephem_live_vals.items.len == self.ephem_promoted.items.len);
        value.truncate_list(&self.ephem_live_vals, 0);
        value.truncate_list(&self.ephem_fps, 0);
        value.truncate_list(&self.ephem_promoted, 0);
    }

    pub fn next_parent(self: *WorkerLeafBuf) void {
        assert(self.vals.items.len == self.live_epochs.items.len);
        self.clear_ephem();
        self.cur_epoch +%= 1;
        if (self.cur_epoch == 0) {
            @memset(self.live_epochs.items, 0);
            self.cur_epoch = 1;
        }
        assert(self.cur_epoch != 0);
    }

    /// Resolves a `LeafId` (global, worker-local, or parent-ephemeral) to its `Fp128`.
    pub inline fn fp_of(
        leaves: *const PackedLeafPool,
        wbuf: ?*const WorkerLeafBuf,
        lid: LeafId,
    ) Fp128 {
        assert(lid != leaf_none);
        if ((lid & local_leaf_bit) == 0) return leaves.fp_of(lid);
        const wb = wbuf.?;
        const li: usize = lid & leaf_idx_mask;
        if ((lid & ephem_leaf_bit) != 0) {
            assert(li < wb.ephem_fps.items.len);
            return wb.ephem_fps.items[li];
        }
        assert(li < wb.fps.items.len);
        return wb.fps.items[li];
    }

    /// Resolves a `LeafId` (global, worker-local, or parent-ephemeral) to its live `ValueId`.
    pub inline fn val_of(
        leaves: *const PackedLeafPool,
        wbuf: ?*const WorkerLeafBuf,
        lid: LeafId,
    ) ValueId {
        assert(lid != leaf_none);
        if ((lid & local_leaf_bit) == 0) return leaves.val_of(lid);
        const wb = wbuf.?;
        const li: usize = lid & leaf_idx_mask;
        if ((lid & ephem_leaf_bit) != 0) {
            assert(li < wb.ephem_live_vals.items.len);
            return wb.ephem_live_vals.items[li];
        }
        assert(li < wb.live_vals.items.len);
        assert(wb.live_epochs.items[li] == wb.cur_epoch);
        return wb.live_vals.items[li];
    }

    pub fn find_ephem(
        self: *const WorkerLeafBuf,
        pool: *ValuePool,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        assert(self.ephem_live_vals.items.len == self.ephem_fps.items.len);
        assert(!vfp.is_zero());
        for (self.ephem_fps.items, 0..) |efp, ei| {
            if (!efp.eql(vfp)) continue;
            if (try pool.value_eq(vid, self.ephem_live_vals.items[ei])) {
                const prom = self.ephem_promoted.items[ei];
                if (prom != leaf_none) return prom;
                return local_leaf_bit | ephem_leaf_bit | @as(LeafId, @intCast(ei));
            }
        }
        return null;
    }

    pub fn append_ephem(
        self: *WorkerLeafBuf,
        gpa: std.mem.Allocator,
        live_vid: ValueId,
        vfp: Fp128,
    ) error{OutOfMemory}!LeafId {
        assert(self.ephem_live_vals.items.len == self.ephem_fps.items.len);
        assert(!vfp.is_zero());
        const ei: LeafId = @intCast(self.ephem_live_vals.items.len);
        try self.ephem_live_vals.ensureUnusedCapacity(gpa, 1);
        try self.ephem_fps.ensureUnusedCapacity(gpa, 1);
        try self.ephem_promoted.ensureUnusedCapacity(gpa, 1);
        self.ephem_live_vals.appendAssumeCapacity(live_vid);
        self.ephem_fps.appendAssumeCapacity(vfp);
        self.ephem_promoted.appendAssumeCapacity(leaf_none);
        return local_leaf_bit | ephem_leaf_bit | ei;
    }

    /// Looks up `vid` in `self.vals`; on hit refreshes `live_vals[idx] = vid` for `cur_epoch`.
    pub fn find_local(
        self: *WorkerLeafBuf,
        pool: *ValuePool,
        staged_arena: *const value.Arena,
        vid: ValueId,
        vfp: Fp128,
    ) value.Error!?LeafId {
        assert(self.vals.items.len == self.fps.items.len);
        assert(!vfp.is_zero());
        if (self.fp_buckets.len == 0) return null;
        var slot: usize = @intCast(vfp.lo & self.fp_mask);
        while (true) : (slot = (slot + 1) & self.fp_mask) {
            const idx = self.fp_buckets[slot];
            if (idx == leaf_none) return null;
            if (!self.fps.items[idx].eql(vfp)) continue;
            const sv = self.vals.items[idx];
            const eq = if (!ValuePool.is_scratch(sv))
                try pool.value_eq(vid, sv)
            else
                try value_eq_kept(pool, staged_arena, vid, sv & ~value.scratch_bit);
            if (eq) {
                self.live_vals.items[idx] = vid;
                self.live_epochs.items[idx] = self.cur_epoch;
                return local_leaf_bit | @as(LeafId, @intCast(idx));
            }
        }
    }

    pub fn append_local(
        self: *WorkerLeafBuf,
        gpa: std.mem.Allocator,
        staged_vid: ValueId,
        live_vid: ValueId,
        vfp: Fp128,
    ) PackError!LeafId {
        assert(self.vals.items.len == self.fps.items.len);
        assert(!vfp.is_zero());
        if (self.vals.items.len >= max_local_leaves) return error.LeafTableFull;
        if (self.fp_buckets.len == 0 or (self.vals.items.len + 1) * 2 > self.fp_buckets.len) {
            try self.grow_fp_buckets(gpa);
        }
        const idx: LeafId = @intCast(self.vals.items.len);
        try self.vals.ensureUnusedCapacity(gpa, 1);
        try self.live_vals.ensureUnusedCapacity(gpa, 1);
        try self.live_epochs.ensureUnusedCapacity(gpa, 1);
        try self.fps.ensureUnusedCapacity(gpa, 1);
        self.vals.appendAssumeCapacity(staged_vid);
        self.live_vals.appendAssumeCapacity(live_vid);
        self.live_epochs.appendAssumeCapacity(self.cur_epoch);
        self.fps.appendAssumeCapacity(vfp);
        self.insert_fp_bucket(vfp, idx);
        return local_leaf_bit | idx;
    }

    fn insert_fp_bucket(self: *WorkerLeafBuf, fp: Fp128, idx: u32) void {
        assert(self.fp_buckets.len > 0 and std.math.isPowerOfTwo(self.fp_buckets.len));
        assert(idx < max_local_leaves);
        var slot: usize = @intCast(fp.lo & self.fp_mask);
        while (self.fp_buckets[slot] != leaf_none) {
            slot = (slot + 1) & self.fp_mask;
        }
        self.fp_buckets[slot] = idx;
    }

    fn grow_fp_buckets(self: *WorkerLeafBuf, gpa: std.mem.Allocator) error{OutOfMemory}!void {
        assert(self.vals.items.len == self.fps.items.len);
        const cap: usize = if (self.fp_buckets.len == 0) 64 else self.fp_buckets.len * 2;
        assert(std.math.isPowerOfTwo(cap));
        const next = try gpa.alloc(u32, cap);
        @memset(next, leaf_none);
        if (self.fp_buckets.len > 0) gpa.free(self.fp_buckets);
        self.fp_buckets = next;
        self.fp_mask = cap - 1;
        for (self.fps.items, 0..) |fp, idx| {
            self.insert_fp_bucket(fp, @intCast(idx));
        }
    }
};

/// Structural equality between a live `ValueId` in `pool` and an entry in `kept_arena`.
fn value_eq_kept(
    pool: *ValuePool,
    kept: *const value.Arena,
    vid: ValueId,
    kept_slot: u32,
) value.Error!bool {
    assert(vid != none);
    assert(kept_slot < kept.entries.items.len);
    var stack: [32]struct { a: ValueId, b_slot: u32, is_perm_b: bool } = undefined;
    var sp: usize = 1;
    stack[0] = .{ .a = vid, .b_slot = kept_slot, .is_perm_b = false };
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        if (cur.is_perm_b) {
            if (!try pool.value_eq(cur.a, cur.b_slot)) return false;
            continue;
        }
        const ea = pool.get(cur.a);
        const eb = kept.entries.items[cur.b_slot];
        if (ea.tag != eb.tag or ea.n != eb.n) return false;
        switch (ea.tag) {
            .bool_v, .int_v => if (ea.i != eb.i) return false,
            .str_v => if (ea.a != eb.a) return false,
            .model_v => if (ea.a != eb.a or ea.b != eb.b) return false,
            .tuple, .set_enum, .record, .fcn => {
                if (ea.tag == .set_enum and (ea.b != 0 or eb.b != 0)) return false;
                const ak = pool.kids_slice(cur.a);
                const kcount: usize = if (ea.tag == .record or ea.tag == .fcn)
                    @as(usize, eb.n) * 2
                else
                    eb.n;
                const bk = kept.ids.items[eb.a..][0..kcount];
                const first: usize = if (ea.tag == .record) eb.n else 0;
                if (first > 0 and !std.mem.eql(u32, ak[0..first], bk[0..first])) return false;
                if (sp + (kcount - first) > stack.len) return false;
                var k: usize = first;
                while (k < kcount) : (k += 1) {
                    const bkid = bk[k];
                    if (ValuePool.is_scratch(bkid)) {
                        stack[sp] = .{
                            .a = ak[k],
                            .b_slot = bkid & ~value.scratch_bit,
                            .is_perm_b = false,
                        };
                    } else {
                        stack[sp] = .{ .a = ak[k], .b_slot = bkid, .is_perm_b = true };
                    }
                    sp += 1;
                }
            },
            else => return false,
        }
    }
    return true;
}

// ==================================================================== pack & materialize

/// Packs a `ShapeNode` into `out_slots` using master permanent interning.
pub fn pack_node_master(
    schema: *const PackedSchema,
    leaves: *PackedLeafPool,
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    root_node: u16,
    root_val: ValueId,
    out_slots: []LeafId,
) PackError!void {
    assert(root_node < schema.nodes.len);
    assert(root_val != none);
    var stack: [max_shape_depth + 2]struct { ni: u16, val: ValueId, base: u16, k: u16 } = undefined;
    var sp: usize = 1;
    stack[0] = .{ .ni = root_node, .val = root_val, .base = 0, .k = 0 };
    while (sp > 0) {
        const fr = &stack[sp - 1];
        const nd = schema.nodes[fr.ni];
        if (nd.kind == .leaf) {
            out_slots[fr.base] = try leaves.intern_master(gpa, pool, fr.val);
            sp -= 1;
            continue;
        }
        if (nd.kind == .bitset_set) {
            const bu = &schema.bitset_univs[nd.key_start];
            try pack_bitset_words(bu, pool, fr.val, out_slots[fr.base..][0..nd.slot_count]);
            sp -= 1;
            continue;
        }
        if (fr.k == 0) {
            if (!header_matches_slices(pool, nd, fr.val, schema.dom_keys, schema.field_names)) {
                return error.ShapeMismatch;
            }
        }
        if (fr.k >= nd.len) {
            sp -= 1;
            continue;
        }
        const step = schema.child_at(fr.ni, fr.k);
        const cv = pool.fcn_val_at(fr.val, fr.k);
        fr.k += 1;
        stack[sp] = .{ .ni = step.child_node, .val = cv, .base = fr.base + step.rel_slot, .k = 0 };
        sp += 1;
    }
}

/// Callback interface for interning a leaf value in either master or worker context.
pub const LeafInterner = struct {
    ctx: *anyopaque,
    leaves: *const PackedLeafPool,
    intern_fn: *const fn (ctx: *anyopaque, pool: *ValuePool, vid: ValueId) PackError!LeafId,

    pub inline fn intern_leaf(
        self: LeafInterner,
        pool: *ValuePool,
        vid: ValueId,
    ) PackError!LeafId {
        assert(vid != none);
        assert(@intFromPtr(self.ctx) != 0);
        if (self.leaves.fast_perm_leaf(vid)) |lid| return lid;
        return self.intern_fn(self.ctx, pool, vid);
    }
};

/// Packs any `ShapeNode` using an arbitrary `LeafInterner` (master or parallel worker).
pub fn pack_node(
    schema: *const PackedSchema,
    interner: LeafInterner,
    pool: *ValuePool,
    root_node: u16,
    root_val: ValueId,
    out_slots: []LeafId,
) PackError!void {
    assert(root_node < schema.nodes.len);
    assert(root_val != none);
    var stack: [max_shape_depth + 2]struct { ni: u16, val: ValueId, base: u16, k: u16 } = undefined;
    var sp: usize = 1;
    stack[0] = .{ .ni = root_node, .val = root_val, .base = 0, .k = 0 };
    while (sp > 0) {
        const fr = &stack[sp - 1];
        const nd = schema.nodes[fr.ni];
        if (nd.kind == .leaf) {
            out_slots[fr.base] = try interner.intern_leaf(pool, fr.val);
            sp -= 1;
            continue;
        }
        if (nd.kind == .bitset_set) {
            const bu = &schema.bitset_univs[nd.key_start];
            try pack_bitset_words(bu, pool, fr.val, out_slots[fr.base..][0..nd.slot_count]);
            sp -= 1;
            continue;
        }
        if (fr.k == 0) {
            if (!header_matches_slices(pool, nd, fr.val, schema.dom_keys, schema.field_names)) {
                return error.ShapeMismatch;
            }
        }
        if (fr.k >= nd.len) {
            sp -= 1;
            continue;
        }
        const step = schema.child_at(fr.ni, fr.k);
        const cv = pool.fcn_val_at(fr.val, fr.k);
        fr.k += 1;
        stack[sp] = .{ .ni = step.child_node, .val = cv, .base = fr.base + step.rel_slot, .k = 0 };
        sp += 1;
    }
}

/// Materializes a `ShapeNode` from `slots` back into a `ValueId` in `pool` scratch arena.
pub fn materialize_node(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    pool: *ValuePool,
    root_node: u16,
    slots: []const LeafId,
) value.Error!ValueId {
    assert(root_node < schema.nodes.len);
    assert(slots.len >= schema.nodes[root_node].slot_count);
    const root_nd = schema.nodes[root_node];
    if (root_nd.kind == .leaf) return WorkerLeafBuf.val_of(leaves, wbuf, slots[0]);
    if (root_nd.kind == .bitset_set) {
        return materialize_bitset_words(
            &schema.bitset_univs[root_nd.key_start],
            pool,
            slots[0..root_nd.slot_count],
        );
    }
    var frames: [max_shape_depth + 2]struct {
        ni: u16,
        base: u16,
        k: u16,
        val_start: u16,
    } = undefined;
    const vals = &pool.mat_vals;
    var vp: u16 = 0;
    var sp: usize = 1;
    frames[0] = .{ .ni = root_node, .base = 0, .k = 0, .val_start = 0 };
    var last_val: ValueId = none;
    while (sp > 0) {
        const fr = &frames[sp - 1];
        const nd = schema.nodes[fr.ni];
        if (fr.k < nd.len) {
            const step = schema.child_at(fr.ni, fr.k);
            const cnd = schema.nodes[step.child_node];
            fr.k += 1;
            if (cnd.kind == .leaf) {
                vals[vp] = WorkerLeafBuf.val_of(leaves, wbuf, slots[fr.base + step.rel_slot]);
                vp += 1;
            } else {
                frames[sp] = .{
                    .ni = step.child_node,
                    .base = fr.base + step.rel_slot,
                    .k = 0,
                    .val_start = vp,
                };
                sp += 1;
            }
            continue;
        }
        const slice = vals[fr.val_start..vp];
        assert(slice.len == nd.len);
        const built = try build_materialized(schema, pool, nd, slice);
        vp = fr.val_start;
        sp -= 1;
        if (sp == 0) {
            last_val = built;
        } else {
            vals[vp] = built;
            vp += 1;
        }
    }
    assert(last_val != none);
    return last_val;
}

fn build_materialized(
    schema: *const PackedSchema,
    pool: *ValuePool,
    nd: ShapeNode,
    kids: []const ValueId,
) value.Error!ValueId {
    assert(kids.len == nd.len);
    assert(nd.kind != .leaf);
    return switch (nd.kind) {
        .fixed_tuple => pool.mk_tuple_flags(.scratch, kids, @intFromBool(nd.from_fcn)),
        .fixed_record => pool.mk_record_sorted(
            .scratch,
            schema.field_names[nd.key_start..][0..nd.len],
            kids,
        ),
        .fixed_fcn => pool.mk_fcn_sorted(
            .scratch,
            schema.dom_keys[nd.key_start..][0..nd.len],
            kids,
        ),
        .leaf, .bitset_set => unreachable,
    };
}

pub fn pack_bitset_words(
    univ: *const BitsetUniv,
    pool: *ValuePool,
    val: ValueId,
    out_words: []LeafId,
) PackError!void {
    assert(val != none);
    assert(out_words.len == (univ.elems.len + 31) / 32);
    if (!pool.is_set(val) or !pool.enumerable(val)) return error.ShapeMismatch;
    @memset(out_words, 0);
    if (val == pool.empty_set) return;
    const src = if (pool.is_sorted_set(val) or pool.is_raw_set(val))
        val
    else
        pool.elems(val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
    const ks = pool.set_kids_slice(src);
    for (ks) |elem| {
        const bit = (try univ.lookup(pool, elem)) orelse return error.ShapeMismatch;
        out_words[bit >> 5] |= (@as(LeafId, 1) << @intCast(bit & 31));
    }
}

pub fn materialize_bitset_words(
    univ: *const BitsetUniv,
    pool: *ValuePool,
    words: []const LeafId,
) value.Error!ValueId {
    assert(words.len == (univ.elems.len + 31) / 32);
    assert(univ.elems.len <= max_bitset_elems);
    const items = &pool.mat_bitset;
    var n: usize = 0;
    for (words, 0..) |w0, wi| {
        var w = w0;
        const base: usize = wi * 32;
        while (w != 0) {
            const bit: usize = base + @as(usize, @ctz(w));
            assert(bit < univ.elems.len);
            items[n] = univ.elems[bit];
            n += 1;
            w &= w - 1;
        }
    }
    if (n == 0) return pool.empty_set;
    return pool.mk_set_filtered(items[0..n]);
}

pub fn fp_bitset_words(univ: *const BitsetUniv, words: []const LeafId) Fp128 {
    assert(words.len == (univ.elems.len + 31) / 32);
    assert(univ.elems.len == univ.elem_fps.len);
    var cnt: u32 = 0;
    for (words) |w| cnt += @popCount(w);
    const tag_word: u64 = 7;
    var lo = ValuePool.mix_add(ValuePool.hash_seed, tag_word ^ (@as(u64, cnt) << 4));
    var hi = ValuePool.mix_add2(ValuePool.hash_seed2, (tag_word +% 17) ^ (@as(u64, cnt) << 5));
    for (words, 0..) |w0, wi| {
        var w = w0;
        const base: usize = wi * 32;
        while (w != 0) {
            const bit: usize = base + @as(usize, @ctz(w));
            const ef = univ.elem_fps[bit];
            lo = ValuePool.mix_add(lo, ef.lo);
            hi = ValuePool.mix_add2(hi, ef.hi);
            w &= w - 1;
        }
    }
    return .{ .lo = ValuePool.mix_finish(lo) | 1, .hi = ValuePool.mix_finish2(hi) | 1 };
}

// ==================================================================== exact fingerprinting

/// Computes the exact bit-for-bit `ValuePool` 128-bit fingerprint of variable `var_idx` directly
/// from the flat packed `LeafId` row with zero `ValueArena` allocations.
pub fn fingerprint_var(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    var_idx: u16,
    row_slots: []const LeafId,
) Fp128 {
    assert(var_idx < schema.n_vars);
    assert(row_slots.len >= schema.total_slots);
    const root_ni = schema.var_roots[var_idx];
    const start = schema.var_slot_start[var_idx];
    const nd = schema.nodes[root_ni];
    if (nd.kind == .bitset_set) {
        const bu = &schema.bitset_univs[nd.key_start];
        return fp_bitset_words(bu, row_slots[start..][0..nd.slot_count]);
    }
    if (wbuf == null) {
        const gfps = leaves.val_fps.items;
        if (nd.kind == .leaf) return gfps[row_slots[start]];
        if (nd.uniform) {
            const cnd = schema.nodes[nd.child_node];
            if (cnd.kind == .leaf) {
                return fp_flat_1d_g(schema, gfps, nd, row_slots[start..]);
            }
            if (cnd.uniform and schema.nodes[cnd.child_node].kind == .leaf) {
                return fp_flat_2d_g(schema, gfps, nd, cnd, row_slots[start..]);
            }
        }
        return fp_node_general(schema, leaves, null, root_ni, row_slots[start..]);
    }
    if (nd.kind == .leaf) return WorkerLeafBuf.fp_of(leaves, wbuf, row_slots[start]);
    if (nd.uniform) {
        const cnd = schema.nodes[nd.child_node];
        if (cnd.kind == .leaf) {
            return fp_flat_1d(schema, leaves, wbuf, nd, row_slots[start..]);
        }
        if (cnd.uniform and schema.nodes[cnd.child_node].kind == .leaf) {
            return fp_flat_2d(schema, leaves, wbuf, nd, cnd, row_slots[start..]);
        }
    }
    return fp_node_general(schema, leaves, wbuf, root_ni, row_slots[start..]);
}

inline fn fp_flat_1d_g(
    schema: *const PackedSchema,
    gfps: []const Fp128,
    nd: ShapeNode,
    slots: []const LeafId,
) Fp128 {
    assert(nd.kind == .fixed_tuple or nd.kind == .fixed_fcn);
    assert(slots.len >= nd.len);
    const tag_word: u64 = if (nd.kind == .fixed_tuple) 5 else 8;
    var lo = ValuePool.mix_add(ValuePool.hash_seed, tag_word ^ (@as(u64, nd.len) << 4));
    var hi = ValuePool.mix_add2(ValuePool.hash_seed2, (tag_word +% 17) ^ (@as(u64, nd.len) << 5));
    if (nd.kind == .fixed_tuple) {
        for (slots[0..nd.len]) |lid| {
            const vf = gfps[lid];
            lo = ValuePool.mix_add(lo, vf.lo);
            hi = ValuePool.mix_add2(hi, vf.hi);
        }
    } else {
        const dfps = schema.dom_fps[nd.fp_start..][0..nd.len];
        for (slots[0..nd.len], dfps) |lid, kf| {
            const vf = gfps[lid];
            lo = ValuePool.mix_add(ValuePool.mix_add(lo, kf.lo), vf.lo);
            hi = ValuePool.mix_add2(ValuePool.mix_add2(hi, kf.hi), vf.hi);
        }
    }
    return .{ .lo = ValuePool.mix_finish(lo) | 1, .hi = ValuePool.mix_finish2(hi) | 1 };
}

inline fn fp_flat_2d_g(
    schema: *const PackedSchema,
    gfps: []const Fp128,
    outer: ShapeNode,
    inner: ShapeNode,
    slots: []const LeafId,
) Fp128 {
    assert(outer.kind == .fixed_tuple or outer.kind == .fixed_fcn);
    assert(inner.kind == .fixed_tuple or inner.kind == .fixed_fcn);
    const tag_word: u64 = if (outer.kind == .fixed_tuple) 5 else 8;
    var lo = ValuePool.mix_add(ValuePool.hash_seed, tag_word ^ (@as(u64, outer.len) << 4));
    var hi = ValuePool.mix_add2(
        ValuePool.hash_seed2,
        (tag_word +% 17) ^ (@as(u64, outer.len) << 5),
    );
    const stride = inner.len;
    if (outer.kind == .fixed_tuple) {
        var j: u16 = 0;
        while (j < outer.len) : (j += 1) {
            const cf = fp_flat_1d_g(schema, gfps, inner, slots[j * stride ..]);
            lo = ValuePool.mix_add(lo, cf.lo);
            hi = ValuePool.mix_add2(hi, cf.hi);
        }
    } else {
        const dfps = schema.dom_fps[outer.fp_start..][0..outer.len];
        var j: u16 = 0;
        while (j < outer.len) : (j += 1) {
            const kf = dfps[j];
            const cf = fp_flat_1d_g(schema, gfps, inner, slots[j * stride ..]);
            lo = ValuePool.mix_add(ValuePool.mix_add(lo, kf.lo), cf.lo);
            hi = ValuePool.mix_add2(ValuePool.mix_add2(hi, kf.hi), cf.hi);
        }
    }
    return .{ .lo = ValuePool.mix_finish(lo) | 1, .hi = ValuePool.mix_finish2(hi) | 1 };
}

inline fn fp_flat_1d(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    nd: ShapeNode,
    slots: []const LeafId,
) Fp128 {
    assert(nd.kind == .fixed_tuple or nd.kind == .fixed_fcn);
    assert(slots.len >= nd.len);
    const tag_word: u64 = if (nd.kind == .fixed_tuple) 5 else 8;
    var lo = ValuePool.mix_add(ValuePool.hash_seed, tag_word ^ (@as(u64, nd.len) << 4));
    var hi = ValuePool.mix_add2(ValuePool.hash_seed2, (tag_word +% 17) ^ (@as(u64, nd.len) << 5));
    if (nd.kind == .fixed_tuple) {
        var j: u16 = 0;
        while (j < nd.len) : (j += 1) {
            const vf = WorkerLeafBuf.fp_of(leaves, wbuf, slots[j]);
            lo = ValuePool.mix_add(lo, vf.lo);
            hi = ValuePool.mix_add2(hi, vf.hi);
        }
    } else {
        const dfps = schema.dom_fps[nd.fp_start..][0..nd.len];
        var j: u16 = 0;
        while (j < nd.len) : (j += 1) {
            const kf = dfps[j];
            const vf = WorkerLeafBuf.fp_of(leaves, wbuf, slots[j]);
            lo = ValuePool.mix_add(ValuePool.mix_add(lo, kf.lo), vf.lo);
            hi = ValuePool.mix_add2(ValuePool.mix_add2(hi, kf.hi), vf.hi);
        }
    }
    return .{ .lo = ValuePool.mix_finish(lo) | 1, .hi = ValuePool.mix_finish2(hi) | 1 };
}

inline fn fp_flat_2d(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    outer: ShapeNode,
    inner: ShapeNode,
    slots: []const LeafId,
) Fp128 {
    assert(outer.kind == .fixed_tuple or outer.kind == .fixed_fcn);
    assert(inner.kind == .fixed_tuple or inner.kind == .fixed_fcn);
    const tag_word: u64 = if (outer.kind == .fixed_tuple) 5 else 8;
    var lo = ValuePool.mix_add(ValuePool.hash_seed, tag_word ^ (@as(u64, outer.len) << 4));
    var hi = ValuePool.mix_add2(
        ValuePool.hash_seed2,
        (tag_word +% 17) ^ (@as(u64, outer.len) << 5),
    );
    const stride = inner.len;
    if (outer.kind == .fixed_tuple) {
        var j: u16 = 0;
        while (j < outer.len) : (j += 1) {
            const cf = fp_flat_1d(schema, leaves, wbuf, inner, slots[j * stride ..]);
            lo = ValuePool.mix_add(lo, cf.lo);
            hi = ValuePool.mix_add2(hi, cf.hi);
        }
    } else {
        const dfps = schema.dom_fps[outer.fp_start..][0..outer.len];
        var j: u16 = 0;
        while (j < outer.len) : (j += 1) {
            const kf = dfps[j];
            const cf = fp_flat_1d(schema, leaves, wbuf, inner, slots[j * stride ..]);
            lo = ValuePool.mix_add(ValuePool.mix_add(lo, kf.lo), cf.lo);
            hi = ValuePool.mix_add2(ValuePool.mix_add2(hi, kf.hi), cf.hi);
        }
    }
    return .{ .lo = ValuePool.mix_finish(lo) | 1, .hi = ValuePool.mix_finish2(hi) | 1 };
}

pub inline fn slot_term_lo(slot: usize, fp_lo: u64) u64 {
    assert(slot < max_flat_slots);
    assert(fp_lo != 0);
    const mul: u64 = ((@as(u64, slot) *% 0x9E37_79B9_7F4A_7C15) +% 0xBF58_476D_1CE4_E5B9) | 1;
    const x = (fp_lo ^ (@as(u64, slot) *% 0x94D0_49BB_1331_11EB)) *% mul;
    return x ^ (x >> 31);
}

pub inline fn slot_term_hi(slot: usize, fp_hi: u64) u64 {
    assert(slot < max_flat_slots);
    assert(fp_hi != 0);
    const mul: u64 = ((@as(u64, slot) *% 0x517C_C1B7_2722_0A95) +% 0x94D0_49BB_1331_11EB) | 1;
    const x = (fp_hi ^ (@as(u64, slot) *% 0xBF58_476D_1CE4_E5B9)) *% mul;
    return x ^ (x >> 31);
}

inline fn raw_word_fp(w: LeafId) Fp128 {
    const x: u64 = @as(u64, w) +% 1;
    assert(x >= 1 and x <= (@as(u64, std.math.maxInt(LeafId)) + 1));
    const lo = (x *% 0x9E37_79B9_7F4A_7C15) | 1;
    const hi = (x *% 0xBF58_476D_1CE4_E5B9) | 1;
    assert(lo != 0 and hi != 0);
    return .{ .lo = lo, .hi = hi };
}

/// Full slot-level XOR accumulator for an initial packed state (all global leaves).
pub fn slot_fp_full(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    slots: []const LeafId,
) Fp128 {
    assert(schema.active);
    assert(slots.len == schema.total_slots);
    const gfps = leaves.val_fps.items;
    var lo: u64 = 0;
    var hi: u64 = 0;
    const vmask = schema.view_var_mask;
    if (!schema.has_raw_slots) {
        for (slots, 0..) |lid, s| {
            if ((vmask & (@as(u64, 1) << @intCast(schema.slot_var_idx[s]))) == 0) continue;
            const vf = gfps[lid];
            lo ^= slot_term_lo(s, vf.lo);
            hi ^= slot_term_hi(s, vf.hi);
        }
    } else {
        for (slots, 0..) |lid, s| {
            if ((vmask & (@as(u64, 1) << @intCast(schema.slot_var_idx[s]))) == 0) continue;
            const vf = if (schema.slot_is_raw[s]) raw_word_fp(lid) else gfps[lid];
            lo ^= slot_term_lo(s, vf.lo);
            hi ^= slot_term_hi(s, vf.hi);
        }
    }
    return .{ .lo = lo, .hi = hi };
}

pub const SlotStepFp = struct {
    acc: Fp128,
    changed_mask: u64,
    dirty_mask: SlotMask = slot_mask_empty,
};

/// Single-pass transition diff + O(changed_slots) incremental 128-bit XOR fingerprint update.
pub inline fn slot_fp_delta(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active);
    assert(cur_slots.len == schema.total_slots and nxt_slots.len == schema.total_slots);
    if (schema.has_raw_slots) {
        return if (cur_slots.len <= 64)
            slot_fp_delta_raw64(schema, leaves, wbuf, cur_slots, nxt_slots, cur_acc)
        else
            slot_fp_delta_raw(schema, leaves, wbuf, cur_slots, nxt_slots, cur_acc);
    }
    if (cur_slots.len <= 64) {
        return slot_fp_delta64(schema, leaves, wbuf, cur_slots, nxt_slots, cur_acc);
    }
    return slot_fp_delta_wide(schema, leaves, wbuf, cur_slots, nxt_slots, cur_acc);
}

inline fn slot_fp_delta64(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active and cur_slots.len <= 64);
    assert(cur_slots.len == schema.total_slots and nxt_slots.len == schema.total_slots);
    const gfps = leaves.val_fps.items;
    const sv = schema.slot_var_idx[0..schema.total_slots];
    var lo = cur_acc.lo;
    var hi = cur_acc.hi;
    var changed: u64 = 0;
    var d0: u64 = 0;
    const has_local = if (wbuf) |wb|
        wb.vals.items.len > 0 or wb.ephem_fps.items.len > 0
    else
        false;
    var s_base: usize = 0;
    while (s_base + 8 <= cur_slots.len) : (s_base += 8) {
        const va: @Vector(8, u32) = cur_slots[s_base..][0..8].*;
        const vb: @Vector(8, u32) = nxt_slots[s_base..][0..8].*;
        var diff: u8 = @bitCast(va != vb);
        while (diff != 0) {
            const s = s_base + @ctz(diff);
            diff &= diff - 1;
            apply_slot_delta64(
                schema.view_var_mask,
                gfps,
                leaves,
                wbuf,
                has_local,
                sv[s],
                s,
                cur_slots[s],
                nxt_slots[s],
                &lo,
                &hi,
                &changed,
                &d0,
            );
        }
    }
    while (s_base < cur_slots.len) : (s_base += 1) {
        if (cur_slots[s_base] == nxt_slots[s_base]) continue;
        apply_slot_delta64(
            schema.view_var_mask,
            gfps,
            leaves,
            wbuf,
            has_local,
            sv[s_base],
            s_base,
            cur_slots[s_base],
            nxt_slots[s_base],
            &lo,
            &hi,
            &changed,
            &d0,
        );
    }
    return .{
        .acc = .{ .lo = lo, .hi = hi },
        .changed_mask = changed,
        .dirty_mask = .{ d0, 0, 0, 0 },
    };
}

noinline fn slot_fp_delta_wide(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active and cur_slots.len > 64);
    assert(cur_slots.len == schema.total_slots and nxt_slots.len == schema.total_slots);
    const gfps = leaves.val_fps.items;
    const sv = schema.slot_var_idx[0..schema.total_slots];
    var lo = cur_acc.lo;
    var hi = cur_acc.hi;
    var changed: u64 = 0;
    var dmask = slot_mask_empty;
    const has_local = if (wbuf) |wb|
        wb.vals.items.len > 0 or wb.ephem_fps.items.len > 0
    else
        false;
    var s_base: usize = 0;
    while (s_base + 8 <= cur_slots.len) : (s_base += 8) {
        const va: @Vector(8, u32) = cur_slots[s_base..][0..8].*;
        const vb: @Vector(8, u32) = nxt_slots[s_base..][0..8].*;
        var diff: u8 = @bitCast(va != vb);
        while (diff != 0) {
            const s = s_base + @ctz(diff);
            diff &= diff - 1;
            apply_slot_delta(
                schema.view_var_mask,
                gfps,
                leaves,
                wbuf,
                has_local,
                sv[s],
                s,
                cur_slots[s],
                nxt_slots[s],
                &lo,
                &hi,
                &changed,
                &dmask,
            );
        }
    }
    while (s_base < cur_slots.len) : (s_base += 1) {
        if (cur_slots[s_base] == nxt_slots[s_base]) continue;
        apply_slot_delta(
            schema.view_var_mask,
            gfps,
            leaves,
            wbuf,
            has_local,
            sv[s_base],
            s_base,
            cur_slots[s_base],
            nxt_slots[s_base],
            &lo,
            &hi,
            &changed,
            &dmask,
        );
    }
    return .{ .acc = .{ .lo = lo, .hi = hi }, .changed_mask = changed, .dirty_mask = dmask };
}

inline fn apply_slot_delta64(
    view_mask: u64,
    gfps: []const Fp128,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    has_local: bool,
    vi: u8,
    s: usize,
    old_lid: LeafId,
    new_lid: LeafId,
    lo: *u64,
    hi: *u64,
    changed: *u64,
    d0: *u64,
) void {
    assert(old_lid != new_lid and s < 64);
    const vbit: u64 = @as(u64, 1) << @intCast(vi);
    changed.* |= vbit;
    d0.* |= (@as(u64, 1) << @intCast(s));
    if ((view_mask & vbit) == 0) return;
    const of = gfps[old_lid];
    const nf = if (has_local) WorkerLeafBuf.fp_of(leaves, wbuf, new_lid) else gfps[new_lid];
    lo.* ^= slot_term_lo(s, of.lo) ^ slot_term_lo(s, nf.lo);
    hi.* ^= slot_term_hi(s, of.hi) ^ slot_term_hi(s, nf.hi);
}

inline fn apply_slot_delta(
    view_mask: u64,
    gfps: []const Fp128,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    has_local: bool,
    vi: u8,
    s: usize,
    old_lid: LeafId,
    new_lid: LeafId,
    lo: *u64,
    hi: *u64,
    changed: *u64,
    dmask: *SlotMask,
) void {
    assert(old_lid != new_lid and s < max_flat_slots);
    const vbit: u64 = @as(u64, 1) << @intCast(vi);
    changed.* |= vbit;
    slot_mask_set(dmask, s);
    if ((view_mask & vbit) == 0) return;
    const of = gfps[old_lid];
    const nf = if (has_local) WorkerLeafBuf.fp_of(leaves, wbuf, new_lid) else gfps[new_lid];
    lo.* ^= slot_term_lo(s, of.lo) ^ slot_term_lo(s, nf.lo);
    hi.* ^= slot_term_hi(s, of.hi) ^ slot_term_hi(s, nf.hi);
}

inline fn apply_slot_delta_raw64(
    schema: *const PackedSchema,
    gfps: []const Fp128,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    has_local: bool,
    vi: u8,
    s: usize,
    old_lid: LeafId,
    new_lid: LeafId,
    lo: *u64,
    hi: *u64,
    changed: *u64,
    d0: *u64,
) void {
    assert(old_lid != new_lid and s < 64);
    const vbit: u64 = @as(u64, 1) << @intCast(vi);
    changed.* |= vbit;
    d0.* |= (@as(u64, 1) << @intCast(s));
    if ((schema.view_var_mask & vbit) == 0) return;
    const raw = schema.slot_is_raw[s];
    const of = if (raw) raw_word_fp(old_lid) else gfps[old_lid];
    const nf = if (raw)
        raw_word_fp(new_lid)
    else if (has_local)
        WorkerLeafBuf.fp_of(leaves, wbuf, new_lid)
    else
        gfps[new_lid];
    lo.* ^= slot_term_lo(s, of.lo) ^ slot_term_lo(s, nf.lo);
    hi.* ^= slot_term_hi(s, of.hi) ^ slot_term_hi(s, nf.hi);
}

inline fn slot_fp_delta_raw64(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active and schema.has_raw_slots and cur_slots.len <= 64);
    assert(cur_slots.len == schema.total_slots and nxt_slots.len == schema.total_slots);
    const gfps = leaves.val_fps.items;
    const sv = schema.slot_var_idx[0..schema.total_slots];
    var lo = cur_acc.lo;
    var hi = cur_acc.hi;
    var changed: u64 = 0;
    var d0: u64 = 0;
    const has_local = if (wbuf) |wb|
        wb.vals.items.len > 0 or wb.ephem_fps.items.len > 0
    else
        false;
    var s_base: usize = 0;
    while (s_base + 8 <= cur_slots.len) : (s_base += 8) {
        const va: @Vector(8, u32) = cur_slots[s_base..][0..8].*;
        const vb: @Vector(8, u32) = nxt_slots[s_base..][0..8].*;
        var diff: u8 = @bitCast(va != vb);
        while (diff != 0) {
            const s = s_base + @ctz(diff);
            diff &= diff - 1;
            apply_slot_delta_raw64(
                schema,
                gfps,
                leaves,
                wbuf,
                has_local,
                sv[s],
                s,
                cur_slots[s],
                nxt_slots[s],
                &lo,
                &hi,
                &changed,
                &d0,
            );
        }
    }
    while (s_base < cur_slots.len) : (s_base += 1) {
        if (cur_slots[s_base] == nxt_slots[s_base]) continue;
        apply_slot_delta_raw64(
            schema,
            gfps,
            leaves,
            wbuf,
            has_local,
            sv[s_base],
            s_base,
            cur_slots[s_base],
            nxt_slots[s_base],
            &lo,
            &hi,
            &changed,
            &d0,
        );
    }
    return .{
        .acc = .{ .lo = lo, .hi = hi },
        .changed_mask = changed,
        .dirty_mask = .{ d0, 0, 0, 0 },
    };
}

inline fn apply_slot_delta_raw(
    schema: *const PackedSchema,
    gfps: []const Fp128,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    has_local: bool,
    vi: u8,
    s: usize,
    old_lid: LeafId,
    new_lid: LeafId,
    lo: *u64,
    hi: *u64,
    changed: *u64,
    dmask: *SlotMask,
) void {
    assert(old_lid != new_lid and s < max_flat_slots);
    const vbit: u64 = @as(u64, 1) << @intCast(vi);
    changed.* |= vbit;
    slot_mask_set(dmask, s);
    if ((schema.view_var_mask & vbit) == 0) return;
    const raw = schema.slot_is_raw[s];
    const of = if (raw) raw_word_fp(old_lid) else gfps[old_lid];
    const nf = if (raw)
        raw_word_fp(new_lid)
    else if (has_local)
        WorkerLeafBuf.fp_of(leaves, wbuf, new_lid)
    else
        gfps[new_lid];
    lo.* ^= slot_term_lo(s, of.lo) ^ slot_term_lo(s, nf.lo);
    hi.* ^= slot_term_hi(s, of.hi) ^ slot_term_hi(s, nf.hi);
}

noinline fn slot_fp_delta_raw(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active and schema.has_raw_slots);
    assert(cur_slots.len == schema.total_slots and nxt_slots.len == schema.total_slots);
    const gfps = leaves.val_fps.items;
    const sv = schema.slot_var_idx[0..schema.total_slots];
    var lo = cur_acc.lo;
    var hi = cur_acc.hi;
    var changed: u64 = 0;
    var dmask = slot_mask_empty;
    const has_local = if (wbuf) |wb|
        wb.vals.items.len > 0 or wb.ephem_fps.items.len > 0
    else
        false;
    var s_base: usize = 0;
    while (s_base + 8 <= cur_slots.len) : (s_base += 8) {
        const va: @Vector(8, u32) = cur_slots[s_base..][0..8].*;
        const vb: @Vector(8, u32) = nxt_slots[s_base..][0..8].*;
        var diff: u8 = @bitCast(va != vb);
        while (diff != 0) {
            const s = s_base + @ctz(diff);
            diff &= diff - 1;
            apply_slot_delta_raw(
                schema,
                gfps,
                leaves,
                wbuf,
                has_local,
                sv[s],
                s,
                cur_slots[s],
                nxt_slots[s],
                &lo,
                &hi,
                &changed,
                &dmask,
            );
        }
    }
    while (s_base < cur_slots.len) : (s_base += 1) {
        if (cur_slots[s_base] == nxt_slots[s_base]) continue;
        apply_slot_delta_raw(
            schema,
            gfps,
            leaves,
            wbuf,
            has_local,
            sv[s_base],
            s_base,
            cur_slots[s_base],
            nxt_slots[s_base],
            &lo,
            &hi,
            &changed,
            &dmask,
        );
    }
    return .{ .acc = .{ .lo = lo, .hi = hi }, .changed_mask = changed, .dirty_mask = dmask };
}

const FpFrame = struct {
    ni: u16,
    base: u16,
    k: u16,
    lo: u64,
    hi: u64,
};

fn fp_node_general(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    root_ni: u16,
    slots: []const LeafId,
) Fp128 {
    assert(root_ni < schema.nodes.len);
    assert(slots.len >= schema.nodes[root_ni].slot_count);
    var stack: [max_shape_depth + 2]FpFrame = undefined;
    const rnd = schema.nodes[root_ni];
    var sp: usize = 1;
    stack[0] = init_fp_frame(root_ni, rnd, 0);
    var res: Fp128 = .zero;
    while (sp > 0) {
        const fr = &stack[sp - 1];
        const nd = schema.nodes[fr.ni];
        if (fr.k < nd.len) {
            const idx = fr.k;
            const step = schema.child_at(fr.ni, idx);
            const cnd = schema.nodes[step.child_node];
            fr.k += 1;
            if (cnd.kind == .leaf) {
                const vf = WorkerLeafBuf.fp_of(leaves, wbuf, slots[fr.base + step.rel_slot]);
                mix_child_fp(schema, nd, idx, vf, &fr.lo, &fr.hi);
            } else {
                stack[sp] = init_fp_frame(step.child_node, cnd, fr.base + step.rel_slot);
                sp += 1;
            }
            continue;
        }
        res = .{
            .lo = ValuePool.mix_finish(fr.lo) | 1,
            .hi = ValuePool.mix_finish2(fr.hi) | 1,
        };
        sp -= 1;
        if (sp > 0) {
            const p = &stack[sp - 1];
            const pnd = schema.nodes[p.ni];
            mix_child_fp(schema, pnd, p.k - 1, res, &p.lo, &p.hi);
        }
    }
    assert(!res.is_zero());
    return res;
}

inline fn init_fp_frame(ni: u16, nd: ShapeNode, base: u16) FpFrame {
    assert(nd.kind != .leaf);
    assert(nd.len > 0);
    const tag_word: u64 = switch (nd.kind) {
        .fixed_tuple => 5,
        .fixed_record => 6,
        .fixed_fcn => 8,
        .leaf, .bitset_set => unreachable,
    };
    return .{
        .ni = ni,
        .base = base,
        .k = 0,
        .lo = ValuePool.mix_add(ValuePool.hash_seed, tag_word ^ (@as(u64, nd.len) << 4)),
        .hi = ValuePool.mix_add2(ValuePool.hash_seed2, (tag_word +% 17) ^ (@as(u64, nd.len) << 5)),
    };
}

inline fn mix_child_fp(
    schema: *const PackedSchema,
    nd: ShapeNode,
    idx: u16,
    vf: Fp128,
    lo: *u64,
    hi: *u64,
) void {
    assert(idx < nd.len);
    assert(!vf.is_zero());
    if (nd.kind == .fixed_tuple) {
        lo.* = ValuePool.mix_add(lo.*, vf.lo);
        hi.* = ValuePool.mix_add2(hi.*, vf.hi);
        return;
    }
    const kf = schema.dom_fps[nd.fp_start + idx];
    lo.* = ValuePool.mix_add(ValuePool.mix_add(lo.*, kf.lo), vf.lo);
    hi.* = ValuePool.mix_add2(ValuePool.mix_add2(hi.*, kf.hi), vf.hi);
}

// ==================================================================== worker op cache

/// Tiny per-worker L1-resident direct-mapped memo cache for pure permanent-ID leaf operations
/// (`Tail`, `Append`, `SetCup`, `SetDiff`). Entries map `(perm_a, perm_b) -> perm_res` and are
/// strictly read-only safe because permanent IDs in `arenas[0]` are immutable.
pub const WorkerOpCache = struct {
    pub const size: usize = 512;
    pub const mask: usize = size - 1;
    pub const hash_mul_a: u32 = 0x9E37_79B1;
    pub const hash_mul_b: u32 = 0x85EB_CA77;
    pub const hash_mul_op: u32 = 0xC2B2_AE3D;

    pub const Entry = extern struct {
        a: ValueId = none,
        b: ValueId = none,
        res: ValueId = none,
        op: u8 = 0,
        _pad: [3]u8 = .{ 0, 0, 0 },
    };

    comptime {
        assert(@sizeOf(Entry) == 16);
    }

    entries: [size]Entry = .{Entry{}} ** size,

    pub const op_tail: u8 = 1;
    pub const op_append: u8 = 2;
    pub const op_cup: u8 = 3;
    pub const op_diff: u8 = 4;
    pub const op_cup_elem: u8 = 5;
    pub const op_diff_elem: u8 = 6;

    pub inline fn get(self: *const WorkerOpCache, op: u8, a: ValueId, b: ValueId) ?ValueId {
        assert(op >= 1 and op <= 6);
        assert(!ValuePool.is_scratch(a));
        const idx = hash_key(op, a, b);
        const e = self.entries[idx];
        if (e.op == op and e.a == a and e.b == b) return e.res;
        return null;
    }

    pub inline fn put(self: *WorkerOpCache, op: u8, a: ValueId, b: ValueId, res: ValueId) void {
        assert(op >= 1 and op <= 6);
        assert(!ValuePool.is_scratch(a) and !ValuePool.is_scratch(res));
        const idx = hash_key(op, a, b);
        self.entries[idx] = .{ .op = op, .a = a, .b = b, .res = res };
    }

    pub fn clear(self: *WorkerOpCache) void {
        assert(self.entries.len == size);
        assert(std.math.isPowerOfTwo(size));
        @memset(&self.entries, .{});
    }

    inline fn hash_key(op: u8, a: ValueId, b: ValueId) usize {
        assert(op >= 1 and op <= 6);
        assert(size == mask + 1);
        const h: u32 = (a *% hash_mul_a) ^ (b *% hash_mul_b) ^ (@as(u32, op) *% hash_mul_op);
        return @intCast((h ^ (h >> 16)) & mask);
    }
};

/// Pure membership test `val in set`; returns `null` when a `filter_set` requires fallback.
pub fn fast_set_mem(pool: *ValuePool, val: ValueId, set: ValueId) value.Error!?bool {
    assert(val != none and set != none);
    assert(pool.empty_set != none);
    if (try pool.try_fast_contains(set, val)) |yes| return yes;
    const base = try pool.mem_begin(set, val);
    while (true) {
        switch (try pool.mem_step(base, null)) {
            .done => |b| return b,
            .filter => {
                value.truncate_list(&pool.mem_stack, base);
                return null;
            },
        }
    }
}

pub const max_range_caches: usize = 64;

/// Per-range-set membership cache indexed by global `LeafId`.
/// Populated on the master thread before parallel levels so workers read lock-free.
pub const LeafRangeCache = struct {
    pub const unknown: u8 = 0;
    pub const not_member: u8 = 1;
    pub const is_member: u8 = 2;
    pub const fallback: u8 = 3;

    rows: [max_range_caches]std.ArrayList(u8) = .{std.ArrayList(u8).empty} ** max_range_caches,
    num_sets: usize = 0,

    pub const empty: LeafRangeCache = .{};

    pub fn deinit(self: *LeafRangeCache, gpa: std.mem.Allocator) void {
        assert(self.num_sets <= max_range_caches);
        for (&self.rows) |*r| r.deinit(gpa);
        self.* = .empty;
        assert(self.num_sets == 0);
    }

    pub inline fn query(self: *const LeafRangeCache, cache_idx: u16, lid: LeafId) u8 {
        assert(self.num_sets <= max_range_caches);
        if ((lid & local_leaf_bit) != 0) return unknown;
        if (cache_idx >= self.num_sets) return unknown;
        const row = self.rows[cache_idx].items;
        if (lid >= row.len) return unknown;
        return row[lid];
    }

    /// Populates membership entries for all newly interned global leaves.
    pub fn sync(
        self: *LeafRangeCache,
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        leaves: *const PackedLeafPool,
        range_sets: []const ValueId,
        range_var_masks: *const [max_range_caches]u64,
    ) error{OutOfMemory}!void {
        assert(pool.shared_perm == null);
        assert(range_sets.len <= max_range_caches);
        const n_sets = @min(range_sets.len, max_range_caches);
        const n_leaves: usize = @min(leaves.count(), max_leaf_cache_entries);
        self.num_sets = n_sets;
        if (n_sets == 0 or n_leaves == 0) return;
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        var ri: usize = 0;
        while (ri < n_sets) : (ri += 1) {
            const rset = range_sets[ri];
            const vmask = range_var_masks[ri];
            const row = &self.rows[ri];
            if (row.items.len >= n_leaves) continue;
            const start = row.items.len;
            try row.ensureTotalCapacity(gpa, n_leaves);
            const check_all = n_leaves <= 512;
            var lid: usize = start;
            while (lid < n_leaves) : (lid += 1) {
                if (!check_all and vmask != 0 and
                    (leaves.var_mask_of(@intCast(lid)) & vmask) == 0)
                {
                    row.appendAssumeCapacity(unknown);
                    continue;
                }
                const lvid = leaves.val_of(@intCast(lid));
                const st: u8 = blk: {
                    const m = fast_set_mem(pool, lvid, rset) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => {
                            pool.restore_err_len(err_len);
                            break :blk fallback;
                        },
                    };
                    break :blk if (m) |b| (if (b) is_member else not_member) else fallback;
                };
                row.appendAssumeCapacity(st);
            }
        }
    }
};

/// Adaptive-width flat storage for all recorded packed state rows (`u8` -> `u16` -> `u32`).
/// Stores `1 B/slot` while all leaves fit in `0..255`, widening lazily only if larger IDs arrive.
pub const PackedRowStore = struct {
    pub const Width = enum(u8) { w8, w16, w32 };

    width: Width = .w8,
    stride: u16 = 0,
    count: u32 = 0,
    b8: std.ArrayList(u8) = .empty,
    b16: std.ArrayList(u16) = .empty,
    b32: std.ArrayList(LeafId) = .empty,

    pub const empty: PackedRowStore = .{};

    pub fn init(stride: u16, has_raw_slots: bool) PackedRowStore {
        assert(stride > 0 and stride <= max_flat_slots);
        return .{
            .width = if (has_raw_slots) .w32 else .w8,
            .stride = stride,
        };
    }

    pub fn deinit(self: *PackedRowStore, gpa: std.mem.Allocator) void {
        assert(self.count == 0 or self.stride > 0);
        self.b8.deinit(gpa);
        self.b16.deinit(gpa);
        self.b32.deinit(gpa);
        self.* = .empty;
        assert(self.count == 0);
    }

    pub fn clear(self: *PackedRowStore) void {
        assert(self.count == 0 or self.stride > 0);
        self.b8.clearRetainingCapacity();
        self.b16.clearRetainingCapacity();
        self.b32.clearRetainingCapacity();
        self.count = 0;
        assert(self.count == 0);
    }

    pub fn ensure_width(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        max_lid: LeafId,
    ) error{OutOfMemory}!void {
        assert(self.stride > 0);
        const want: Width = if (max_lid > 0xFFFF)
            .w32
        else if (max_lid > 0xFF)
            .w16
        else
            .w8;
        if (@intFromEnum(want) <= @intFromEnum(self.width)) return;
        try self.widen_to(gpa, want);
    }

    fn widen_to(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        target: Width,
    ) error{OutOfMemory}!void {
        assert(@intFromEnum(target) > @intFromEnum(self.width));
        const total = @as(usize, self.count) * self.stride;
        switch (target) {
            .w16 => {
                assert(self.width == .w8 and self.b8.items.len == total);
                var dst: std.ArrayList(u16) = .empty;
                errdefer dst.deinit(gpa);
                try dst.ensureTotalCapacityPrecise(gpa, total);
                for (self.b8.items) |v| dst.appendAssumeCapacity(v);
                self.b8.clearAndFree(gpa);
                self.b16 = dst;
            },
            .w32 => {
                var dst: std.ArrayList(LeafId) = .empty;
                errdefer dst.deinit(gpa);
                try dst.ensureTotalCapacityPrecise(gpa, total);
                if (self.width == .w8) {
                    assert(self.b8.items.len == total);
                    for (self.b8.items) |v| dst.appendAssumeCapacity(v);
                    self.b8.clearAndFree(gpa);
                } else {
                    assert(self.width == .w16 and self.b16.items.len == total);
                    for (self.b16.items) |v| dst.appendAssumeCapacity(v);
                    self.b16.clearAndFree(gpa);
                }
                self.b32 = dst;
            },
            .w8 => unreachable,
        }
        self.width = target;
    }

    pub fn append_row(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        slots: []const LeafId,
    ) error{OutOfMemory}!void {
        assert(slots.len == self.stride and self.stride > 0);
        if (self.width != .w32) {
            var hi: LeafId = 0;
            for (slots) |v| hi |= v;
            try self.ensure_width(gpa, hi);
        }
        switch (self.width) {
            .w8 => {
                try self.b8.ensureUnusedCapacity(gpa, slots.len);
                for (slots) |v| self.b8.appendAssumeCapacity(@intCast(v));
            },
            .w16 => {
                try self.b16.ensureUnusedCapacity(gpa, slots.len);
                for (slots) |v| self.b16.appendAssumeCapacity(@intCast(v));
            },
            .w32 => try self.b32.appendSlice(gpa, slots),
        }
        self.count += 1;
        assert(self.len_slots() == @as(usize, self.count) * self.stride);
    }

    /// Reserves `extra` rows at the current width for parallel disjoint writes via `write_row`.
    pub fn reserve_rows(
        self: *PackedRowStore,
        gpa: std.mem.Allocator,
        extra: u32,
    ) error{OutOfMemory}!void {
        assert(self.stride > 0 and self.stride <= max_flat_slots);
        if (extra == 0) return;
        const next_count = self.count + extra;
        const total = @as(usize, next_count) * self.stride;
        switch (self.width) {
            .w8 => try self.b8.resize(gpa, total),
            .w16 => try self.b16.resize(gpa, total),
            .w32 => try self.b32.resize(gpa, total),
        }
        self.count = next_count;
        assert(self.len_slots() == total);
    }

    /// Writes `slots` into reserved row `sid`. Safe for concurrent writes to distinct `sid`s.
    pub inline fn write_row(self: *PackedRowStore, sid: u32, slots: []const LeafId) void {
        assert(sid < self.count and slots.len == self.stride);
        assert(self.stride > 0 and self.stride <= max_flat_slots);
        const off = @as(usize, sid) * self.stride;
        switch (self.width) {
            .w8 => {
                const dst = self.b8.items[off..][0..self.stride];
                for (slots, 0..) |v, i| dst[i] = @intCast(v);
            },
            .w16 => {
                const dst = self.b16.items[off..][0..self.stride];
                for (slots, 0..) |v, i| dst[i] = @intCast(v);
            },
            .w32 => @memcpy(self.b32.items[off..][0..self.stride], slots),
        }
    }

    pub inline fn len_slots(self: *const PackedRowStore) usize {
        assert(self.stride <= max_flat_slots);
        return switch (self.width) {
            .w8 => self.b8.items.len,
            .w16 => self.b16.items.len,
            .w32 => self.b32.items.len,
        };
    }

    pub inline fn read_row(
        self: *const PackedRowStore,
        sid: u32,
        buf: *[max_flat_slots]LeafId,
    ) []const LeafId {
        assert(sid < self.count and self.stride > 0);
        const off = @as(usize, sid) * self.stride;
        switch (self.width) {
            .w8 => {
                const src = self.b8.items[off..][0..self.stride];
                for (src, 0..) |v, i| buf[i] = v;
                return buf[0..self.stride];
            },
            .w16 => {
                const src = self.b16.items[off..][0..self.stride];
                for (src, 0..) |v, i| buf[i] = v;
                return buf[0..self.stride];
            },
            .w32 => return self.b32.items[off..][0..self.stride],
        }
    }
};

// ==================================================================== tests

const testing = std.testing;

test "packed_row: schema inference, pack/materialize, and exact Fp128 match across shapes" {
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(testing.allocator);
    defer strs.deinit(testing.allocator);
    var pool: ValuePool = undefined;
    try pool.init_in_place(testing.allocator, &strs);
    defer pool.deinit();

    const n1 = try pool.mk_int(1);
    const n2 = try pool.mk_int(2);
    const n3 = try pool.mk_int(3);
    const n0 = try pool.mk_int(0);
    const v0 = try pool.promote(
        try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n1, n2, n3 }),
    );
    const r0 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n0, n1, n2 });
    const r1 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n2, n0, n1 });
    const r2 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ n1, n2, n0 });
    const v1 = try pool.promote(
        try pool.mk_fcn_sorted(.scratch, &.{ n1, n2, n3 }, &.{ r0, r1, r2 }),
    );

    const fa = try strs.intern(testing.allocator, "a");
    const fb = try strs.intern(testing.allocator, "b");
    const s1 = try pool.mk_set(&.{n1});
    const rec0 = try pool.mk_record(&.{ fa, fb }, &.{ n0, pool.empty_set });
    const rec1 = try pool.mk_record(&.{ fa, fb }, &.{ n1, s1 });
    const rec2 = try pool.mk_record(&.{ fa, fb }, &.{ n2, pool.empty_set });
    const v2 = try pool.promote(try pool.mk_fcn_sorted(
        .scratch,
        &.{ n0, n1, n2 },
        &.{ rec0, rec1, rec2 },
    ));

    const m1 = try pool.mk_model(try strs.intern(testing.allocator, "m1"));
    const m2 = try pool.mk_model(try strs.intern(testing.allocator, "m2"));
    const v3 = try pool.promote(try pool.mk_fcn_sorted(.scratch, &.{ m1, m2 }, &.{ n1, n2 }));
    const v4 = try pool.promote(s1);
    pool.reset_scratch();

    const init_row = [_]ValueId{ v0, v1, v2, v3, v4 };
    var schema = try PackedSchema.infer_from_inits(testing.allocator, &pool, &init_row, 5);
    defer schema.deinit(testing.allocator);
    try testing.expect(schema.active);
    try testing.expectEqual(@as(u16, 21), schema.total_slots);

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(testing.allocator);
    var slots: [max_flat_slots]LeafId = undefined;
    for (init_row, 0..) |val, vi| {
        const st = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        try pack_node_master(
            &schema,
            &leaves,
            testing.allocator,
            &pool,
            schema.var_roots[vi],
            val,
            slots[st..][0..cnt],
        );
    }

    for (init_row, 0..) |val, vi| {
        const expected_fp = try pool.value_fp(val);
        const packed_fp = fingerprint_var(&schema, &leaves, null, @intCast(vi), slots[0..21]);
        try testing.expect(expected_fp.eql(packed_fp));

        const st = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        const mat = try materialize_node(
            &schema,
            &leaves,
            null,
            &pool,
            schema.var_roots[vi],
            slots[st..][0..cnt],
        );
        try testing.expect(try pool.value_eq(val, mat));
    }

    const bad_v3 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2 }, &.{ n1, n2 });
    const res = pack_node_master(
        &schema,
        &leaves,
        testing.allocator,
        &pool,
        schema.var_roots[3],
        bad_v3,
        slots[schema.var_slot_start[3]..][0..schema.var_slot_count[3]],
    );
    try testing.expectError(error.ShapeMismatch, res);
}

test "packed_row: slot_fp_delta matches slot_fp_full across mutation orders" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();
    const fx = try strs.intern(gpa, "x");
    const fy = try strs.intern(gpa, "y");
    const n1 = try pool.mk_int(1);
    const n2 = try pool.mk_int(2);
    const r0 = try pool.mk_record_sorted(.scratch, &.{ fx, fy }, &.{ n1, n2 });
    const f0 = try pool.mk_fcn_sorted(.scratch, &.{ n1, n2 }, &.{ r0, r0 });
    const p0 = try pool.promote(f0);
    var schema = try PackedSchema.infer_from_inits(gpa, &pool, &.{p0}, 1);
    defer schema.deinit(gpa);
    try testing.expect(schema.active and schema.total_slots == 4);
    const s1x = schema.resolve_field_leaf_slot(&pool, 0, n1, fx);
    const s2y = schema.resolve_field_leaf_slot(&pool, 0, n2, fy);
    try testing.expect(s1x != null and s2y != null and s1x.? != s2y.?);
    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    var row0: [4]LeafId = undefined;
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], p0, &row0);
    const l9 = try leaves.intern_perm(gpa, &pool, try pool.promote(try pool.mk_int(9)));
    const l7 = try leaves.intern_perm(gpa, &pool, try pool.promote(try pool.mk_int(7)));
    const acc0 = slot_fp_full(&schema, &leaves, &row0);
    var row_a = row0;
    row_a[s1x.?] = l9;
    const d_a = slot_fp_delta(&schema, &leaves, null, &row0, &row_a, acc0);
    var row_ab = row_a;
    row_ab[s2y.?] = l7;
    const d_ab = slot_fp_delta(&schema, &leaves, null, &row_a, &row_ab, d_a.acc);
    var row_b = row0;
    row_b[s2y.?] = l7;
    const d_b = slot_fp_delta(&schema, &leaves, null, &row0, &row_b, acc0);
    const d_ba = slot_fp_delta(&schema, &leaves, null, &row_b, &row_ab, d_b.acc);
    try testing.expect(d_ab.acc.eql(d_ba.acc));
    try testing.expect(d_ab.acc.eql(slot_fp_full(&schema, &leaves, &row_ab)));
    try testing.expectEqual(@as(u64, 1), d_ab.changed_mask);
}

test "packed_row: LeafRangeCache.sync handles shorter EvalFailed err_msg without panicking" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    const fmbal = try strs.intern(gpa, "mbal");
    const n0 = try pool.mk_int(0);
    const rec = try pool.promote(try pool.mk_record_sorted(.scratch, &.{fmbal}, &.{n0}));
    const s_ab = try pool.mk_str(try strs.intern(gpa, "aborted"));
    const s_pr = try pool.mk_str(try strs.intern(gpa, "prepared"));
    const str_set = try pool.promote(try pool.mk_set_sorted(.scratch, &.{ s_ab, s_pr }));

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    const lid = try leaves.intern_perm(gpa, &pool, rec);

    // Seed a stale err_msg longer than cmp_fail writes (~55 bytes) before sync runs.
    try pool.msg_text("x" ** 140);
    var cache: LeafRangeCache = .empty;
    defer cache.deinit(gpa);
    const zero_masks: [max_range_caches]u64 = .{0} ** max_range_caches;
    try cache.sync(gpa, &pool, &leaves, &.{str_set}, &zero_masks);
    try testing.expectEqual(LeafRangeCache.fallback, cache.query(0, lid));
}

test "packed_row: bitset_set pack, materialize, fp, masked scan, and bit-31 delta" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    var elems: [36]ValueId = undefined;
    for (0..36) |i| elems[i] = try pool.mk_int(@intCast(i));
    const univ = try pool.promote(try pool.mk_set(&elems));
    const s0 = try pool.promote(try pool.mk_set(&.{ elems[0], elems[31], elems[35] }));
    const s1 = try pool.promote(try pool.mk_set(&.{ elems[0], elems[35] }));
    const bad = try pool.promote(try pool.mk_set(&.{try pool.mk_int(99)}));
    pool.reset_scratch();

    const init_row = [_]ValueId{ s0, elems[0] };
    const univs = [_]ValueId{ univ, none };
    var schema = try PackedSchema.infer_from_inits_with_univs(gpa, &pool, &init_row, 2, &univs);
    defer schema.deinit(gpa);
    try testing.expect(schema.active and schema.has_raw_slots);
    try testing.expectEqual(@as(u16, 2), schema.var_slot_count[0]);

    var leaves: PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    var r0: [3]LeafId = undefined;
    var r1: [3]LeafId = undefined;
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], s0, r0[0..2]);
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[1], elems[0], r0[2..3]);
    try pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], s1, r1[0..2]);
    r1[2] = r0[2];
    try testing.expect((r0[0] & local_leaf_bit) != 0);
    var r_bad: [2]LeafId = undefined;
    try testing.expectError(
        error.ShapeMismatch,
        pack_node_master(&schema, &leaves, gpa, &pool, schema.var_roots[0], bad, &r_bad),
    );

    const fp0 = slot_fp_full(&schema, &leaves, &r0);
    const fp1 = slot_fp_full(&schema, &leaves, &r1);
    try testing.expect(fingerprint_var(&schema, &leaves, null, 0, &r0).eql(try pool.value_fp(s0)));
    try testing.expect(fingerprint_var(&schema, &leaves, null, 0, &r1).eql(try pool.value_fp(s1)));
    const delta = slot_fp_delta(&schema, &leaves, null, &r0, &r1, fp0);
    try testing.expect(delta.acc.eql(fp1));
    try testing.expectEqual(@as(u64, 1), delta.changed_mask);

    const mat0 = try materialize_node(&schema, &leaves, null, &pool, schema.var_roots[0], r0[0..2]);
    try testing.expect(try pool.value_eq(mat0, s0));
    const mask = [_]LeafId{ local_leaf_bit, 0 };
    try testing.expectEqual(@as(?u16, 31), BitsetUniv.next_set_bit_masked(r0[0..2], &mask, 0));
    try testing.expectEqual(@as(?u16, null), BitsetUniv.next_set_bit_masked(r0[0..2], &mask, 32));
}

fn run_row_store_widen(gpa: std.mem.Allocator) error{OutOfMemory}!void {
    var st = PackedRowStore.init(3, false);
    defer st.deinit(gpa);
    assert(st.width == .w8);
    try st.append_row(gpa, &.{ 1, 2, 255 });
    try st.append_row(gpa, &.{ 0, 256, 4096 });
    assert(st.width == .w16);
    try st.append_row(gpa, &.{ 7, 70_000, local_leaf_bit | 5 });
    assert(st.width == .w32 and st.count == 3);
    var buf: [max_flat_slots]LeafId = undefined;
    if (!std.mem.eql(LeafId, st.read_row(0, &buf), &.{ 1, 2, 255 })) unreachable;
    if (!std.mem.eql(LeafId, st.read_row(1, &buf), &.{ 0, 256, 4096 })) unreachable;
    if (!std.mem.eql(LeafId, st.read_row(2, &buf), &.{ 7, 70_000, local_leaf_bit | 5 })) {
        unreachable;
    }
    var direct = PackedRowStore.init(2, false);
    defer direct.deinit(gpa);
    try direct.append_row(gpa, &.{ 3, 4 });
    try direct.append_row(gpa, &.{ 100_000, 9 });
    assert(direct.width == .w32 and direct.count == 2);
}

test "packed_row: PackedRowStore adaptive widening w8->w16->w32 and OOM safety" {
    try testing.checkAllAllocationFailures(testing.allocator, run_row_store_widen, .{});
    var raw_st = PackedRowStore.init(2, true);
    defer raw_st.deinit(testing.allocator);
    try testing.expectEqual(PackedRowStore.Width.w32, raw_st.width);
    try raw_st.append_row(testing.allocator, &.{ 10, local_leaf_bit | 1 });
    var buf: [max_flat_slots]LeafId = undefined;
    try testing.expectEqualSlices(LeafId, &.{ 10, local_leaf_bit | 1 }, raw_st.read_row(0, &buf));
    raw_st.clear();
    try testing.expectEqual(@as(u32, 0), raw_st.count);
}

test "packed_row: WorkerLeafBuf O(1) hash growth, find_local, reset, and epoch" {
    const gpa = testing.allocator;
    var strs: intern.StringPool = undefined;
    try strs.init_in_place(gpa);
    defer strs.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strs);
    defer pool.deinit();

    var wb: WorkerLeafBuf = .empty;
    defer wb.deinit(gpa);
    var vids: [160]ValueId = undefined;
    var fps: [160]Fp128 = undefined;
    for (0..160) |i| {
        vids[i] = try pool.promote(try pool.mk_int(@intCast(i + 1000)));
        fps[i] = try pool.value_fp(vids[i]);
        const lid = try wb.append_local(gpa, vids[i], vids[i], fps[i]);
        try testing.expectEqual(local_leaf_bit | @as(LeafId, @intCast(i)), lid);
    }
    try testing.expect(wb.fp_buckets.len >= 512);
    wb.next_parent();
    for (0..160) |i| {
        const hit = try wb.find_local(&pool, &pool.arenas[0], vids[i], fps[i]);
        try testing.expectEqual(local_leaf_bit | @as(LeafId, @intCast(i)), hit.?);
        try testing.expectEqual(wb.cur_epoch, wb.live_epochs.items[i]);
    }
    wb.reset();
    try testing.expectEqual(@as(usize, 0), wb.vals.items.len);
    try testing.expectEqual(
        @as(?LeafId, null),
        try wb.find_local(&pool, &pool.arenas[0], vids[0], fps[0]),
    );
    const lid2 = try wb.append_local(gpa, vids[0], vids[0], fps[0]);
    try testing.expectEqual(local_leaf_bit, lid2);
    const hit2 = try wb.find_local(&pool, &pool.arenas[0], vids[0], fps[0]);
    try testing.expectEqual(lid2, hit2.?);
}
