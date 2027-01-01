//! Shared constants, slot masks, shape/bitset types, and bitset word codecs for `packed_row.zig`.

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
pub const shard_leaf_bit: LeafId = 0x8000_0000;
pub const ephem_leaf_bit: LeafId = 0x4000_0000;
pub const leaf_tag_mask: LeafId = 0xC000_0000;
pub const leaf_idx_mask: LeafId = 0x3FFF_FFFF;
pub const max_global_leaves: u32 = 1 << 24;
pub const max_local_leaves: u32 = 1 << 20;
pub const max_leaf_shards: usize = 64;
pub const max_shard_leaves: u32 = 1 << 24;
pub const shard_id_shift: u5 = 24;
pub const shard_id_mask: LeafId = 0x3F;
pub const shard_slot_mask: LeafId = 0x00FF_FFFF;
pub const max_indexed_leaf_id: LeafId =
    shard_leaf_bit | ((@as(LeafId, max_leaf_shards - 1) << shard_id_shift) | shard_slot_mask);

comptime {
    assert(shard_leaf_bit == local_leaf_bit);
    assert(leaf_tag_mask == (shard_leaf_bit | ephem_leaf_bit));
    assert(max_shard_leaves == (shard_slot_mask + 1));
    assert(max_leaf_shards == (shard_id_mask + 1));
    assert(max_global_leaves == max_shard_leaves);
    assert(max_indexed_leaf_id == 0xBFFF_FFFF);
    assert(max_indexed_leaf_id <= std.math.maxInt(u32) - 2);
}

pub inline fn is_base_leaf(lid: LeafId) bool {
    return (lid & shard_leaf_bit) == 0;
}

pub inline fn is_shard_leaf(lid: LeafId) bool {
    return (lid & leaf_tag_mask) == shard_leaf_bit;
}

pub inline fn is_ephem_leaf(lid: LeafId) bool {
    return (lid & leaf_tag_mask) == leaf_tag_mask;
}

pub inline fn make_shard_leaf(sid: u6, slot_idx: u24) LeafId {
    return shard_leaf_bit | (@as(LeafId, sid) << shard_id_shift) | @as(LeafId, slot_idx);
}

pub inline fn leaf_shard_id(lid: LeafId) u6 {
    assert(is_shard_leaf(lid));
    return @intCast((lid >> shard_id_shift) & shard_id_mask);
}

pub inline fn leaf_shard_slot(lid: LeafId) u24 {
    assert(is_shard_leaf(lid));
    return @intCast(lid & shard_slot_mask);
}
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
    names: [8]StrId = @splat(0),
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
        assert(vals.len >= 1);
        assert(vals.len <= 8);
        assert(rec_hash_prime == 0x01000193);
        var h: u32 = (rec_hash_seed ^ shape_id) *% rec_hash_prime;
        for (vals) |v| h = (h ^ v) *% rec_hash_prime;
        return h;
    }

    pub fn find_rec_shape(self: *const BitsetUniv, sorted_names: []const StrId) ?u16 {
        assert(sorted_names.len >= 1);
        assert(sorted_names.len <= 8);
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
        assert(univ_set != none);
        assert(!ValuePool.is_scratch(univ_set));
        assert(pool.is_sorted_set(univ_set));
        const ks = pool.set_kids_slice(univ_set);
        assert(ks.len >= 1);
        assert(ks.len <= max_bitset_elems);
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
        assert(self.elems.len >= 1);
        assert(self.elems.len <= max_bitset_elems);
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
        assert(fnames.len >= 1);
        assert(fnames.len <= 8);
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
        assert(slots.len == mask.len);
        assert(slots.len <= max_bitset_words);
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

pub fn header_matches_slices(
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
