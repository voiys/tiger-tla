//! Packing, materialization, and slot-level fingerprints over flat rows for `packed_row.zig`.

const std = @import("std");
const assert = std.debug.assert;
const pr_leaf = @import("packed_row_leaf.zig");
const pr_schema = @import("packed_row_schema.zig");
const pr_types = @import("packed_row_types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Fp128 = value.Fp128;
const none = value.none;
const LeafId = pr_types.LeafId;
const max_flat_slots = pr_types.max_flat_slots;
const SlotMask = pr_types.SlotMask;
const slot_mask_empty = pr_types.slot_mask_empty;
const slot_mask_set = pr_types.slot_mask_set;
const max_shape_depth = pr_types.max_shape_depth;
const PackError = pr_types.PackError;
const ShapeNode = pr_types.ShapeNode;
const header_matches_slices = pr_types.header_matches_slices;
const pack_bitset_words = pr_types.pack_bitset_words;
const materialize_bitset_words = pr_types.materialize_bitset_words;
const PackedLeafPool = pr_leaf.PackedLeafPool;
const WorkerLeafBuf = pr_leaf.WorkerLeafBuf;
const PackedSchema = pr_schema.PackedSchema;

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
    const interner: MasterInterner = .{ .leaves = leaves, .gpa = gpa };
    return pack_node_with(schema, interner, pool, root_node, root_val, out_slots);
}

/// Direct master interning: same `intern_leaf` shape as `LeafInterner`, minus the indirect call.
const MasterInterner = struct {
    leaves: *PackedLeafPool,
    gpa: std.mem.Allocator,

    inline fn intern_leaf(self: MasterInterner, pool: *ValuePool, vid: ValueId) PackError!LeafId {
        assert(vid != none);
        assert(self.leaves.val_ids.items.len == self.leaves.val_fps.items.len);
        return self.leaves.intern_master(self.gpa, pool, vid);
    }
};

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
        assert(self.leaves.val_ids.items.len == self.leaves.val_fps.items.len);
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
    return pack_node_with(schema, interner, pool, root_node, root_val, out_slots);
}

/// Shared `pack_node` walker; `interner` is any type with `intern_leaf(pool, vid)`.
inline fn pack_node_with(
    schema: *const PackedSchema,
    interner: anytype,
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

pub const SlotSalt = struct {
    mul_lo: u64,
    salt_lo: u64,
    mul_hi: u64,
    salt_hi: u64,
};

pub const slot_salts: [max_flat_slots]SlotSalt = blk: {
    @setEvalBranchQuota(4096);
    var tbl: [max_flat_slots]SlotSalt = undefined;
    for (0..max_flat_slots) |s| {
        tbl[s] = .{
            .mul_lo = ((@as(u64, s) *% 0x9E37_79B9_7F4A_7C15) +% 0xBF58_476D_1CE4_E5B9) | 1,
            .salt_lo = @as(u64, s) *% 0x94D0_49BB_1331_11EB,
            .mul_hi = ((@as(u64, s) *% 0x517C_C1B7_2722_0A95) +% 0x94D0_49BB_1331_11EB) | 1,
            .salt_hi = @as(u64, s) *% 0xBF58_476D_1CE4_E5B9,
        };
    }
    break :blk tbl;
};

pub inline fn slot_term_lo(slot: usize, fp_lo: u64) u64 {
    assert(slot < max_flat_slots);
    assert(fp_lo != 0);
    const sc = slot_salts[slot];
    const x = (fp_lo ^ sc.salt_lo) *% sc.mul_lo;
    return x ^ (x >> 31);
}

pub inline fn slot_term_hi(slot: usize, fp_hi: u64) u64 {
    assert(slot < max_flat_slots);
    assert(fp_hi != 0);
    const sc = slot_salts[slot];
    const x = (fp_hi ^ sc.salt_hi) *% sc.mul_hi;
    return x ^ (x >> 31);
}

pub inline fn raw_word_fp(w: LeafId) Fp128 {
    const x: u64 = @as(u64, w) +% 1;
    assert(x >= 1);
    assert(x <= (@as(u64, std.math.maxInt(LeafId)) + 1));
    const lo = (x *% 0x9E37_79B9_7F4A_7C15) | 1;
    const hi = (x *% 0xBF58_476D_1CE4_E5B9) | 1;
    assert(lo != 0);
    assert(hi != 0);
    return .{ .lo = lo, .hi = hi };
}

inline fn fp128_to_u128(fp: Fp128) u128 {
    comptime assert(@sizeOf(Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return (@as(u128, fp.hi) << 64) | @as(u128, fp.lo);
}

inline fn fp128_from_u128(v: u128) Fp128 {
    comptime assert(@sizeOf(Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return .{ .lo = @truncate(v), .hi = @truncate(v >> 64) };
}

pub inline fn slot_term_u128(slot: usize, fp: Fp128) u128 {
    assert(slot < max_flat_slots);
    assert(!fp.is_zero());
    const sc = slot_salts[slot];
    const x_lo = (fp.lo ^ sc.salt_lo) *% sc.mul_lo;
    const x_hi = (fp.hi ^ sc.salt_hi) *% sc.mul_hi;
    const hi: u128 = x_hi ^ (x_hi >> 31);
    const lo: u128 = x_lo ^ (x_lo >> 31);
    return (hi << 64) | lo;
}

/// Full slot-level wrapping `u128` accumulator for an initial packed state (all global leaves).
pub fn slot_fp_full(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    slots: []const LeafId,
) Fp128 {
    assert(schema.active);
    assert(slots.len == schema.total_slots);
    const gfps = leaves.val_fps.items;
    var acc: u128 = 0;
    const vmask = schema.view_var_mask;
    if (!schema.has_raw_slots) {
        for (slots, 0..) |lid, s| {
            if ((vmask & (@as(u64, 1) << @intCast(schema.slot_var_idx[s]))) == 0) continue;
            const vf = if ((lid & pr_types.local_leaf_bit) == 0) gfps[lid] else leaves.fp_of(lid);
            acc +%= slot_term_u128(s, vf);
        }
    } else {
        for (slots, 0..) |lid, s| {
            if ((vmask & (@as(u64, 1) << @intCast(schema.slot_var_idx[s]))) == 0) continue;
            const vf = if (schema.slot_is_raw[s])
                raw_word_fp(lid)
            else if ((lid & pr_types.local_leaf_bit) == 0)
                gfps[lid]
            else
                leaves.fp_of(lid);
            acc +%= slot_term_u128(s, vf);
        }
    }
    return fp128_from_u128(acc);
}

pub const SlotStepFp = struct {
    acc: Fp128,
    changed_mask: u64,
    dirty_mask: SlotMask = slot_mask_empty,
};

/// Single-pass transition diff + O(changed_slots) incremental wrapping `u128` fingerprint update.
pub inline fn slot_fp_delta(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active);
    assert(cur_slots.len == schema.total_slots);
    assert(nxt_slots.len == schema.total_slots);
    switch (schema.has_raw_slots) {
        inline else => |raw| {
            if (cur_slots.len <= 64) {
                return slot_fp_delta_body(
                    raw,
                    true,
                    false,
                    schema,
                    leaves,
                    wbuf,
                    cur_slots,
                    nxt_slots,
                    cur_acc,
                );
            }
            return slot_fp_delta_wide(raw, schema, leaves, wbuf, cur_slots, nxt_slots, cur_acc);
        },
    }
}

/// Fast-path `slot_fp_delta` for serial non-raw schemas with no sharded/local leaves.
pub inline fn slot_fp_delta_plain(
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active);
    assert(!schema.has_raw_slots);
    assert(!leaves.sharded_active());
    assert(cur_slots.len == schema.total_slots);
    assert(nxt_slots.len == schema.total_slots);
    if (cur_slots.len <= 64) {
        return slot_fp_delta_body(
            false,
            true,
            true,
            schema,
            leaves,
            null,
            cur_slots,
            nxt_slots,
            cur_acc,
        );
    }
    return slot_fp_delta_wide(false, schema, leaves, null, cur_slots, nxt_slots, cur_acc);
}

noinline fn slot_fp_delta_wide(
    comptime raw: bool,
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active);
    assert(cur_slots.len > 64);
    assert(schema.has_raw_slots == raw);
    return slot_fp_delta_body(
        raw,
        false,
        false,
        schema,
        leaves,
        wbuf,
        cur_slots,
        nxt_slots,
        cur_acc,
    );
}

/// Loop-invariant inputs of one `slot_fp_delta` pass.
const DeltaCtx = struct {
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    gfps: []const Fp128,
    has_local: bool,
    all_base: bool,
};

/// Running output of one pass; `narrow` (<= 64 slots) keeps the dirty mask in a single word.
fn DeltaState(comptime narrow: bool) type {
    return struct {
        acc: u128,
        changed: u64 = 0,
        dirty: if (narrow) u64 else SlotMask = if (narrow) 0 else slot_mask_empty,
    };
}

inline fn apply_slot_delta(
    comptime raw: bool,
    comptime narrow: bool,
    comptime plain_base: bool,
    ctx: *const DeltaCtx,
    st: *DeltaState(narrow),
    s: usize,
    old_lid: LeafId,
    new_lid: LeafId,
) void {
    assert(old_lid != new_lid);
    assert(s < (if (narrow) 64 else max_flat_slots));
    const vi = ctx.schema.slot_var_idx[s];
    assert(vi < 64);
    const vbit: u64 = @as(u64, 1) << @intCast(vi);
    st.changed |= vbit;
    if (narrow) st.dirty |= (@as(u64, 1) << @intCast(s)) else slot_mask_set(&st.dirty, s);
    if ((ctx.schema.view_var_mask & vbit) == 0) return;
    const is_raw = !plain_base and raw and ctx.schema.slot_is_raw[s];
    const of = if (plain_base)
        ctx.gfps[old_lid]
    else if (is_raw)
        raw_word_fp(old_lid)
    else if (ctx.all_base or (old_lid & pr_types.local_leaf_bit) == 0)
        ctx.gfps[old_lid]
    else
        ctx.leaves.fp_of(old_lid);
    const nf = if (plain_base)
        ctx.gfps[new_lid]
    else if (is_raw)
        raw_word_fp(new_lid)
    else if (ctx.all_base or (new_lid & pr_types.local_leaf_bit) == 0)
        ctx.gfps[new_lid]
    else
        WorkerLeafBuf.fp_of(ctx.leaves, ctx.wbuf, new_lid);
    const sc = slot_salts[s];
    const o_lo = (of.lo ^ sc.salt_lo) *% sc.mul_lo;
    const o_hi = (of.hi ^ sc.salt_hi) *% sc.mul_hi;
    const n_lo = (nf.lo ^ sc.salt_lo) *% sc.mul_lo;
    const n_hi = (nf.hi ^ sc.salt_hi) *% sc.mul_hi;
    const old_t: u128 = (@as(u128, o_hi ^ (o_hi >> 31)) << 64) | @as(u128, o_lo ^ (o_lo >> 31));
    const new_t: u128 = (@as(u128, n_hi ^ (n_hi >> 31)) << 64) | @as(u128, n_lo ^ (n_lo >> 31));
    st.acc = st.acc -% old_t +% new_t;
}

inline fn delta_vec_chunk(
    N: comptime_int,
    comptime raw: bool,
    comptime narrow: bool,
    comptime plain_base: bool,
    ctx: *const DeltaCtx,
    st: *DeltaState(narrow),
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    s_base: usize,
) void {
    assert(s_base + N <= cur_slots.len);
    assert(cur_slots.len == nxt_slots.len);
    const va: @Vector(N, u32) = cur_slots[s_base..][0..N].*;
    const vb: @Vector(N, u32) = nxt_slots[s_base..][0..N].*;
    const DiffMask = if (N == 8) u8 else u4;
    var diff: DiffMask = @bitCast(va != vb);
    while (diff != 0) {
        const s = s_base + @ctz(diff);
        diff &= diff - 1;
        apply_slot_delta(raw, narrow, plain_base, ctx, st, s, cur_slots[s], nxt_slots[s]);
    }
}

/// One body for the narrow/wide x plain/raw delta passes: `raw` and `narrow` are comptime so
/// each instantiation compiles to the same straight-line code as a hand-specialized copy.
inline fn slot_fp_delta_body(
    comptime raw: bool,
    comptime narrow: bool,
    comptime plain_base: bool,
    schema: *const PackedSchema,
    leaves: *const PackedLeafPool,
    wbuf: ?*const WorkerLeafBuf,
    cur_slots: []const LeafId,
    nxt_slots: []const LeafId,
    cur_acc: Fp128,
) SlotStepFp {
    assert(schema.active);
    assert(schema.has_raw_slots == raw);
    assert(cur_slots.len == schema.total_slots);
    assert(nxt_slots.len == schema.total_slots);
    assert((cur_slots.len <= 64) == narrow);
    const has_local = if (plain_base)
        false
    else if (wbuf) |wb|
        wb.vals.items.len > 0 or wb.ephem_fps.items.len > 0
    else
        false;
    const ctx: DeltaCtx = .{
        .schema = schema,
        .leaves = leaves,
        .wbuf = wbuf,
        .gfps = leaves.val_fps.items,
        .has_local = has_local,
        .all_base = plain_base or (!has_local and !leaves.sharded_active()),
    };
    var st: DeltaState(narrow) = .{ .acc = fp128_to_u128(cur_acc) };
    var s_base: usize = 0;
    while (s_base + 8 <= cur_slots.len) : (s_base += 8) {
        delta_vec_chunk(8, raw, narrow, plain_base, &ctx, &st, cur_slots, nxt_slots, s_base);
    }
    if (s_base + 4 <= cur_slots.len) {
        delta_vec_chunk(4, raw, narrow, plain_base, &ctx, &st, cur_slots, nxt_slots, s_base);
        s_base += 4;
    }
    while (s_base < cur_slots.len) : (s_base += 1) {
        const o = cur_slots[s_base];
        const n = nxt_slots[s_base];
        if (o != n) apply_slot_delta(raw, narrow, plain_base, &ctx, &st, s_base, o, n);
    }
    return .{
        .acc = fp128_from_u128(st.acc),
        .changed_mask = st.changed,
        .dirty_mask = if (narrow) .{ st.dirty, 0, 0, 0 } else st.dirty,
    };
}
