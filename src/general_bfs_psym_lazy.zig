//! Compound packed leaves carry a sentinel only. Resolve the current leaf namespace
//! at consumption, so promotion never copies worker offsets or scratch value IDs.
const std = @import("std");
const assert = std.debug.assert;
const sym = @import("general_bfs_sym_util.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const fpset = @import("general_bfs_fast_fpset.zig");
const ir = @import("general_ir.zig");
const DirectSym = @import("general_bfs_dsym.zig").DirectSym;
const Id = value.ValueId;
const Pool = value.ValuePool;
const Fp = value.Fp128;
const max_m = sym.max_small_group;
const lazy_tag: u32 = 0x4000_0000;
const lazy: sym.OrbRes = .{ .is_sym = true, .const_fp = .zero, .fp_off = lazy_tag };

pub fn header(
    d: *DirectSym,
    gpa: std.mem.Allocator,
    pool: *Pool,
    vid: Id,
) value.Error!?sym.OrbRes {
    assert(d.small_m >= 2);
    assert(d.orbit_slots.len == sym.orbit_cache_size);
    const e = pool.get(vid);
    // Each cached child would be accepted immediately by orb_try_fast. Respect
    // the same step bound. On a cold child use the full support validator.
    if (e.tag == .tuple and e.fin and e.n > 0 and e.n < sym.max_flat_nodes) {
        var moving = false;
        for (pool.kids_slice(vid)[0..e.n]) |kid| {
            const hit = d.orbit_slots[DirectSym.orbit_slot_idx(kid)];
            if (hit.vid != kid or hit.epoch != d.orbit_epoch(pool, kid)) break;
            moving = moving or hit.is_sym;
        } else if (moving) return lazy;
    }
    const orb = (try d.orb_eval_value(gpa, pool, vid)) orelse return null;
    if (!orb.is_sym or orb.fp_off & sym.orbit_sym_tag != 0) return orb;
    return lazy;
}

pub fn descriptor(o: sym.OrbRes, lid: packed_row.LeafId) sym.PackedOrbRes {
    assert(lid != packed_row.leaf_none);
    if (!o.is_sym) return .{ .src = .const_fp, .const_fp = o.const_fp };
    if (o.fp_off & sym.orbit_sym_tag != 0) {
        return .{ .src = .sym_elem, .off = o.fp_off & ~sym.orbit_sym_tag };
    }
    assert(o.fp_off == lazy_tag);
    return .{ .src = .lazy, .off = lid };
}

pub const Source = struct {
    gpa: std.mem.Allocator,
    pool: *Pool,
    leaves: *const packed_row.PackedLeafPool,
    worker: ?*const packed_row.WorkerLeafBuf = null,

    fn resolve(s: *const Source, lid: packed_row.LeafId) value.Error!Id {
        return packed_row.WorkerLeafBuf.val_of_opt(s.leaves, s.worker, lid) orelse
            error.EvalFailed;
    }
};

const Key = struct { vid: Id = value.none, epoch: u64 = 0 };
const Prefix = struct {
    slot: u16,
    parent: Id,
    target: u32,
    lanes: [max_m]Fp,
};

pub const Cache = struct {
    source: ?*const Source = null,
    in_delta: bool = false,
    // 2,048 padded 48-lane vectors occupy 1.5 MiB, independent of leaf count.
    keys: []Key = &.{},
    lanes: []u64 = &.{},
    prefixes: std.ArrayList(Prefix) = .empty,
    hits: u64 = 0,
    misses: u64 = 0,
    key_hits: u64 = 0,
    key_misses: u64 = 0,

    pub fn deinit(c: *Cache, gpa: std.mem.Allocator) void {
        assert(c.source == null);
        assert(c.prefixes.items.len <= packed_row.max_flat_slots);
        gpa.free(c.keys);
        gpa.free(c.lanes);
        c.prefixes.deinit(gpa);
        c.* = .{};
    }

    pub fn reset(c: *Cache) void {
        assert(c.source == null);
        assert(c.prefixes.items.len <= packed_row.max_flat_slots);
        @memset(c.keys, .{});
        c.prefixes.clearRetainingCapacity();
    }

    pub fn allocate(c: *Cache, gpa: std.mem.Allocator, count: usize) !void {
        assert(c.keys.len == 0);
        assert(std.math.isPowerOfTwo(count));
        const keys = try gpa.alloc(Key, count);
        errdefer gpa.free(keys);
        @memset(keys, .{});
        c.lanes = try gpa.alloc(u64, count * 2 * max_m);
        c.keys = keys;
    }
};

fn fold(
    d: *DirectSym,
    s: *const Source,
    id: Id,
    k: usize,
    before: []const Fp,
    out: []Fp,
    comptime finish: bool,
) value.Error!void {
    assert(before.len == d.small_m);
    assert(out.len == before.len);
    const r = (try d.orb_eval_value(s.gpa, s.pool, id)) orelse return error.EvalFailed;
    const salt = DirectSym.ordered_salts(true, &.{}, k);
    for (before, out, 0..) |prev, *dst, p| {
        const kid = d.orb_res_fp(r, p);
        dst.* = .{
            .lo = fpset.mix64(prev.lo ^ kid.lo ^ salt.lo) | @as(u64, @intFromBool(finish)),
            .hi = fpset.mix64_b(prev.hi ^ kid.hi ^ salt.hi) | @as(u64, @intFromBool(finish)),
        };
    }
}

fn prefix(
    d: *DirectSym,
    s: *const Source,
    si: usize,
    parent: Id,
    n: u32,
) value.Error![]const Fp {
    const c = &d.lazy;
    const m = d.small_m;
    assert(si < packed_row.max_flat_slots);
    assert(s.pool.get(parent).n == n);
    for (c.prefixes.items) |*p| {
        if (p.slot == si and p.parent == parent and p.target == n + 1) {
            c.hits += 1;
            return p.lanes[0..m];
        }
    }
    c.misses += 1;
    const p = try c.prefixes.addOne(s.gpa);
    errdefer _ = c.prefixes.pop();
    p.slot = @intCast(si);
    p.parent = parent;
    p.target = n + 1;
    const init = DirectSym.ordered_init(true, n + 1);
    const lanes = p.lanes[0..m];
    @memset(lanes, .{ .lo = init.lo, .hi = init.hi });
    // Resolving a nontrivial child may relocate the value arena.
    for (0..n) |k| try fold(d, s, s.pool.kids_slice(parent)[k], k, lanes, lanes, false);
    return lanes;
}

fn append_orbit(
    d: *DirectSym,
    s: *const Source,
    si: usize,
    vid: Id,
    out: []Fp,
) value.Error!bool {
    assert(out.len == d.small_m);
    assert(si < packed_row.max_flat_slots);
    const e = s.pool.get(vid);
    if (!d.lazy.in_delta or e.tag != .tuple or si >= d.orbit_parent_slots_len) return false;
    const parent = try s.resolve(d.orbit_parent_slots[si]);
    if (Pool.is_scratch(parent)) return false;
    const tail = ir.appended_element(s.pool, parent, vid) orelse return false;
    const lanes = try prefix(d, s, si, parent, e.n - 1);
    try fold(d, s, tail, e.n - 1, lanes, out, true);
    return true;
}

/// Direct-mapped bucket index separating permanent (bit 31 clear) and scratch (bit 31 set)
/// namespaces into opposite halves of the table for every power-of-two capacity >= 2.
pub inline fn cache_idx(vid: Id, len: usize) usize {
    assert(vid != value.none);
    assert(std.math.isPowerOfTwo(len));
    const idx_val: u32 = vid & ~value.scratch_bit;
    const base: u32 = (idx_val ^ (idx_val >> 16)) *% 0x9E37_79B1;
    const ns: usize = if (Pool.is_scratch(vid)) len >> 1 else 0;
    return (@as(usize, base) & (len - 1)) ^ ns;
}

/// The returned pointers are valid only until the next lookup. The caller
/// materializes the complete slot term before looking up another leaf.
pub fn premix(
    d: *DirectSym,
    si: usize,
    lid: packed_row.LeafId,
) value.Error!DirectSym.FlatPmPtrs {
    const c = &d.lazy;
    const s = c.source.?;
    const vid = try s.resolve(lid);
    const m: usize = d.small_m;
    assert(m >= 2);
    assert(m <= max_m);
    // Tiny groups need fewer rows to keep recomputation cheap. Bound the
    // table at 2,048 rows and avoid touching 1.5 MiB for two permutations.
    if (c.keys.len == 0) try c.allocate(s.gpa, std.math.ceilPowerOfTwoAssert(usize, m * 32));
    const idx = cache_idx(vid, c.keys.len);
    const key = &c.keys[idx];
    const epoch = d.orbit_epoch(s.pool, vid);
    const lo = c.lanes.ptr + idx * (2 * max_m);
    const hi = lo + max_m;
    if (key.vid != vid or key.epoch != epoch) {
        c.key_misses += 1;
        try d.ensure_orbit_cache(s.gpa);
        var lanes: [max_m]Fp = undefined;
        if (!try append_orbit(d, s, si, vid, lanes[0..m])) {
            const orb = (try d.orb_eval_value(s.gpa, s.pool, vid)) orelse return error.EvalFailed;
            if (!orb.is_sym) return error.EvalFailed;
            for (0..m) |p| lanes[p] = d.orb_res_fp(orb, p);
        }
        for (lanes[0..m], 0..) |fp, p| {
            const pm = DirectSym.flat_premix(fp);
            lo[p] = pm.lo;
            hi[p] = pm.hi;
        }
        const pad = sym.pad_group_m(m);
        @memset(lo[m..pad], 0);
        @memset(hi[m..pad], 0);
        key.* = .{ .vid = vid, .epoch = epoch };
    } else {
        c.key_hits += 1;
    }
    return .{ .lo = lo, .hi = hi };
}

/// Nonflat parents own their children on the existing packed evaluation stack.
pub fn raw(
    d: *DirectSym,
    plan: *const @import("general_bfs_psym.zig").PackedSymPlan,
    lsym: ?*const sym.WorkerLocalSym,
    lid: packed_row.LeafId,
) value.Error!sym.PackedOrbRes {
    assert(!plan.flat_active);
    assert(plan.m == d.small_m);
    const desc = DirectSym.packed_leaf_orb(plan, lsym, lid);
    if (desc.src != .lazy) return desc;
    const s = d.lazy.source.?;
    try d.ensure_orbit_cache(s.gpa);
    const vid = try s.resolve(lid);
    const r = (try d.orb_eval_value(s.gpa, s.pool, vid)) orelse return error.EvalFailed;
    if (!r.is_sym) return error.EvalFailed;
    const off = d.packed_orb_fps.items.len;
    const lanes = try d.packed_orb_fps.addManyAsSlice(s.gpa, plan.m);
    for (lanes, 0..) |*lane, p| lane.* = d.orb_res_fp(r, p);
    return .{ .src = .tmp_stk, .off = @intCast(off) };
}
