//! Lock-free geometric slabs and immutable deep-copy node arena for `packed_row_leaf_shard.zig`.
//! Single writer per shard, lock-free multi-reader forever via slabs (`256 << k`) that never move.
//! Zero mutexes, zero `@import("ast.zig")`.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const pr_types = @import("packed_row_types.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Rss = std.atomic.Value(usize);
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;

pub const can_atomic64: bool =
    builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;
pub const max_shard_slabs: usize = 16;
pub const slab_base_cap: usize = 256;
pub const total_slab_cap: u32 = slab_base_cap * ((1 << max_shard_slabs) - 1);
pub const pool_rss_limit_bytes: usize = plan.GeneralThresholds.leaf_pool_rss_limit_bytes;
pub const node_none: u32 = std.math.maxInt(u32);
comptime {
    assert(total_slab_cap <= pr_types.max_shard_leaves);
}

pub inline fn ld_acq(T: type, v: *const std.atomic.Value(T)) T {
    return if (comptime can_atomic64) v.load(.acquire) else v.raw;
}
pub inline fn st_rel(T: type, v: *std.atomic.Value(T), val: T) void {
    if (comptime can_atomic64) v.store(val, .release) else v.raw = val;
}

pub const SlabLoc = struct { slab: u5, inner: usize };
pub inline fn slab_cap(slab: u5) usize {
    assert(slab < max_shard_slabs);
    return @as(usize, slab_base_cap) << slab;
}
pub inline fn slab_start(slab: u5) u32 {
    assert(slab < max_shard_slabs);
    return @as(u32, slab_base_cap) * ((@as(u32, 1) << slab) - 1);
}
pub fn slab_loc(idx: u32) SlabLoc {
    assert(idx < total_slab_cap);
    const slab: u5 = @intCast(31 - @clz((idx >> 8) + 1));
    const inner: usize = idx - slab_start(slab);
    assert(inner < slab_cap(slab));
    return .{ .slab = slab, .inner = inner };
}

pub fn SlabList(T: type) type {
    return struct {
        const Self = @This();
        slabs: [max_shard_slabs]std.atomic.Value(?[*]T) = @splat(.init(null)),

        pub fn deinit(self: *Self, gpa: Allocator) void {
            for (&self.slabs, 0..) |*sl, k| {
                if (sl.raw) |ptr| gpa.free(ptr[0..slab_cap(@intCast(k))]);
                sl.raw = null;
            }
        }
        pub fn deinit_rss(self: *Self, gpa: Allocator, rss: *Rss) void {
            for (&self.slabs, 0..) |*sl, k| {
                if (sl.raw) |ptr| {
                    const cap = slab_cap(@intCast(k));
                    gpa.free(ptr[0..cap]);
                    _ = rss.fetchSub(cap * @sizeOf(T), .monotonic);
                }
                sl.raw = null;
            }
        }
        pub fn ensure_slab(self: *Self, gpa: Allocator, slab: u5, rss: *Rss) ![*]T {
            return self.ensure_slab_capped(gpa, slab, rss, pool_rss_limit_bytes);
        }
        pub fn ensure_slab_capped(
            self: *Self,
            gpa: Allocator,
            slab: u5,
            rss: *Rss,
            limit_bytes: usize,
        ) ![*]T {
            if (self.slabs[slab].raw) |ptr| return ptr;
            const cap = slab_cap(slab);
            const bytes = cap * @sizeOf(T);
            const prev = rss.fetchAdd(bytes, .monotonic);
            if (prev > limit_bytes or bytes > limit_bytes - prev) {
                _ = rss.fetchSub(bytes, .monotonic);
                return error.LeafTableFull;
            }
            const buf = gpa.alloc(T, cap) catch |err| {
                _ = rss.fetchSub(bytes, .monotonic);
                return err;
            };
            st_rel(?[*]T, &self.slabs[slab], buf.ptr);
            return buf.ptr;
        }
        pub inline fn ensure_slot_capped(
            self: *Self,
            gpa: Allocator,
            idx: u32,
            rss: *Rss,
            limit_bytes: usize,
        ) !*T {
            const loc = slab_loc(idx);
            return &(try self.ensure_slab_capped(gpa, loc.slab, rss, limit_bytes))[loc.inner];
        }
        pub inline fn ensure_slot(self: *Self, gpa: Allocator, idx: u32, rss: *Rss) !*T {
            const loc = slab_loc(idx);
            return &(try self.ensure_slab(gpa, loc.slab, rss))[loc.inner];
        }
        pub fn get_acq(self: *const Self, idx: u32) *const T {
            return self.get_var_acq(idx);
        }
        pub fn get_var_acq(self: *const Self, idx: u32) *T {
            const loc = slab_loc(idx);
            return &ld_acq(?[*]T, &self.slabs[loc.slab]).?[loc.inner];
        }
        pub inline fn get_slice_acq(self: *const Self, start: u32, len: usize) []const T {
            if (len == 0) return &.{};
            const loc = slab_loc(start);
            assert(loc.inner + len <= slab_cap(loc.slab));
            return ld_acq(?[*]T, &self.slabs[loc.slab]).?[loc.inner..][0..len];
        }
    };
}

inline fn entry_kid_count(e: value.Entry) usize {
    return switch (e.tag) {
        .tuple, .set_enum, .cross, .union_set => e.n,
        .record, .fcn, .rec_set => @as(usize, e.n) * 2,
        else => 0,
    };
}
inline fn entry_val_first(e: value.Entry) usize {
    return if (e.tag == .record or e.tag == .rec_set) e.n else 0;
}
inline fn ref_arity(tag: value.Tag) u2 {
    return switch (tag) {
        .subset, .seq_set, .k_subset => 1,
        .fcn_set, .cup, .cap, .diff => 2,
        else => 0,
    };
}
fn truncate_scratch(pool: *ValuePool, saved_e: usize, saved_i: usize) void {
    const ar = &pool.arenas[1];
    value.truncate_list(&ar.entries, saved_e);
    value.truncate_list(&ar.fps, saved_e);
    value.truncate_list(&ar.enums, saved_e);
    value.truncate_list(&ar.ids, saved_i);
}
fn remap_ref(id: ValueId, map: anytype, comptime mask_shard: bool) ValueId {
    if (!ValuePool.is_scratch(id)) return id;
    return map.get(if (mask_shard) id & ~value.scratch_bit else id).?;
}
fn push_entry_kids(
    gpa: Allocator,
    e: value.Entry,
    kids: []const u32,
    stk: anytype,
    map: anytype,
    comptime push_fn: anytype,
) !bool {
    var pushed = false;
    if (ValuePool.has_kids(e.tag)) {
        for (kids[entry_val_first(e)..entry_kid_count(e)]) |c| {
            pushed = (try push_fn(gpa, stk, map, c)) or pushed;
        }
        return pushed;
    }
    const arity = ref_arity(e.tag);
    if (arity >= 1) pushed = try push_fn(gpa, stk, map, e.a);
    if (arity == 2) pushed = (try push_fn(gpa, stk, map, e.b)) or pushed;
    return pushed;
}

const StageMap = struct {
    small: [16]struct { src: ValueId, dst: u32 } = undefined,
    small_len: usize = 0,
    big: std.AutoHashMapUnmanaged(ValueId, u32) = .empty,
    fn deinit(self: *StageMap, gpa: Allocator) void {
        self.big.deinit(gpa);
    }
    fn get(self: *const StageMap, src: ValueId) ?u32 {
        for (self.small[0..self.small_len]) |p| if (p.src == src) return p.dst;
        return self.big.get(src);
    }
    fn put(self: *StageMap, gpa: Allocator, src: ValueId, dst: u32) !void {
        if (self.small_len >= self.small.len) return self.big.put(gpa, src, dst);
        self.small[self.small_len] = .{ .src = src, .dst = dst };
        self.small_len += 1;
    }
};
const CopyFrame = struct { id: ValueId, src: ValueId = value.none, expanded: bool = false };
pub const StageRes = union(enum) { perm: ValueId, node: u32 };
/// Single-writer, lock-free multi-reader slab arena storing deep-copied scratch values.
pub const LeafNodeArena = struct {
    entries: SlabList(value.Entry) = .{},
    ids: SlabList(u32) = .{},
    entry_len: u32 = 0,
    id_len: u32 = 0,

    pub fn deinit(self: *LeafNodeArena, gpa: Allocator) void {
        self.entries.deinit(gpa);
        self.ids.deinit(gpa);
        self.* = .{};
    }
    pub fn reset_free(self: *LeafNodeArena, gpa: Allocator, rss: *Rss) void {
        self.entries.deinit_rss(gpa, rss);
        self.ids.deinit_rss(gpa, rss);
        self.entry_len = 0;
        self.id_len = 0;
    }
    fn alloc_ids(self: *LeafNodeArena, gpa: Allocator, count: usize, rss: *Rss) !u32 {
        if (count == 0) return 0;
        var pos = self.id_len;
        while (pos < total_slab_cap) {
            const loc = slab_loc(pos);
            if (loc.inner + count <= slab_cap(loc.slab)) {
                _ = try self.ids.ensure_slab(gpa, loc.slab, rss);
                self.id_len = pos + @as(u32, @intCast(count));
                return pos;
            }
            if (loc.slab + 1 >= max_shard_slabs) return error.LeafTableFull;
            pos = slab_start(loc.slab + 1);
        }
        return error.LeafTableFull;
    }
    fn stage_source(pool: *ValuePool, id: ValueId) pr_types.PackError!ValueId {
        assert(ValuePool.is_scratch(id));
        const e = pool.get(id);
        return switch (e.tag) {
            .lazy_fcn, .filter_set, .undef => error.ShapeMismatch,
            .set_enum => if (e.b != 0) try pool.elems(id) else id,
            .cup, .cap, .diff, .union_set => if (e.fin) try pool.elems(id) else id,
            else => id,
        };
    }
    fn push_kid(gpa: Allocator, stk: *ArrayList(CopyFrame), map: *const StageMap, id: u32) !bool {
        if (!ValuePool.is_scratch(id) or map.get(id) != null) return false;
        try stk.append(gpa, .{ .id = id });
        return true;
    }
    fn copy_entry(
        self: *LeafNodeArena,
        gpa: Allocator,
        p: *const ValuePool,
        src: ValueId,
        map: *const StageMap,
        rss: *Rss,
    ) !u32 {
        if (self.entry_len >= total_slab_cap) return error.LeafTableFull;
        var e = p.get(src);
        if (!ValuePool.is_scalar_tag(e.tag)) {
            e.deep = false;
            e.prep = false;
        }
        if (ValuePool.has_kids(e.tag)) {
            const kc = entry_kid_count(e);
            const first = entry_val_first(e);
            const dst_start = try self.alloc_ids(gpa, kc, rss);
            if (kc > 0) {
                const sk = p.kids_slice(src)[0..kc];
                const loc = slab_loc(dst_start);
                const dst = self.ids.slabs[loc.slab].raw.?[loc.inner..][0..kc];
                if (first > 0) @memcpy(dst[0..first], sk[0..first]);
                for (sk[first..kc], dst[first..kc]) |sv, *dv| dv.* = remap_ref(sv, map, false);
            }
            e.a = dst_start;
        } else {
            if (ref_arity(e.tag) >= 1) e.a = remap_ref(e.a, map, false);
            if (ref_arity(e.tag) == 2) e.b = remap_ref(e.b, map, false);
        }
        const idx = self.entry_len;
        (try self.entries.ensure_slot(gpa, idx, rss)).* = e;
        self.entry_len = idx + 1;
        return idx;
    }
    /// Deep-copies scratch value `root` iteratively (zero recursion) into this shard arena.
    pub fn stage_scratch(
        self: *LeafNodeArena,
        gpa: Allocator,
        pool: *ValuePool,
        root: ValueId,
        rss: *Rss,
    ) pr_types.PackError!StageRes {
        assert(ValuePool.is_scratch(root));
        const saved_e = self.entry_len;
        const saved_i = self.id_len;
        errdefer {
            self.entry_len = saved_e;
            self.id_len = saved_i;
        }
        var map: StageMap = .{};
        defer map.deinit(gpa);
        var stack: std.ArrayList(CopyFrame) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, .{ .id = root });
        while (stack.items.len > 0) {
            const top = stack.items.len - 1;
            const fr = stack.items[top];
            if (!fr.expanded) {
                if (map.get(fr.id) != null) {
                    _ = stack.pop();
                    continue;
                }
                const src = try stage_source(pool, fr.id);
                if (!ValuePool.is_scratch(src)) {
                    try map.put(gpa, fr.id, src);
                    _ = stack.pop();
                    continue;
                }
                stack.items[top].src = src;
                stack.items[top].expanded = true;
                const e = pool.get(src);
                const kids = if (ValuePool.has_kids(e.tag)) pool.kids_slice(src) else &.{};
                if (try push_entry_kids(gpa, e, kids, &stack, &map, push_kid)) continue;
            }
            const cur = stack.items[top];
            const mapped = map.get(cur.src) orelse
                ((try self.copy_entry(gpa, pool, cur.src, &map, rss)) | value.scratch_bit);
            try map.put(gpa, cur.id, mapped);
            if (cur.src != cur.id) try map.put(gpa, cur.src, mapped);
            _ = stack.pop();
        }
        const out = map.get(root).?;
        if (ValuePool.is_scratch(out)) return .{ .node = out & ~value.scratch_bit };
        return .{ .perm = out };
    }
};

const EqItem = struct { a: ValueId, b_slot: u32, is_perm_b: bool };
fn push_eq_pair(gpa: Allocator, stk: *ArrayList(EqItem), a: ValueId, b: ValueId) !void {
    const is_s = ValuePool.is_scratch(b);
    const slot = if (is_s) b & ~value.scratch_bit else b;
    try stk.append(gpa, .{ .a = a, .b_slot = slot, .is_perm_b = !is_s });
}

/// Structural equality between a live `ValueId` in `pool` and a node rooted in `arena`.
/// Non-`.set_enum` and cross-tag finite sets materialize `b_slot` into `pool.arenas[1]` without
/// truncating afterward, avoiding dangling `enums` cache pointers.
pub fn value_eq_shard(p: *ValuePool, vid: ValueId, ar: *const LeafNodeArena, root: u32) !bool {
    assert(vid != value.none);
    assert(root != node_none);
    var stk: ArrayList(EqItem) = .empty;
    defer stk.deinit(p.gpa);
    try stk.append(p.gpa, .{ .a = vid, .b_slot = root, .is_perm_b = false });
    while (stk.items.len > 0) {
        const cur = stk.pop().?;
        if (cur.is_perm_b) {
            if (!try p.value_eq(cur.a, cur.b_slot)) return false;
            continue;
        }
        const ea0 = p.get(cur.a);
        const eb = ar.entries.get_acq(cur.b_slot).*;
        if (ValuePool.is_set_tag(ea0.tag) and ValuePool.is_set_tag(eb.tag) and
            (ea0.tag != eb.tag or ea0.tag != .set_enum))
        {
            const tmp_b = try materialize_shard_to_scratch(p.gpa, p, ar, cur.b_slot);
            if (!try p.value_eq(cur.a, tmp_b)) return false;
            continue;
        }
        const a_id = if (ea0.tag == .set_enum and ea0.b != 0) try p.elems(cur.a) else cur.a;
        const ea = p.get(a_id);
        if (ea.tag != eb.tag or ea.n != eb.n) return false;
        switch (ea.tag) {
            .bool_v, .int_v => if (ea.i != eb.i) return false,
            .str_v => if (ea.a != eb.a) return false,
            .model_v => if (ea.a != eb.a or ea.b != eb.b) return false,
            .inf_nat, .inf_int, .inf_real, .inf_string, .any_set => {},
            .tuple, .set_enum, .record, .fcn, .rec_set, .cross, .union_set => {
                if (ea.tag == .set_enum and (ea.b != 0 or eb.b != 0)) return false;
                const ak = p.kids_slice(a_id);
                const kc = entry_kid_count(eb);
                const bk = ar.ids.get_slice_acq(eb.a, kc);
                const first = entry_val_first(eb);
                if (first > 0 and !std.mem.eql(u32, ak[0..first], bk[0..first])) return false;
                for (first..kc) |k| try push_eq_pair(p.gpa, &stk, ak[k], bk[k]);
            },
            .subset, .seq_set, .k_subset => {
                if (ea.tag == .k_subset and ea.b != eb.b) return false;
                try push_eq_pair(p.gpa, &stk, ea.a, eb.a);
            },
            .fcn_set, .cup, .cap, .diff => {
                try push_eq_pair(p.gpa, &stk, ea.a, eb.a);
                try push_eq_pair(p.gpa, &stk, ea.b, eb.b);
            },
            else => return false,
        }
    }
    return true;
}

/// Iteratively materializes a shard node into `pool.arenas[1]` without touching `arenas[0]`.
pub fn materialize_shard_to_scratch(
    gpa: Allocator,
    pool: *ValuePool,
    arena: *const LeafNodeArena,
    node_root: u32,
) value.Error!ValueId {
    assert(node_root != node_none);
    const saved_e = pool.arenas[1].entries.items.len;
    const saved_i = pool.arenas[1].ids.items.len;
    errdefer truncate_scratch(pool, saved_e, saved_i);
    const Frame = struct { sidx: u32, expanded: bool = false };
    var stk: ArrayList(Frame) = .empty;
    defer stk.deinit(gpa);
    var map: std.AutoHashMapUnmanaged(u32, ValueId) = .empty;
    defer map.deinit(gpa);
    try stk.append(gpa, .{ .sidx = node_root });
    while (stk.items.len > 0) {
        const top = stk.items.len - 1;
        const fr = stk.items[top];
        if (!fr.expanded) {
            if (map.contains(fr.sidx)) {
                _ = stk.pop();
                continue;
            }
            stk.items[top].expanded = true;
            const e = arena.entries.get_acq(fr.sidx).*;
            const kids = if (ValuePool.has_kids(e.tag))
                arena.ids.get_slice_acq(e.a, entry_kid_count(e))
            else
                &.{};
            if (try push_entry_kids(gpa, e, kids, &stk, &map, push_shard_kid)) continue;
        }
        const cur_sidx = stk.pop().?.sidx;
        if (!map.contains(cur_sidx)) {
            try map.put(gpa, cur_sidx, try mat_one_to_scratch(pool, arena, cur_sidx, &map));
        }
    }
    return map.get(node_root).?;
}

/// Promotes a shard node into `master_pool`'s permanent arena via scratch staging + `promote`.
pub fn promote_shard_node(
    gpa: Allocator,
    mp: *ValuePool,
    arena: *const LeafNodeArena,
    node_root: u32,
    root_fp: value.Fp128,
) value.Error!ValueId {
    assert(mp.shared_perm == null);
    assert(node_root != node_none);
    const saved_e = mp.arenas[1].entries.items.len;
    const saved_i = mp.arenas[1].ids.items.len;
    defer truncate_scratch(mp, saved_e, saved_i);
    const root_sid = try materialize_shard_to_scratch(gpa, mp, arena, node_root);
    if (!root_fp.is_zero()) mp.arenas[1].fps.items[root_sid & ~value.scratch_bit] = root_fp;
    return mp.promote(root_sid);
}

fn push_shard_kid(gpa: Allocator, stk: anytype, map: anytype, id: ValueId) !bool {
    if (!ValuePool.is_scratch(id)) return false;
    const sidx = id & ~value.scratch_bit;
    if (map.contains(sidx)) return false;
    try stk.append(gpa, .{ .sidx = sidx, .expanded = false });
    return true;
}
fn mat_one_to_scratch(
    pool: *ValuePool,
    arena: *const LeafNodeArena,
    sidx: u32,
    map: anytype,
) !ValueId {
    var e = arena.entries.get_acq(sidx).*;
    if (!ValuePool.is_scalar_tag(e.tag)) {
        e.deep = false;
        e.prep = false;
    }
    const ar = &pool.arenas[1];
    if (ValuePool.has_kids(e.tag)) {
        const kc = entry_kid_count(e);
        const first = entry_val_first(e);
        const sk = arena.ids.get_slice_acq(e.a, kc);
        const dst_start: u32 = @intCast(ar.ids.items.len);
        try ar.ids.ensureUnusedCapacity(pool.gpa, kc);
        if (first > 0) ar.ids.appendSliceAssumeCapacity(sk[0..first]);
        for (sk[first..kc]) |c| ar.ids.appendAssumeCapacity(remap_ref(c, map, true));
        e.a = dst_start;
    } else {
        if (ref_arity(e.tag) >= 1) e.a = remap_ref(e.a, map, true);
        if (ref_arity(e.tag) == 2) e.b = remap_ref(e.b, map, true);
    }
    const idx: u32 = @intCast(ar.entries.items.len);
    try ar.entries.append(pool.gpa, e);
    try ar.fps.append(pool.gpa, .zero);
    try ar.enums.append(pool.gpa, value.none);
    return idx | value.scratch_bit;
}
