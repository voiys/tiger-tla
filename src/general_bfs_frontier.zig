//! Frontier two-level arena retention and lock-free same-level fingerprint filter.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const fpset = @import("general_bfs_fpset.zig");
const frontier_packed = @import("general_bfs_frontier_packed.zig");
const mem_util = @import("mem_util.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

pub const NarrowPackedLevel = frontier_packed.NarrowPackedLevel;

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const none = value.none;
const BfsError = fpset.BfsError;
const no_parent = fpset.no_parent;

pub const ValueArena = @typeInfo(@FieldType(value.ValuePool, "arenas")).array.child;

pub const StoredValue = struct {
    entry: value.Entry,
    kids: []const ValueId,

    pub fn from_arena(arena: *const ValueArena, slot: u32) StoredValue {
        assert(slot < arena.entries.items.len);
        const entry = arena.entries.items[slot];
        const start = if (value.ValuePool.has_kids(entry.tag)) entry.a else 0;
        const end = start + kid_count(entry);
        assert(end <= arena.ids.items.len);
        return .{ .entry = entry, .kids = arena.ids.items[start..end] };
    }

    pub fn kid_count(entry: value.Entry) u32 {
        assert(entry.tag != .lazy_fcn);
        assert(entry.tag != .filter_set);
        assert(entry.n <= std.math.maxInt(u32) / 2);
        return switch (entry.tag) {
            .record, .fcn, .rec_set => entry.n * 2,
            .tuple, .set_enum, .cross, .union_set => entry.n,
            else => 0,
        };
    }

    pub fn word(self: StoredValue) u64 {
        assert(self.kids.len == kid_count(self.entry));
        const e = self.entry;
        const a = if (value.ValuePool.has_kids(e.tag)) 0 else e.a;
        const header = [_]u64{ @backingInt(e.tag), e.n, a, e.b, @bitCast(e.i) };
        const seed = std.hash.Wyhash.hash(0, std.mem.asBytes(&header));
        assert(a == 0 or self.kids.len == 0);
        return std.hash.Wyhash.hash(seed, std.mem.sliceAsBytes(self.kids));
    }

    pub fn matches(self: StoredValue, other: StoredValue) bool {
        assert(self.kids.len == kid_count(self.entry));
        assert(other.kids.len == kid_count(other.entry));
        const a = self.entry;
        const b = other.entry;
        if (a.tag != b.tag or a.n != b.n or a.b != b.b or a.i != b.i) return false;
        if (!value.ValuePool.has_kids(a.tag)) return a.a == b.a;
        return std.mem.eql(ValueId, self.kids, other.kids);
    }
};

pub const LevelValueIndex = struct {
    arena: *const ValueArena,

    pub fn hash(self: LevelValueIndex, key: u32) u64 {
        assert(key < self.arena.entries.items.len);
        assert(self.arena.entries.items.len == self.arena.fps.items.len);
        return StoredValue.from_arena(self.arena, key).word();
    }

    pub fn eql(self: LevelValueIndex, a: u32, b: u32) bool {
        assert(a < self.arena.entries.items.len);
        assert(b < self.arena.entries.items.len);
        return a == b;
    }
};

pub const LevelValueLookup = struct {
    arena: *const ValueArena,

    pub fn hash(self: LevelValueLookup, key: StoredValue) u64 {
        assert(self.arena.entries.items.len == self.arena.fps.items.len);
        assert(key.kids.len == StoredValue.kid_count(key.entry));
        return key.word();
    }

    pub fn eql(self: LevelValueLookup, key: StoredValue, slot: u32) bool {
        assert(slot < self.arena.entries.items.len);
        assert(key.kids.len == StoredValue.kid_count(key.entry));
        return key.matches(StoredValue.from_arena(self.arena, slot));
    }
};

inline fn reset_or_swap_list(
    T: type,
    gpa: std.mem.Allocator,
    curr: *std.ArrayList(T),
    next: *std.ArrayList(T),
    empty: bool,
) void {
    if (empty) {
        curr.deinit(gpa);
        curr.* = .empty;
        next.deinit(gpa);
        next.* = .empty;
    } else {
        value.truncate_list(curr, 0);
        std.mem.swap(std.ArrayList(T), curr, next);
    }
}

/// The evaluator's scratch arena contains the current level as a prefix, followed by temporary
/// values for one expansion. The next level has an independent arena with the same ID encoding.
pub const Frontier = struct {
    first: u32 = 0,
    end: u32 = 0,
    level: u32 = 1,
    curr_rows: std.ArrayList(ValueId) = .empty,
    next_rows: std.ArrayList(ValueId) = .empty,
    curr_packed: std.ArrayList(packed_row.LeafId) = .empty,
    next_packed: std.ArrayList(packed_row.LeafId) = .empty,
    curr_narrow: NarrowPackedLevel = .{},
    next_narrow: NarrowPackedLevel = .{},
    batch_parents: []packed_row.LeafId = &.{},
    batch_cands: []frontier_packed.NarrowCand = &.{},
    curr_accs: std.ArrayList(value.Fp128) = .empty,
    next_accs: std.ArrayList(value.Fp128) = .empty,
    next_level_arena: ValueArena = .{},
    next_has_shallow: bool = false,
    curr_entries: usize = 0,
    curr_ids: usize = 0,
    /// Values whose lazy caches may refer to expansion temporaries after evaluation.
    shallow: std.ArrayList(struct { slot: u32, deep: bool, prep: bool }) = .empty,
    curr_remap: value.EpochMap(u32, ValueId) = .empty,
    temp_remap: value.EpochMap(u32, ValueId) = .empty,
    work: std.ArrayList(ValueId) = .empty,
    kids: std.ArrayList(ValueId) = .empty,
    index: std.HashMapUnmanaged(u32, void, LevelValueIndex, 80) = .empty,

    pub fn release_arena(arena: *ValueArena, alloc: std.mem.Allocator) void {
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        arena.entries.deinit(alloc);
        arena.ids.deinit(alloc);
        arena.fps.deinit(alloc);
        arena.enums.deinit(alloc);
        arena.* = .{};
    }

    pub fn deinit(self: *Frontier, env: *ModelEnv, gpa: std.mem.Allocator) void {
        assert(self.first <= self.end);
        assert(env.pool.consistent());
        if (self.curr_entries != 0) release_arena(&env.pool.arenas[1], env.gpa);
        release_arena(&self.next_level_arena, env.gpa);
        self.curr_remap.deinit(gpa);
        self.temp_remap.deinit(gpa);
        self.curr_narrow.deinit(gpa);
        self.next_narrow.deinit(gpa);
        if (self.batch_parents.len > 0) gpa.free(self.batch_parents);
        self.batch_parents = &.{};
        if (self.batch_cands.len > 0) gpa.free(self.batch_cands);
        self.batch_cands = &.{};
        mem_util.deinit_fields(self, gpa);
    }

    pub fn ensure_batch_parents(
        self: *Frontier,
        gpa: std.mem.Allocator,
        stride: usize,
    ) error{OutOfMemory}!void {
        assert(stride > 0);
        assert(stride <= packed_row.max_flat_slots);
        if (self.batch_cands.len < frontier_packed.narrow_cand_cap) {
            self.batch_cands = try gpa.alloc(
                frontier_packed.NarrowCand,
                frontier_packed.narrow_cand_cap,
            );
        }
        const need = frontier_packed.max_batch_parents * stride;
        if (self.batch_parents.len >= need) return;
        const next = try gpa.alloc(packed_row.LeafId, need);
        if (self.batch_parents.len > 0) gpa.free(self.batch_parents);
        self.batch_parents = next;
    }

    pub fn materialize_next_to_wide(
        self: *Frontier,
        gpa: std.mem.Allocator,
    ) error{OutOfMemory}!void {
        assert(self.first <= self.end);
        assert(self.next_packed.items.len == 0 or !self.next_narrow.is_active());
        if (!self.next_narrow.is_active()) return;
        try self.next_narrow.append_all_to_wide(gpa, &self.next_packed);
        self.next_narrow.deinit(gpa);
    }

    pub fn advance_packed(self: *Frontier, gpa: std.mem.Allocator, end: u32) void {
        assert(self.end <= end);
        assert(self.first <= self.end);
        assert(self.next_packed.items.len == 0 or !self.next_narrow.is_active());
        if (self.next_narrow.is_active()) {
            self.curr_narrow.deinit(gpa);
            self.curr_narrow = self.next_narrow;
            self.next_narrow = .{};
            reset_or_swap_list(packed_row.LeafId, gpa, &self.curr_packed, &self.next_packed, true);
            reset_or_swap_list(value.Fp128, gpa, &self.curr_accs, &self.next_accs, false);
        } else {
            self.curr_narrow.deinit(gpa);
            self.next_narrow.deinit(gpa);
            const empty = self.next_packed.items.len == 0;
            reset_or_swap_list(packed_row.LeafId, gpa, &self.curr_packed, &self.next_packed, empty);
            reset_or_swap_list(value.Fp128, gpa, &self.curr_accs, &self.next_accs, empty);
        }
        self.first = self.end;
        self.end = end;
        self.level += 1;
    }

    pub fn advance(
        self: *Frontier,
        env: *ModelEnv,
        gpa: std.mem.Allocator,
        end: u32,
    ) BfsError!void {
        assert(self.end <= end);
        assert(env.drivers.items.len == 0);
        const curr_level_arena = &env.pool.arenas[1];
        const empty =
            self.next_rows.items.len == 0 and self.next_level_arena.entries.items.len == 0;
        if (empty) {
            release_arena(curr_level_arena, env.gpa);
            release_arena(&self.next_level_arena, env.gpa);
        } else {
            curr_level_arena.reset();
            std.mem.swap(ValueArena, curr_level_arena, &self.next_level_arena);
        }
        reset_or_swap_list(ValueId, gpa, &self.curr_rows, &self.next_rows, empty);
        reset_or_swap_list(value.Fp128, gpa, &self.curr_accs, &self.next_accs, empty);
        env.pool.scratch_epoch +%= 1;
        if (env.pool.scratch_epoch == 0) env.pool.scratch_epoch = 1;
        self.curr_entries = curr_level_arena.entries.items.len;
        self.curr_ids = curr_level_arena.ids.items.len;
        self.first = self.end;
        self.end = end;
        self.level += 1;
        self.index.clearRetainingCapacity();
        self.curr_remap.clear();
        self.temp_remap.clear();
        value.truncate_list(&self.shallow, 0);
        if (self.next_has_shallow) {
            self.next_has_shallow = false;
            for (curr_level_arena.entries.items, 0..) |e, slot| {
                if (!e.deep or !e.prep) {
                    try self.shallow.append(gpa, .{
                        .slot = @intCast(slot),
                        .deep = e.deep,
                        .prep = e.prep,
                    });
                }
            }
        }
    }

    pub fn reset_expansion(self: *Frontier, env: *ModelEnv) void {
        assert(self.curr_entries <= env.pool.scratch_count());
        assert(self.curr_ids <= env.pool.arenas[1].ids.items.len);
        // Reset evaluator frames and bindings without resetting the frontier's value IDs.
        var retained: ValueArena = .{};
        std.mem.swap(ValueArena, &retained, &env.pool.arenas[1]);
        env.reset_scratch();
        std.mem.swap(ValueArena, &retained, &env.pool.arenas[1]);
        const arena = &env.pool.arenas[1];
        for (self.shallow.items) |item| {
            const e = &arena.entries.items[item.slot];
            assert(!item.deep or arena.enums.items[item.slot] == none);
            e.deep = item.deep;
            arena.enums.items[item.slot] = none;
            e.prep = item.prep;
        }
        value.truncate_list(&arena.entries, self.curr_entries);
        value.truncate_list(&arena.fps, self.curr_entries);
        value.truncate_list(&arena.enums, self.curr_entries);
        value.truncate_list(&arena.ids, self.curr_ids);
        self.temp_remap.clear();
    }

    pub fn prepare_parallel(self: *Frontier, env: *ModelEnv) BfsError!void {
        assert(self.curr_entries <= env.pool.scratch_count());
        assert(self.curr_ids <= env.pool.arenas[1].ids.items.len);
        if (self.level <= 1 or self.shallow.items.len == 0) return;
        const arena = &env.pool.arenas[1];
        var keep: usize = 0;
        for (self.shallow.items) |item| {
            const id: ValueId = item.slot | value.scratch_bit;
            const e = arena.entries.items[item.slot];
            const sz = if (value.ValuePool.is_set_tag(e.tag)) env.pool.known_size(id) else -1;
            const want_deep = (e.tag == .set_enum and e.b != 0) or
                (value.ValuePool.is_set_tag(e.tag) and e.fin and sz >= 0 and sz <= 256);
            if (want_deep) {
                env.pool.ensure(.deep, id) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => {},
                };
            }
            const after = arena.entries.items[item.slot];
            if (!after.deep or !after.prep) {
                self.shallow.items[keep] = .{
                    .slot = item.slot,
                    .deep = after.deep,
                    .prep = after.prep,
                };
                keep += 1;
            }
        }
        self.shallow.shrinkRetainingCapacity(keep);
        self.curr_entries = arena.entries.items.len;
        self.curr_ids = arena.ids.items.len;
    }

    pub fn store_row(
        self: *Frontier,
        env: *ModelEnv,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        row_values: []const ValueId,
    ) value.Error!void {
        assert(row_values.len == env.var_count());
        assert(self.work.items.len == 0);
        const before = self.next_rows.items.len;
        errdefer self.next_rows.shrinkRetainingCapacity(before);
        try self.next_rows.ensureUnusedCapacity(gpa, row_values.len);
        const allow_lazy = env.view != null;
        for (row_values) |id| {
            const c = try self.copy_value(env, arena_alloc, gpa, id, allow_lazy);
            self.next_rows.appendAssumeCapacity(c);
        }
        assert(self.next_rows.items.len == before + row_values.len);
    }

    fn source(env: *ModelEnv, id: ValueId, allow_lazy: bool) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(id));
        const pool = &env.pool;
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .lazy_fcn, .filter_set => if (allow_lazy) blk: {
                const kept = try pool.promote_keep_lazy(id);
                try env.end_persistent();
                break :blk kept;
            } else pool.fail(
                "Attempted to fingerprint a non-value (operator or lazy function).",
                .{},
            ),
            .set_enum => if (e.b != 0) pool.elems(id) else id,
            .cup, .cap, .diff, .union_set => if (e.fin) pool.elems(id) else id,
            else => id,
        };
    }

    fn resolved(self: *const Frontier, id: ValueId) ValueId {
        assert(id != none);
        if (!value.ValuePool.is_scratch(id)) return id;
        const slot = id & ~value.scratch_bit;
        assert(slot < value.arena_entries_max);
        return if (slot < self.curr_entries)
            self.curr_remap.get(slot) orelse none
        else
            self.temp_remap.get(slot) orelse none;
    }

    fn copy_value(
        self: *Frontier,
        env: *ModelEnv,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        root: ValueId,
        allow_lazy: bool,
    ) value.Error!ValueId {
        const pool = &env.pool;
        assert(root != none);
        assert(self.work.items.len == 0);
        const existing = self.resolved(root);
        if (existing != none) return existing;
        try self.work.append(gpa, root);
        defer self.work.clearRetainingCapacity();
        while (self.work.getLastOrNull()) |id| {
            if (self.resolved(id) != none) {
                _ = self.work.pop();
                continue;
            }
            const src = try source(env, id, allow_lazy);
            if (value.ValuePool.is_scratch(src) and try self.push_children(pool, gpa, src)) {
                continue;
            }
            const copy = if (value.ValuePool.is_scratch(src))
                try self.copy_entry(pool, arena_alloc, gpa, src)
            else
                src;
            const slot = id & ~value.scratch_bit;
            if (slot < self.curr_entries) {
                try self.curr_remap.put(gpa, slot, copy);
            } else {
                try self.temp_remap.put(gpa, slot, copy);
            }
            _ = self.work.pop();
        }
        assert(self.resolved(root) != none);
        return self.resolved(root);
    }

    fn push_children(
        self: *Frontier,
        pool: *const value.ValuePool,
        gpa: std.mem.Allocator,
        src: ValueId,
    ) BfsError!bool {
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = self.work.items.len;
        for (first..count) |k| try self.push_child(gpa, pool.kid(src, @intCast(k)));
        switch (e.tag) {
            .subset, .seq_set, .k_subset => try self.push_child(gpa, e.a),
            .fcn_set, .cup, .cap, .diff => {
                try self.push_child(gpa, e.a);
                try self.push_child(gpa, e.b);
            },
            else => {},
        }
        return self.work.items.len != before;
    }

    fn push_child(self: *Frontier, gpa: std.mem.Allocator, id: ValueId) BfsError!void {
        assert(id != none);
        assert(self.work.items.len > 0);
        if (self.resolved(id) == none) try self.work.append(gpa, id);
    }

    fn copy_entry(
        self: *Frontier,
        pool: *const value.ValuePool,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        src: ValueId,
    ) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(src));
        assert(self.work.items.len > 0);
        var e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        try self.kids.resize(gpa, count);
        for (self.kids.items, 0..) |*kid, k| {
            const id = pool.kid(src, @intCast(k));
            kid.* = if (k < first) id else self.resolved(id);
            assert(k < first or kid.* != none);
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => e.a = self.resolved(e.a),
            .fcn_set, .cup, .cap, .diff => {
                e.a = self.resolved(e.a);
                e.b = self.resolved(e.b);
            },
            else => {},
        }
        update_entry_flags(&e, pool, &self.next_level_arena, self.kids.items[first..]);
        const fp = pool.fp_cached(src);
        return self.intern_value(arena_alloc, gpa, .{ .entry = e, .kids = self.kids.items }, fp);
    }

    pub fn intern_value(
        self: *Frontier,
        alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        item: StoredValue,
        fp: value.Fp128,
    ) BfsError!ValueId {
        const arena = &self.next_level_arena;
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        const lookup: LevelValueLookup = .{ .arena = arena };
        if (self.index.getKeyAdapted(item, lookup)) |slot| {
            if (!fp.is_zero()) arena.fps.items[slot] = fp;
            return slot | value.scratch_bit;
        }
        const slot: u32 = @intCast(arena.entries.items.len);
        if (slot >= value.arena_entries_max) return error.OutOfMemory;
        try arena.reserve_one(alloc, item.kids.len);
        try self.index.ensureUnusedCapacityContext(gpa, 1, .{ .arena = arena });
        var e = item.entry;
        if (value.ValuePool.has_kids(e.tag)) {
            e.a = @intCast(arena.ids.items.len);
            arena.ids.appendSliceAssumeCapacity(item.kids);
        }
        arena.entries.appendAssumeCapacity(e);
        arena.fps.appendAssumeCapacity(fp);
        arena.enums.appendAssumeCapacity(none);
        if (!e.deep or !e.prep) self.next_has_shallow = true;
        self.index.putAssumeCapacityNoClobberContext(slot, {}, .{ .arena = arena });
        return slot | value.scratch_bit;
    }
};

pub fn update_entry_flags(
    e: *value.Entry,
    pool: *const value.ValuePool,
    next_arena: *const ValueArena,
    kids: []const ValueId,
) void {
    switch (e.tag) {
        .tuple, .record, .fcn, .set_enum => {
            if (e.tag == .set_enum and e.b != 0) {
                e.deep = false;
                e.prep = true;
            } else {
                e.deep = true;
                for (kids) |id| if (value.ValuePool.is_scratch(id)) {
                    e.deep = e.deep and next_arena.entries.items[id & ~value.scratch_bit].deep;
                } else {
                    e.deep = e.deep and pool.get(id).deep;
                };
                e.prep = true;
            }
        },
        .interval,
        .subset,
        .seq_set,
        .k_subset,
        .fcn_set,
        .rec_set,
        .cross,
        .cup,
        .cap,
        .diff,
        .union_set,
        => {
            e.deep = false;
            e.prep = false;
        },
        else => {},
    }
}

pub const LevelSlot = struct {
    meta: std.atomic.Value(u32) = .init(0),
    min_sid: std.atomic.Value(u32) = .init(no_parent),
    fp_lo: u64 = 0,
    fp_hi: u64 = 0,
};

pub const LevelHit = struct {
    slot: u32 = no_parent,
    hit: bool,
    need_stage: bool,
};

/// A reservation marks the earliest admitted parent, never proof of validation.
/// Each worker visits its parents and their successors in order. Only a strictly
/// earlier parent can replace the first occurrence, including within a single chunk.
pub const AtomicLevelSet = struct {
    slots: []LevelSlot = &.{},
    mask: usize = 0,
    epoch: u32 = 0,
    active: bool = false,

    const max_probe: usize = 64;
    const max_slots: usize = 1 << 20;
    const max_epoch: u32 = (1 << 30) - 1;

    pub fn deinit(self: *AtomicLevelSet, gpa: std.mem.Allocator) void {
        assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        if (self.slots.len > 0) gpa.free(self.slots);
        self.* = .{};
    }

    pub fn prepare(
        self: *AtomicLevelSet,
        gpa: std.mem.Allocator,
        level_len: u32,
        enable: bool,
    ) BfsError!void {
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        self.active = enable;
        if (!enable) return;
        const want_raw = @max(@as(usize, 4096), @min(max_slots, @as(usize, level_len) * 4));
        const cap = std.math.ceilPowerOfTwoAssert(usize, want_raw);
        if (self.slots.len < cap) {
            const next = try gpa.alloc(LevelSlot, cap);
            @memset(next, .{});
            if (self.slots.len > 0) gpa.free(self.slots);
            self.slots = next;
            self.mask = cap - 1;
            self.epoch = 1;
            return;
        }
        self.epoch += 1;
        if (self.epoch > max_epoch) {
            @memset(self.slots, .{});
            self.epoch = 1;
        }
        assert(self.epoch > 0);
        assert(self.epoch <= max_epoch);
    }

    inline fn probe_mode(
        self: *AtomicLevelSet,
        fp: value.Fp128,
        sid: u32,
        comptime do_insert: bool,
    ) LevelHit {
        assert(self.active);
        assert(self.slots.len > 0);
        assert(self.epoch > 0);
        assert(self.epoch <= max_epoch);
        const ep = self.epoch;
        const busy: u32 = (ep << 2) | 1;
        const ready: u32 = (ep << 2) | 2;
        var idx: usize = @intCast(fp.lo & self.mask);
        var p: usize = 0;
        while (p < max_probe) : (p += 1) {
            const sl = &self.slots[idx];
            var m = sl.meta.load(.acquire);
            if ((m >> 2) != ep) {
                if (!do_insert) return .{ .hit = false, .need_stage = true };
                if (sl.meta.cmpxchgStrong(m, busy, .acq_rel, .acquire)) |observed| {
                    m = observed;
                } else {
                    sl.fp_lo = fp.lo;
                    sl.fp_hi = fp.hi;
                    sl.min_sid.store(sid, .monotonic);
                    sl.meta.store(ready, .release);
                    return .{ .hit = false, .need_stage = true, .slot = @intCast(idx) };
                }
            }
            // Never probe past an unfinished publication of this same key.
            while (m == busy) {
                std.atomic.spinLoopHint();
                m = sl.meta.load(.acquire);
            }
            assert(m == ready);
            if (sl.fp_lo == fp.lo and sl.fp_hi == fp.hi) {
                const lowered = sid < sl.min_sid.load(.monotonic) and
                    sid < sl.min_sid.fetchMin(sid, .monotonic);
                return .{ .hit = true, .need_stage = lowered, .slot = @intCast(idx) };
            }
            idx = (idx + p + 1) & self.mask;
        }
        // A probe overflow stages all contenders for ordered serial deduplication.
        return .{ .hit = false, .need_stage = true };
    }

    pub fn lookup(self: *AtomicLevelSet, fp: value.Fp128, sid: u32) LevelHit {
        return self.probe_mode(fp, sid, false);
    }

    pub fn reserve(self: *AtomicLevelSet, fp: value.Fp128, sid: u32) LevelHit {
        assert(self.active);
        assert(sid != no_parent);
        return self.probe_mode(fp, sid, true);
    }

    pub fn insert_ok(self: *AtomicLevelSet, fp: value.Fp128, sid: u32) bool {
        return self.probe_mode(fp, sid, true).need_stage;
    }
};

test {
    _ = frontier_packed;
}
