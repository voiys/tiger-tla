//! Tier-2 breadth-first model checker over the general evaluator (`eval.ModelEnv`).
//!
//! Semantics follow TLC (and fasttlc's checker): initial states are counted as generated, a
//! state outside the CONSTRAINT is not stored but its invariants are still checked, invariants
//! are checked on every initial state and on every new successor in generation order, and a
//! violation reports the shortest trace (BFS parents) up to the offending state.
//!
//! Safety searches retain two levels of state values and replay the recorded shortest path.
//! Graph searches keep permanent rows for liveness. The search runs on one worker:
//! the evaluator and the value arenas are single-threaded, so `CheckOptions.workers` is accepted
//! but the search does not split across threads.
const std = @import("std");
const ast = @import("ast.zig");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const none = value.none;
const no_parent: u32 = std.math.maxInt(u32);

pub const BfsError = error{OutOfMemory};

pub const TemporalHit = union(enum) {
    violated: struct {
        prop_name: []const u8,
        states: []u32,
        actions: []i32,
    },
    eval_error: []const u8,
};

pub const TemporalHooks = struct {
    ctx: *anyopaque,
    on_init_fn: ?*const fn (
        ctx: *anyopaque,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    on_step_fn: ?*const fn (
        ctx: *anyopaque,
        src_id: u32,
        dst_id: u32,
        dst_row: []const ValueId,
        act: i32,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    periodic_live_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        all_rows: []const ValueId,
        result: *types.CheckResult,
    ) BfsError!bool = null,
};

// ==================================================================== fingerprint set

/// Open-addressing fingerprint set, with state IDs when recording graph edges.
pub const FpSet = struct {
    keys: []u64,
    ids: []u32,
    size: u32,
    mask: u64,

    const zero_fp: u64 = 0x9E37_79B9_7F4A_7C15;

    pub fn init(gpa: std.mem.Allocator, cap: u64) BfsError!FpSet {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= 16);
        return init_mode(gpa, cap, true);
    }

    fn init_mode(gpa: std.mem.Allocator, cap: u64, save_ids: bool) BfsError!FpSet {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= 16);
        if (cap > std.math.maxInt(usize) / @sizeOf(u64)) return error.OutOfMemory;
        const len: usize = @intCast(cap);
        const keys = try gpa.alloc(u64, len);
        errdefer gpa.free(keys);
        const ids = try gpa.alloc(u32, if (save_ids) len else 0);
        @memset(keys, 0);
        @memset(ids, 0);
        return .{ .keys = keys, .ids = ids, .size = 0, .mask = cap - 1 };
    }

    pub fn deinit(self: *FpSet, gpa: std.mem.Allocator) void {
        assert(self.size <= self.mask);
        assert(self.ids.len == 0 or self.keys.len == self.ids.len);
        gpa.free(self.keys);
        gpa.free(self.ids);
        self.* = undefined;
    }

    fn norm(fp: u64) u64 {
        assert(zero_fp != 0);
        const r = if (fp == 0) zero_fp else fp;
        assert(r != 0);
        return r;
    }

    pub fn get(self: *const FpSet, fp0: u64) ?u32 {
        assert(self.ids.len == 0 or self.keys.len == self.ids.len);
        assert(self.size <= self.mask);
        const fp = norm(fp0);
        var i = fp & self.mask;
        var probes: u64 = 0;
        while (probes <= self.mask) : (probes += 1) {
            const k = self.keys[@intCast(i)];
            if (k == 0) return null;
            if (k == fp) return if (self.ids.len == 0) 0 else self.ids[@intCast(i)];
            i = (i + 1) & self.mask;
        }
        unreachable;
    }

    /// A duplicate returns its stored ID, or zero when IDs are omitted.
    pub fn put(self: *FpSet, gpa: std.mem.Allocator, fp0: u64, id: u32) BfsError!?u32 {
        assert(self.ids.len == 0 or self.keys.len == self.ids.len);
        assert(self.size <= self.mask);
        const save_ids = self.ids.len != 0;
        const max_size = (self.keys.len / 4) * @as(usize, if (save_ids) 2 else 3);
        const fp = norm(fp0);
        var i = fp & self.mask;
        while (self.keys[@intCast(i)] != 0) : (i = (i + 1) & self.mask) {
            if (self.keys[@intCast(i)] == fp) {
                return if (save_ids) self.ids[@intCast(i)] else 0;
            }
        }
        if (self.size >= max_size) {
            try self.grow(gpa);
            i = fp & self.mask;
            while (self.keys[@intCast(i)] != 0) i = (i + 1) & self.mask;
        }
        self.keys[@intCast(i)] = fp;
        if (save_ids) self.ids[@intCast(i)] = id;
        self.size += 1;
        return null;
    }

    fn grow(self: *FpSet, gpa: std.mem.Allocator) BfsError!void {
        assert(self.ids.len == 0 or self.keys.len == self.ids.len);
        const cap: u64 = @as(u64, self.keys.len) * 2;
        const save_ids = self.ids.len != 0;
        var bigger = try init_mode(gpa, cap, save_ids);
        for (self.keys, 0..) |k, slot| {
            if (k == 0) continue;
            var i = k & bigger.mask;
            while (bigger.keys[@intCast(i)] != 0) i = (i + 1) & bigger.mask;
            bigger.keys[@intCast(i)] = k;
            if (save_ids) bigger.ids[@intCast(i)] = self.ids[slot];
        }
        bigger.size = self.size;
        self.deinit(gpa);
        self.* = bigger;
        assert(self.keys.len == cap);
    }
};

// ==================================================================== state fingerprints

fn mix64(x0: u64) u64 {
    const mult_a: u64 = 0xBF58_476D_1CE4_E5B9;
    const mult_b: u64 = 0x94D0_49BB_1331_11EB;
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> 30;
    x *%= mult_a;
    x ^= x >> 27;
    x *%= mult_b;
    return x ^ (x >> 31);
}

fn var_term(i: u32, word: u64) u64 {
    assert(i < std.math.maxInt(u32));
    assert(word != 0);
    return mix64(word ^ ((@as(u64, i) + 1) *% 0x9E37_79B9_7F4A_7C15));
}

// ==================================================================== the checker

const Failure = struct {
    status: types.CheckStatus,
    name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    /// state ids of the trace (the last one may be `trace_extra` instead)
    trace_to: u32 = no_parent,
    /// a successor that is not (or not yet) stored, appended after `trace_to`
    extra_row: ?[]const ValueId = null,
    extra_act: i32 = -1,
    queue_adjust: u64 = 0,
    /// TLC's error code for an evaluation error (`eval_code_invariant`/`eval_code_spec`), or 0.
    eval_code: u16 = 0,
    /// the evaluation error happened on a state outside the model
    eval_nested: bool = false,
    initial_violation: bool = false,
    safety_temporal: bool = false,
    /// Pre-formatted trace from an on-the-fly safety temporal monitor or periodic liveness check.
    custom_trace: ?[]const u8 = null,
    periodic_result: ?types.CheckResult = null,
};

const PermMap = std.AutoHashMapUnmanaged(u32, u32);
const sym_group_max: usize = 1 << 16;

const ValueArena = @typeInfo(@FieldType(value.ValuePool, "arenas")).array.child;

const StoredValue = struct {
    entry: value.Entry,
    kids: []const ValueId,

    fn from_arena(arena: *const ValueArena, slot: u32) StoredValue {
        assert(slot < arena.entries.items.len);
        const entry = arena.entries.items[slot];
        const start = if (value.ValuePool.has_kids(entry.tag)) entry.a else 0;
        const end = start + kid_count(entry);
        assert(end <= arena.ids.items.len);
        return .{ .entry = entry, .kids = arena.ids.items[start..end] };
    }

    fn kid_count(entry: value.Entry) u32 {
        assert(entry.tag != .lazy_fcn and entry.tag != .filter_set);
        assert(entry.n <= std.math.maxInt(u32) / 2);
        return switch (entry.tag) {
            .record, .fcn, .rec_set => entry.n * 2,
            .tuple, .set_enum, .cross, .union_set => entry.n,
            else => 0,
        };
    }

    fn word(self: StoredValue) u64 {
        assert(self.kids.len == kid_count(self.entry));
        const e = self.entry;
        const a = if (value.ValuePool.has_kids(e.tag)) 0 else e.a;
        const header = [_]u64{ @intFromEnum(e.tag), e.n, a, e.b, @bitCast(e.i) };
        const seed = std.hash.Wyhash.hash(0, std.mem.asBytes(&header));
        assert(a == 0 or self.kids.len == 0);
        return std.hash.Wyhash.hash(seed, std.mem.sliceAsBytes(self.kids));
    }

    fn matches(self: StoredValue, other: StoredValue) bool {
        assert(self.kids.len == kid_count(self.entry));
        assert(other.kids.len == kid_count(other.entry));
        const a = self.entry;
        const b = other.entry;
        if (a.tag != b.tag or a.n != b.n or a.b != b.b or a.i != b.i) return false;
        if (!value.ValuePool.has_kids(a.tag)) return a.a == b.a;
        return std.mem.eql(ValueId, self.kids, other.kids);
    }
};

const LevelValueIndex = struct {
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

const LevelValueLookup = struct {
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

/// The evaluator's scratch arena contains the current level as a prefix, followed by temporary
/// values for one expansion. The next level has an independent arena with the same ID encoding.
const Frontier = struct {
    first: u32 = 0,
    end: u32 = 0,
    level: u32 = 1,
    curr_rows: std.ArrayList(ValueId) = .empty,
    next_rows: std.ArrayList(ValueId) = .empty,
    next_level_arena: ValueArena = .{},
    curr_entries: usize = 0,
    curr_ids: usize = 0,
    /// Values whose lazy caches may refer to expansion temporaries after evaluation.
    shallow: std.ArrayList(struct { slot: u32, deep: bool, prep: bool }) = .empty,
    remap: std.ArrayList(ValueId) = .empty,
    work: std.ArrayList(ValueId) = .empty,
    kids: std.ArrayList(ValueId) = .empty,
    index: std.HashMapUnmanaged(u32, void, LevelValueIndex, 80) = .empty,

    fn release_arena(arena: *ValueArena, alloc: std.mem.Allocator) void {
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        arena.entries.deinit(alloc);
        arena.ids.deinit(alloc);
        arena.fps.deinit(alloc);
        arena.enums.deinit(alloc);
        arena.* = .{};
    }

    fn deinit(self: *Frontier, env: *ModelEnv, gpa: std.mem.Allocator) void {
        assert(self.first <= self.end);
        assert(env.pool.consistent());
        if (self.curr_entries != 0) release_arena(&env.pool.arenas[1], env.gpa);
        release_arena(&self.next_level_arena, env.gpa);
        inline for (.{
            &self.curr_rows, &self.next_rows, &self.shallow, &self.remap,
            &self.work,      &self.kids,      &self.index,
        }) |list| list.deinit(gpa);
    }

    fn advance(self: *Frontier, env: *ModelEnv, gpa: std.mem.Allocator, end: u32) BfsError!void {
        assert(self.end <= end);
        assert(env.drivers.items.len == 0);
        const curr_level_arena = &env.pool.arenas[1];
        release_arena(curr_level_arena, env.gpa);
        std.mem.swap(ValueArena, curr_level_arena, &self.next_level_arena);
        self.curr_entries = curr_level_arena.entries.items.len;
        self.curr_ids = curr_level_arena.ids.items.len;
        self.curr_rows.deinit(gpa);
        self.curr_rows = self.next_rows;
        self.next_rows = .empty;
        self.first = self.end;
        self.end = end;
        self.level += 1;
        self.index.clearRetainingCapacity();
        self.remap.clearRetainingCapacity();
        self.shallow.clearRetainingCapacity();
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

    fn reset_expansion(self: *Frontier, env: *ModelEnv) void {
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
        arena.entries.shrinkRetainingCapacity(self.curr_entries);
        arena.fps.shrinkRetainingCapacity(self.curr_entries);
        arena.enums.shrinkRetainingCapacity(self.curr_entries);
        arena.ids.shrinkRetainingCapacity(self.curr_ids);
        self.remap.shrinkRetainingCapacity(@min(self.remap.items.len, self.curr_entries));
    }

    fn store_row(
        self: *Frontier,
        env: *ModelEnv,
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
            self.next_rows.appendAssumeCapacity(try self.copy_value(env, gpa, id, allow_lazy));
        }
        assert(self.next_rows.items.len == before + row_values.len);
    }

    fn source(env: *ModelEnv, id: ValueId, allow_lazy: bool) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(id));
        const pool = &env.pool;
        assert(pool.consistent());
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
        return if (slot < self.remap.items.len) self.remap.items[slot] else none;
    }

    fn copy_value(
        self: *Frontier,
        env: *ModelEnv,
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
                try self.copy_entry(pool, gpa, src)
            else
                src;
            const slot = id & ~value.scratch_bit;
            if (slot >= self.remap.items.len) {
                const old = self.remap.items.len;
                try self.remap.resize(gpa, pool.scratch_count());
                @memset(self.remap.items[old..], none);
            }
            self.remap.items[slot] = copy;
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
        switch (e.tag) {
            .tuple, .record, .fcn, .set_enum => {
                if (e.tag == .set_enum and e.b != 0) {
                    e.deep = false;
                    e.prep = true;
                } else {
                    e.deep = true;
                    for (self.kids.items[first..]) |id| if (value.ValuePool.is_scratch(id)) {
                        e.deep = e.deep and
                            self.next_level_arena.entries.items[id & ~value.scratch_bit].deep;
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
        const fp = pool.arenas[1].fps.items[src & ~value.scratch_bit];
        return self.intern_value(pool.gpa, gpa, .{ .entry = e, .kids = self.kids.items }, fp);
    }

    fn intern_value(
        self: *Frontier,
        alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        item: StoredValue,
        fp: u64,
    ) BfsError!ValueId {
        const arena = &self.next_level_arena;
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        const lookup: LevelValueLookup = .{ .arena = arena };
        if (self.index.getKeyAdapted(item, lookup)) |slot| {
            if (fp != 0) arena.fps.items[slot] = fp;
            return slot | value.scratch_bit;
        }
        const slot: u32 = @intCast(arena.entries.items.len);
        if (slot >= value.arena_entries_max) return error.OutOfMemory;
        try arena.entries.ensureUnusedCapacity(alloc, 1);
        try arena.fps.ensureUnusedCapacity(alloc, 1);
        try arena.enums.ensureUnusedCapacity(alloc, 1);
        try arena.ids.ensureUnusedCapacity(alloc, item.kids.len);
        try self.index.ensureUnusedCapacityContext(gpa, 1, .{ .arena = arena });
        var e = item.entry;
        if (value.ValuePool.has_kids(e.tag)) {
            e.a = @intCast(arena.ids.items.len);
            arena.ids.appendSliceAssumeCapacity(item.kids);
        }
        arena.entries.appendAssumeCapacity(e);
        arena.fps.appendAssumeCapacity(fp);
        arena.enums.appendAssumeCapacity(none);
        self.index.putAssumeCapacityNoClobberContext(slot, {}, .{ .arena = arena });
        return slot | value.scratch_bit;
    }
};

/// Re-executing an effectful transition may change its successors or repeat a side effect.
fn needs_retained_trace(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const count = comptime blk: {
        var n: usize = 0;
        for (stdlib.table) |entry| {
            if (entry.info.kind == .impure and entry.info.id != .assert_op and
                entry.info.id != .assert_eq) n += 1;
        }
        break :blk n;
    };
    comptime assert(count > 0);
    var blocked: [count]intern.StrId = @splat(invalid);
    var n_blocked: usize = 0;
    inline for (stdlib.table) |entry| {
        if (entry.info.kind == .impure and entry.info.id != .assert_op and
            entry.info.id != .assert_eq)
        {
            if (env.strings.lookup(entry.name)) |id| {
                blocked[n_blocked] = id;
                n_blocked += 1;
            }
        }
    }
    if (n_blocked == 0) return false;
    const active = blocked[0..n_blocked];
    for (env.store.nodes.items) |node| {
        const name = switch (node) {
            .ident => |n| n.name,
            .apply => |n| n.op_name,
            else => continue,
        };
        assert(name != invalid);
        if (std.mem.indexOfScalar(intern.StrId, active, name) != null) return true;
    }
    return false;
}

/// Keep the original expansion's closures alive when its rejected row will be used by ALIAS.
const ReplayBindings = struct {
    cells: @FieldType(ModelEnv, "cells") = .empty,
    scopes: @FieldType(ModelEnv, "scopes") = .empty,
    lazy_fns: @FieldType(ModelEnv, "lazy_fns") = .empty,

    fn save(self: *ReplayBindings, gpa: std.mem.Allocator, env: *const ModelEnv) BfsError!void {
        assert(env.frozen);
        assert(env.frames.items.len == 0);
        try self.cells.appendSlice(gpa, env.cells.items[env.cells_frozen..]);
        try self.scopes.appendSlice(gpa, env.scopes.items[env.scopes_frozen..]);
        try self.lazy_fns.appendSlice(gpa, env.lazy_fns.items[env.lazy_frozen..]);
    }

    fn restore(self: *const ReplayBindings, env: *ModelEnv) void {
        assert(env.cells.items.len == env.cells_frozen);
        assert(env.scopes.items.len == env.scopes_frozen);
        assert(env.lazy_fns.items.len == env.lazy_frozen);
        env.cells.appendSliceAssumeCapacity(self.cells.items);
        env.scopes.appendSliceAssumeCapacity(self.scopes.items);
        env.lazy_fns.appendSliceAssumeCapacity(self.lazy_fns.items);
    }

    fn deinit(self: *ReplayBindings, gpa: std.mem.Allocator) void {
        assert(self.cells.items.len == 0 or self.cells.items[0].name != invalid);
        assert(self.scopes.items.len == 0 or self.scopes.items[0].root != invalid);
        self.cells.deinit(gpa);
        self.scopes.deinit(gpa);
        self.lazy_fns.deinit(gpa);
    }
};

const Checker = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    n: u32,
    states: std.ArrayList(ValueId),
    parent: std.ArrayList(u32),
    level: std.ArrayList(u32),
    act: std.ArrayList(i32),
    step: std.ArrayList(u32),
    frontier: ?Frontier,
    inits: std.ArrayList(u32),
    fps: FpSet,
    generated: u64,
    init_generated: u64,
    init_distinct: u64,
    depth: u32,
    head: u32,
    outdeg: std.ArrayList(u32),
    outdeg_count: u32,
    outdeg_sum: u64,
    expand_row: std.ArrayList(ValueId),
    record: bool,
    edge_from: std.ArrayList(u32),
    edge_to: std.ArrayList(u32),
    edge_act: std.ArrayList(i32),
    edge_raw_rows: std.ArrayList(ValueId) = .empty,
    perms: std.ArrayList(PermMap),
    rows: std.ArrayList(ValueId),
    acts: std.ArrayList(u32),
    perm_memo: std.AutoHashMapUnmanaged(u64, ValueId) = .empty,
    perm_work: std.ArrayList(ValueId) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    possible_hits: std.ArrayList(u64) = .empty,
    hooks: ?TemporalHooks = null,
    next_live_check: u64 = 2048,

    fn init(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
        record: bool,
        keep_rows: bool,
        hooks: ?TemporalHooks,
    ) BfsError!Checker {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        var possible_hits: std.ArrayList(u64) = .empty;
        errdefer possible_hits.deinit(gpa);
        if (env.possible.items.len > 0) {
            try possible_hits.resize(gpa, env.possible.items.len);
            @memset(possible_hits.items, 0);
        }
        return .{
            .gpa = gpa,
            .env = env,
            .opts = opts,
            .n = env.var_count(),
            .states = .empty,
            .parent = .empty,
            .level = .empty,
            .act = .empty,
            .step = .empty,
            .frontier = if (keep_rows or hooks != null or needs_retained_trace(env)) null else .{},
            .inits = .empty,
            .fps = try FpSet.init_mode(gpa, 1 << 12, record or hooks != null),
            .generated = 0,
            .init_generated = 0,
            .init_distinct = 0,
            .depth = 0,
            .head = 0,
            .outdeg = .empty,
            .outdeg_count = 0,
            .outdeg_sum = 0,
            .expand_row = .empty,
            .record = record,
            .edge_from = .empty,
            .edge_to = .empty,
            .edge_act = .empty,
            .perms = .empty,
            .rows = .empty,
            .acts = .empty,
            .possible_hits = possible_hits,
            .hooks = hooks,
        };
    }

    fn deinit(self: *Checker) void {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        const gpa = self.gpa;
        if (self.frontier) |*front| front.deinit(self.env, gpa);
        inline for (.{
            &self.states,    &self.parent,         &self.level,       &self.act,
            &self.inits,     &self.outdeg,         &self.edge_from,   &self.edge_to,
            &self.edge_act,  &self.edge_raw_rows,  &self.expand_row,  &self.perm_memo,
            &self.perm_work, &self.perm_keys,      &self.perm_values, &self.perm_order,
            &self.perm_best, &self.perm_candidate, &self.step,        &self.possible_hits,
        }) |list| list.deinit(gpa);
        self.rows.deinit(self.env.gpa);
        self.acts.deinit(self.env.gpa);
        for (self.perms.items) |*m| m.deinit(gpa);
        self.perms.deinit(gpa);
        self.fps.deinit(gpa);
    }

    fn metadata_valid(self: *const Checker) bool {
        assert(self.parent.items.len <= no_parent);
        assert(self.level.items.len == self.act.items.len);
        if (self.frontier != null) {
            return self.step.items.len + self.init_distinct == self.parent.items.len;
        }
        return self.level.items.len == self.parent.items.len and
            self.states.items.len == self.parent.items.len * self.n;
    }

    fn count(self: *const Checker) u32 {
        assert(self.metadata_valid());
        assert(self.init_distinct <= self.parent.items.len);
        return @intCast(self.parent.items.len);
    }

    fn row(self: *const Checker, id: u32) []const ValueId {
        assert(id < self.count());
        var values = self.states.items;
        var index = id;
        if (self.frontier) |*front| {
            assert(id < front.end and id >= front.first);
            if (front.level > 1) {
                values = front.curr_rows.items;
                index -= front.first;
            }
        }
        const start = @as(usize, index) * self.n;
        assert(start + self.n <= values.len);
        return values[start .. start + self.n];
    }

    fn sync_stats(self: *Checker, lvl: u32) void {
        assert(self.metadata_valid());
        const total = self.count();
        assert(self.head <= total);
        const st = &self.env.ctx.stats;
        st.level = lvl;
        st.distinct = total;
        st.generated = @intCast(self.generated);
        st.queue = total - self.head;
        st.diameter = self.depth;
    }

    // ---------------------------------------------------------------- symmetry

    fn perm_key(gpa: std.mem.Allocator, m: *const PermMap) error{OutOfMemory}![]u8 {
        assert(m.count() > 0);
        assert(m.count() < invalid);
        var pairs: std.ArrayList(u64) = .empty;
        defer pairs.deinit(gpa);
        try pairs.ensureTotalCapacity(gpa, m.count());
        var it = m.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            const v = e.value_ptr.*;
            assert(k != v);
            pairs.appendAssumeCapacity((@as(u64, k) << 32) | v);
        }
        assert(pairs.items.len == m.count());
        std.mem.sort(u64, pairs.items, {}, std.sort.asc(u64));
        const bytes = try gpa.alloc(u8, pairs.items.len * 8);
        for (pairs.items, 0..) |pair, i| {
            std.mem.writeInt(u64, bytes[i * 8 ..][0..8], pair, .little);
        }
        return bytes;
    }

    fn compose_perm(
        gpa: std.mem.Allocator,
        p: *const PermMap,
        g: *const PermMap,
    ) error{OutOfMemory}!PermMap {
        assert(p.count() > 0);
        assert(g.count() > 0);
        var out: PermMap = .empty;
        errdefer out.deinit(gpa);
        var it_p = p.iterator();
        while (it_p.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            const t = g.get(b) orelse b;
            if (a != t) try out.put(gpa, a, t);
        }
        var it_g = g.iterator();
        while (it_g.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            if (!p.contains(a) and a != b) try out.put(gpa, a, b);
        }
        return out;
    }

    fn load_perm(gpa: std.mem.Allocator, env: *ModelEnv, f: ValueId) value.Error!PermMap {
        assert(f != none);
        if (!env.pool.is_fcn_like(f)) return env.pool.fail_value(
            "A symmetry permutation is not a function: ",
            f,
            "",
        );
        var m: PermMap = .empty;
        errdefer m.deinit(gpa);
        var j: u32 = 0;
        while (j < env.pool.fcn_len(f)) : (j += 1) {
            const from = try env.pool.fcn_dom_at(f, j);
            const to = env.pool.fcn_val_at(f, j);
            if (env.pool.tag(from) != .model_v or env.pool.tag(to) != .model_v) continue;
            const a = env.pool.str_of(from);
            const b = env.pool.str_of(to);
            if (a != b) try m.put(gpa, a, b);
        }
        assert(m.count() <= env.pool.fcn_len(f));
        return m;
    }

    fn add_unique_perm(
        self: *Checker,
        seen: *std.StringHashMapUnmanaged(void),
        m0: PermMap,
    ) error{OutOfMemory}!void {
        var m = m0;
        assert(self.perms.items.len <= sym_group_max);
        if (m.count() == 0 or self.perms.items.len >= sym_group_max) {
            m.deinit(self.gpa);
            return;
        }
        assert(m.count() > 0);
        errdefer m.deinit(self.gpa);
        const key = try perm_key(self.gpa, &m);
        errdefer self.gpa.free(key);
        const gop = try seen.getOrPut(self.gpa, key);
        if (gop.found_existing) {
            self.gpa.free(key);
            m.deinit(self.gpa);
            return;
        }
        errdefer {
            const removed = seen.remove(key);
            assert(removed);
        }
        try self.perms.append(self.gpa, m);
    }

    /// SYMMETRY: closes the generator permutations under composition into the symmetry group.
    fn load_symmetry(self: *Checker) value.Error!void {
        assert(self.metadata_valid());
        const p = self.env.symmetry orelse return;
        const env = self.env;
        const set = try env.eval_value(p, null, null);
        const c = try env.pool.elems(set);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = seen.keyIterator();
            while (it.next()) |kp| self.gpa.free(kp.*);
            seen.deinit(self.gpa);
        }
        var k: u32 = 0;
        while (k < env.pool.elem_count(c)) : (k += 1) {
            const m = try load_perm(self.gpa, env, env.pool.elem_at(c, k));
            try self.add_unique_perm(&seen, m);
        }
        const gen_count = self.perms.items.len;
        var i: usize = 0;
        while (i < self.perms.items.len and self.perms.items.len < sym_group_max) : (i += 1) {
            for (0..gen_count) |j| {
                const comp = try compose_perm(
                    self.gpa,
                    &self.perms.items[i],
                    &self.perms.items[j],
                );
                try self.add_unique_perm(&seen, comp);
                if (self.perms.items.len >= sym_group_max) break;
            }
        }
        assert(self.perms.items.len <= sym_group_max);
    }

    /// Reuse symmetry images of shared subvalues across an expansion.
    fn permute(self: *Checker, root: ValueId, permutation: u32) value.Error!ValueId {
        assert(root != none);
        assert(permutation < self.perms.items.len);
        if (try self.permuted(root, permutation)) |id| return id;
        assert(self.perm_work.items.len == 0);
        try self.perm_work.append(self.gpa, root);
        defer self.perm_work.clearRetainingCapacity();
        while (self.perm_work.getLastOrNull()) |id| {
            if (try self.permuted(id, permutation) != null) {
                _ = self.perm_work.pop();
                continue;
            }
            const src = if (self.env.pool.is_fcn_like(id)) id else try self.env.pool.elems(id);
            if (try self.permute_push_children(src, permutation)) continue;
            const image = try self.permute_build(src, permutation);
            const key = (@as(u64, permutation) << 32) | id;
            try self.perm_memo.put(self.gpa, key, image);
            _ = self.perm_work.pop();
        }
        return (try self.permuted(root, permutation)).?;
    }

    fn permuted(self: *Checker, id: ValueId, permutation: u32) value.Error!?ValueId {
        assert(id != none);
        assert(permutation < self.perms.items.len);
        const pool = &self.env.pool;
        return switch (pool.tag(id)) {
            .bool_v, .int_v, .str_v, .interval => id,
            .model_v => if (self.perms.items[permutation].get(pool.str_of(id))) |to|
                try pool.mk_model(to)
            else
                id,
            else => self.perm_memo.get((@as(u64, permutation) << 32) | id),
        };
    }

    fn permute_push_children(
        self: *Checker,
        src: ValueId,
        permutation: u32,
    ) value.Error!bool {
        const pool = &self.env.pool;
        const entry = pool.get(src);
        assert(entry.tag == .set_enum or pool.is_fcn_like(src));
        const kids = StoredValue.kid_count(entry);
        const first = if (entry.tag == .record) entry.n else 0;
        assert(first <= kids);
        const before = self.perm_work.items.len;
        for (first..kids) |k| {
            const child = pool.kid(src, @intCast(k));
            const tag = pool.tag(child);
            switch (tag) {
                .bool_v, .int_v, .str_v, .interval, .model_v => continue,
                else => {},
            }
            if (try self.permuted(child, permutation) == null) {
                try self.perm_work.append(self.gpa, child);
            }
        }
        return self.perm_work.items.len != before;
    }

    fn permute_build(self: *Checker, src: ValueId, permutation: u32) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        assert(permutation < self.perms.items.len);
        var unchanged = true;
        try self.perm_values.resize(self.gpa, e.n);
        const values = self.perm_values.items;
        const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        for (values, 0..) |*item, k| {
            const orig = pool.kid(src, start + @as(u32, @intCast(k)));
            item.* = (try self.permuted(orig, permutation)).?;
            unchanged = unchanged and item.* == orig;
        }
        if (e.tag == .fcn) return self.permute_build_fcn(src, permutation, unchanged);
        if (unchanged) return src;
        return switch (e.tag) {
            .tuple => pool.mk_tuple(values),
            .set_enum => pool.mk_set(values),
            .record => blk: {
                try self.perm_keys.resize(self.gpa, e.n);
                for (self.perm_keys.items, 0..) |*key, k| key.* = pool.kid(src, @intCast(k));
                break :blk pool.mk_record_sorted(.scratch, self.perm_keys.items, values);
            },
            else => unreachable,
        };
    }

    fn permute_build_fcn(
        self: *Checker,
        src: ValueId,
        permutation: u32,
        same_values: bool,
    ) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .fcn);
        assert(e.n == self.perm_values.items.len);
        try self.perm_keys.resize(self.gpa, e.n);
        var same_keys = true;
        for (self.perm_keys.items, 0..) |*key, k| {
            const orig = pool.kid(src, @intCast(k));
            key.* = (try self.permuted(orig, permutation)).?;
            same_keys = same_keys and key.* == orig;
        }
        if (same_keys and same_values) return src;
        if (same_keys) {
            return pool.mk_fcn_sorted(.scratch, self.perm_keys.items, self.perm_values.items);
        }
        return pool.mk_fcn_pairs(self.perm_keys.items, self.perm_values.items);
    }

    fn weight(self: *const Checker, v: ValueId) u64 {
        assert(self.metadata_valid());
        const p = &self.env.pool;
        assert(v != none);
        return switch (p.tag(v)) {
            .tuple, .record, .fcn => p.fcn_len(v),
            .set_enum => p.elem_count(v),
            .bool_v, .int_v, .str_v, .model_v => 0,
            else => std.math.maxInt(u64),
        };
    }

    /// The smallest image of the state under the symmetry permutations (TLC compares variables
    /// cheapest first when there is no VIEW).
    fn canonical(self: *Checker, base: []const ValueId) value.Error![]const ValueId {
        assert(base.len == self.n);
        assert(self.perms.items.len > 0);
        try self.perm_best.resize(self.gpa, base.len);
        @memcpy(self.perm_best.items, base);
        try self.perm_candidate.resize(self.gpa, base.len);
        try self.perm_order.resize(self.gpa, base.len);
        for (self.perm_order.items, 0..) |*i, k| i.* = @intCast(k);
        if (self.env.view == null) self.canonical_order(base);
        for (0..self.perms.items.len) |i| {
            for (base, self.perm_candidate.items) |v, *slot| {
                slot.* = try self.permute(v, @intCast(i));
            }
            if (try self.lex_less(self.perm_candidate.items, self.perm_best.items)) {
                std.mem.swap(std.ArrayList(ValueId), &self.perm_best, &self.perm_candidate);
            }
        }
        return self.perm_best.items;
    }

    fn canonical_order(self: *Checker, base: []const ValueId) void {
        const order = self.perm_order.items;
        assert(order.len == base.len);
        assert(self.env.view == null);
        var i: usize = 1;
        while (i < order.len) : (i += 1) {
            const slot = order[i];
            const cost = self.weight(base[slot]);
            var j = i;
            while (j > 0 and self.weight(base[order[j - 1]]) > cost) : (j -= 1) {
                order[j] = order[j - 1];
            }
            order[j] = slot;
        }
    }

    fn lex_less(self: *Checker, a: []const ValueId, b: []const ValueId) value.Error!bool {
        assert(a.len == b.len);
        assert(self.perm_order.items.len == a.len);
        for (self.perm_order.items) |i| {
            if (a[i] == b[i] and self.env.pool.get(a[i]).deep) continue;
            const order = try self.env.pool.value_cmp(a[i], b[i]);
            if (order != .eq) return order == .lt;
        }
        return false;
    }

    /// The fingerprint of a state: VIEW and SYMMETRY applied, then a sum of one term per variable.
    fn fingerprint(self: *Checker, r: []const ValueId) value.Error!u64 {
        assert(r.len <= std.math.maxInt(u32));
        const input = if (self.perms.items.len > 0) try self.canonical(r) else r;
        var sum: u64 = 0;
        if (self.env.view) |v| {
            const vv = try self.env.eval_value(v, input, null);
            sum = var_term(0, try fingerprint_value(&self.env.pool, vv));
        } else {
            for (input, 0..) |x, i| sum +%= var_term(
                @intCast(i),
                try fingerprint_value(&self.env.pool, x),
            );
        }
        assert(input.len == self.n);
        return mix64(sum ^ 0x243F_6A88_85A3_08D3);
    }

    fn fingerprint_value(pool: *value.ValuePool, id: ValueId) value.Error!u64 {
        assert(id != none);
        const which = id >> 31;
        const slot = id & ~value.scratch_bit;
        const arena = &pool.arenas[which];
        assert(slot < arena.fps.items.len);
        const fp = arena.fps.items[slot];
        return if (fp != 0) fp else try pool.value_fp(id);
    }

    // ---------------------------------------------------------------- predicates

    fn all_hold(
        self: *Checker,
        preds: []const Pred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds) |p| {
            if (!try self.env.eval_pred(p, cur, nxt)) return false;
        }
        return true;
    }

    /// The first violated predicate (index), or null.
    fn first_false(
        self: *Checker,
        preds: []const Pred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds, 0..) |p, k| {
            which.* = k;
            if (!try self.env.eval_pred(p, cur, nxt)) return true;
        }
        return false;
    }

    fn store_state(
        self: *Checker,
        r: []const ValueId,
        parent: u32,
        lvl: u32,
        act: i32,
        ordinal: u32,
    ) value.Error!u32 {
        const id = self.count();
        assert(r.len == self.n);
        assert(parent == no_parent or parent < id);
        try self.parent.ensureUnusedCapacity(self.gpa, 1);
        if (self.frontier) |*front| {
            if (parent == no_parent) {
                try self.store_permanent_row(r);
                self.init_distinct += 1;
            } else {
                try self.step.ensureUnusedCapacity(self.gpa, 1);
                try front.store_row(self.env, self.gpa, r);
                self.step.appendAssumeCapacity(ordinal);
            }
        } else {
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            try self.store_permanent_row(r);
            self.level.appendAssumeCapacity(lvl);
            self.act.appendAssumeCapacity(act);
            if (parent == no_parent) self.init_distinct += 1;
        }
        self.parent.appendAssumeCapacity(parent);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn store_permanent_row(self: *Checker, r: []const ValueId) value.Error!void {
        assert(r.len == self.n);
        const before = self.states.items.len;
        assert(before % @max(self.n, 1) == 0);
        errdefer self.states.shrinkRetainingCapacity(before);
        try self.states.ensureUnusedCapacity(self.gpa, r.len);
        const allow_lazy = self.env.view != null;
        for (r) |v| {
            const p = if (allow_lazy)
                try self.env.pool.promote_keep_lazy(v)
            else
                try self.env.pool.promote(v);
            self.states.appendAssumeCapacity(p);
        }
        if (allow_lazy and self.env.lazy_fns.items.len > self.env.lazy_frozen) {
            try self.env.end_persistent();
        }
    }

    // ---------------------------------------------------------------- the search

    fn run(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.head == 0);
        if (try self.assumptions()) |f| return f;
        if (self.env.possible.items.len > 0) try self.publish_possible();
        self.load_symmetry() catch |err| return self.spec_eval_failure(
            err,
            "Evaluating the symmetry set failed.\n",
            no_parent,
            null,
            -1,
        );
        if (try self.initial()) |f| return f;
        if (self.env.init_preds.items.len == 0) return self.finish_ok();
        if (self.env.actions.items.len == 0) {
            return .{
                .status = .runtime_error,
                .eval_code = types.eval_code_spec,
                .message = try self.gpa.dupe(
                    u8,
                    "No next state actions defined to generate successor states from.",
                ),
            };
        }
        if (self.frontier) |*front| front.end = self.count();
        const deadlock = self.opts.check_deadlock and self.env.check_deadlock and
            !self.opts.continue_on_error;
        while (self.head < self.count()) {
            if (self.env.ctx.stop_requested) break;
            const sid = self.head;
            self.head += 1;
            const lvl = if (self.frontier) |*front| front.level else self.level.items[sid];
            self.sync_stats(lvl);
            if (try self.expand(sid, lvl)) |f| return f;
            if (self.acts.items.len == 0 and deadlock) {
                return .{
                    .status = .deadlock,
                    .message = try self.gpa.dupe(u8, "Deadlock reached."),
                    .trace_to = sid,
                };
            }
            self.perm_memo.clearRetainingCapacity();
            if (self.frontier) |*front| {
                front.reset_expansion(self.env);
                if (self.head == front.end) try front.advance(self.env, self.gpa, self.count());
            } else {
                self.env.reset_scratch();
            }
            if (try self.maybe_periodic_live()) |f| return f;
        }
        self.sync_stats(self.depth);
        return self.finish_ok();
    }

    fn maybe_periodic_live(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const h = self.hooks orelse return null;
        const cb = h.periodic_live_fn orelse return null;
        if (self.count() < self.next_live_check) return null;
        self.next_live_check = @max(self.next_live_check * 4, @as(u64, self.count()) * 2);
        var graph = types.CsrGraph.init_empty();
        defer graph.deinit(self.gpa);
        try self.build_graph(&graph);
        var res: types.CheckResult = .{
            .status = .ok,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = self.count() - @min(self.head, self.count()),
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
        };
        errdefer res.deinit(self.gpa);
        if (try cb(h.ctx, &graph, self.states.items, &res)) {
            return .{ .status = res.status, .periodic_result = res };
        }
        res.deinit(self.gpa);
        return null;
    }

    fn finish_ok(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        if (self.env.possible.items.len > 0) try self.publish_possible();
        if (self.env.live_props.items.len == 0) {
            if (try self.check_postconditions()) |f| return f;
        }
        for (self.env.possible.items, self.possible_hits.items) |p, hits| {
            if (hits > 0) continue;
            const msg = try std.fmt.allocPrint(
                self.gpa,
                "The _POSSIBLE predicate {s} was never satisfied.",
                .{self.env.name_text(p.name)},
            );
            return .{ .status = .assumption, .message = msg };
        }
        return .{ .status = .ok };
    }

    fn publish_possible(self: *Checker) BfsError!void {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        assert(self.env.possible.items.len > 0);
        const env = self.env;
        const p = &env.pool;
        var names: std.ArrayList(intern.StrId) = .empty;
        defer names.deinit(self.gpa);
        var vals: std.ArrayList(ValueId) = .empty;
        defer vals.deinit(self.gpa);
        for (env.possible.items, self.possible_hits.items) |pred, hits| {
            try names.append(self.gpa, pred.name);
            const iv = p.mk_int(@intCast(@min(hits, std.math.maxInt(i64)))) catch {
                return error.OutOfMemory;
            };
            try vals.append(self.gpa, iv);
        }
        const rec = p.mk_record(names.items, vals.items) catch return error.OutOfMemory;
        const kept = p.promote(rec) catch return error.OutOfMemory;
        const key = p.mk_str_text("s:_possible") catch return error.OutOfMemory;
        const kept_key = p.promote(key) catch return error.OutOfMemory;
        const ctx = &env.ctx;
        for (ctx.reg_keys.items, 0..) |rk, i| {
            if (rk == kept_key) {
                ctx.reg_vals.items[i] = kept;
                return;
            }
        }
        try ctx.reg_keys.append(ctx.gpa, kept_key);
        try ctx.reg_vals.append(ctx.gpa, kept);
    }

    fn check_postconditions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const env = self.env;
        for (env.postconditions.items) |p| {
            const ok = env.eval_pred(p, null, null) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const status: types.CheckStatus = if (env.ctx.assert_failed)
                    .assertion
                else
                    .assumption;
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Evaluating postcondition {s} failed.\n{s}",
                    .{ env.name_text(p.name), env.error_text() },
                );
                return .{ .status = status, .message = msg };
            };
            if (!ok) {
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Postcondition {s} is false.",
                    .{env.name_text(p.name)},
                );
                return .{ .status = .assumption, .message = msg };
            }
        }
        return null;
    }

    fn check_possible(
        self: *Checker,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        sid: u32,
        ai: i32,
    ) BfsError!?Failure {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        const env = self.env;
        if (env.possible.items.len == 0) return null;
        for (env.possible.items, env.possible_is_action.items, 0..) |p, is_act, i| {
            if (is_act and nxt == null) continue;
            const ok = if (is_act)
                env.eval_pred(p, cur, nxt)
            else
                env.eval_pred(p, nxt orelse cur, null);
            const hit = ok catch |err| {
                const target = nxt orelse cur;
                return try self.spec_eval_failure(err, "", sid, target, ai);
            };
            if (hit) self.possible_hits.items[i] += 1;
        }
        return null;
    }

    fn assumptions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const r = self.env.check_assumptions() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        const fa = r orelse return null;
        var at: std.ArrayList(u8) = .empty;
        defer at.deinit(self.gpa);
        try self.location_text(fa.node, &at);
        if (fa.errored) {
            const prefix = try std.fmt.allocPrint(
                self.gpa,
                "Evaluating assumption {s} failed.\n",
                .{at.items},
            );
            defer self.gpa.free(prefix);
            var f = try self.eval_failure(error.EvalFailed, prefix, no_parent, null, -1);
            if (f.status == .runtime_error) f.status = .assumption;
            return f;
        }
        assert(!fa.errored);
        const msg = try std.fmt.allocPrint(self.gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }

    fn spec_eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        var f = try self.eval_failure(err, prefix, trace_to, extra, extra_act);
        if (f.status == .runtime_error) {
            const txt = self.env.error_text();
            const keep_255 = std.mem.startsWith(u8, txt, "Stack overflow") or
                std.mem.startsWith(u8, txt, "Attempted to compare the differently-typed model ") or
                std.mem.startsWith(u8, txt, "current state is not a legal state");
            if (!keep_255) {
                f.eval_code = types.eval_code_spec;
            }
        }
        return f;
    }

    /// A failure for an evaluation error (TLC's Assert reports as an assertion failure).
    fn eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const env = self.env;
        var msg: std.ArrayList(u8) = .empty;
        errdefer msg.deinit(self.gpa);
        try msg.appendSlice(self.gpa, prefix);
        try msg.appendSlice(self.gpa, env.error_text());
        if (env.err_node != intern.invalid_id) {
            try msg.appendSlice(self.gpa, "\n(evaluating the expression at ");
            try self.location_text(env.err_node, &msg);
            try msg.append(self.gpa, ')');
        }
        const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .runtime_error;
        assert(msg.items.len >= prefix.len);
        return .{
            .status = status,
            .message = try msg.toOwnedSlice(self.gpa),
            .trace_to = trace_to,
            .extra_row = extra,
            .extra_act = extra_act,
        };
    }

    /// TLC's EC 2111 for an invariant whose evaluation failed on state `at.t`: exit 76, or 75
    /// (with the nested expressions) when the state is outside the model.
    fn invariant_failure(
        self: *Checker,
        err: value.Error,
        p: Pred,
        at: Succ,
        in_model: bool,
    ) BfsError!Failure {
        assert(p.node != invalid);
        assert(at.t.len == self.n);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const prefix = try std.fmt.allocPrint(
            self.gpa,
            "Evaluating invariant {s} failed.\n",
            .{self.env.name_text(p.name)},
        );
        defer self.gpa.free(prefix);
        var f = try self.eval_failure(err, prefix, at.sid, at.t, at.ai);
        if (f.status != .runtime_error) return f;
        f.eval_code = types.eval_code_invariant;
        const is_fp_cmp = std.mem.startsWith(u8, self.env.error_text(), "Attempted to compare ");
        f.eval_nested = !in_model or is_fp_cmp;
        // A successor in the model was stored but is not on the queue yet.
        f.queue_adjust = @intFromBool(in_model and at.ai >= 0);
        return f;
    }

    fn initial(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        self.rows.clearRetainingCapacity();
        self.env.eval_init(&self.rows) catch |err| return try self.spec_eval_failure(
            err,
            "",
            no_parent,
            null,
            -1,
        );
        const n = self.n;
        assert(self.rows.items.len % @max(n, 1) == 0);
        const total = if (n == 0) 0 else self.rows.items.len / n;
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.init_generated += 1;
            if (self.depth == 0) self.depth = 1;
            self.sync_stats(1);
            if (try self.initial_one(r)) |f| return f;
        }
        self.perm_memo.clearRetainingCapacity();
        self.env.reset_scratch();
        return null;
    }

    fn initial_one(self: *Checker, r: []const ValueId) BfsError!?Failure {
        assert(r.len <= std.math.maxInt(u32));
        assert(self.metadata_valid());
        const env = self.env;
        var unseen = true;
        var id: u32 = no_parent;
        const in_model = self.all_hold(
            env.constraints.items,
            r,
            null,
        ) catch |err| return try self.spec_eval_failure(err, "", no_parent, r, -1);
        if (in_model) {
            const fp = self.fingerprint(r) catch |err| return try self.spec_eval_failure(
                err,
                "",
                no_parent,
                r,
                -1,
            );
            if (try self.fps.put(self.gpa, fp, self.count())) |existing| {
                unseen = false;
                id = existing;
            } else {
                id = self.store_state(r, no_parent, 1, -1, 0) catch |err| {
                    return try self.spec_eval_failure(err, "", no_parent, r, -1);
                };
                if (self.record) try self.inits.append(self.gpa, id);
            }
            if (try self.check_possible(r, null, no_parent, -1)) |f| return f;
        }
        if (!unseen) return null;
        self.sync_stats(1);
        var which: usize = 0;
        const bad = self.first_false(env.invariants.items, r, null, &which) catch |err| {
            const p = env.invariants.items[which];
            const at: Succ = .{ .sid = no_parent, .lvl = 1, .s = r, .t = r, .ai = -1 };
            return try self.invariant_failure(err, p, at, true);
        };
        if (bad and !self.opts.continue_on_error) {
            var f = try self.violation(.invariant, env.invariants.items[which], id, r, -1, 0);
            f.initial_violation = true;
            return f;
        }
        const bad_p = self.first_false(env.implied_inits.items, r, null, &which) catch |err| {
            return try self.spec_eval_failure(
                err,
                "Evaluating a property failed.\n",
                no_parent,
                r,
                -1,
            );
        };
        if (bad_p and !self.opts.continue_on_error) {
            var f = try self.violation(.property, env.implied_inits.items[which], id, r, -1, 0);
            f.initial_violation = true;
            return f;
        }
        if (self.hooks) |h| {
            if (h.on_init_fn) |cb| {
                if (try cb(h.ctx, id, r, self.states.items, self.n)) |hit| {
                    return try self.temporal_hit_failure(hit, r, -1, true);
                }
            }
        }
        return null;
    }

    fn temporal_hit_failure(
        self: *Checker,
        hit: TemporalHit,
        extra_row: []const ValueId,
        extra_act: i32,
        is_init: bool,
    ) BfsError!Failure {
        assert(extra_row.len == self.n);
        switch (hit) {
            .eval_error => |msg| return .{
                .status = .runtime_error,
                .message = msg,
                .eval_code = types.eval_code_spec,
            },
            .violated => |v| {
                defer self.gpa.free(v.states);
                defer self.gpa.free(v.actions);
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(self.gpa);
                for (v.states, v.actions, 0..) |st, act, i| {
                    const cur = if (st == no_parent) extra_row else self.row(st);
                    const nxt: ?[]const ValueId = if (i + 1 < v.states.len) blk: {
                        const ns = v.states[i + 1];
                        break :blk if (ns == no_parent) extra_row else self.row(ns);
                    } else null;
                    const step_act = if (st == no_parent) extra_act else act;
                    try self.trace_state(&out, i + 1, step_act, cur, nxt);
                }
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Temporal property {s} was violated.",
                    .{v.prop_name},
                );
                errdefer self.gpa.free(msg);
                const trace = try out.toOwnedSlice(self.gpa);
                return .{
                    .status = .invariant,
                    .name = v.prop_name,
                    .message = msg,
                    .initial_violation = is_init and v.states.len == 1,
                    .safety_temporal = true,
                    .custom_trace = trace,
                };
            },
        }
    }

    fn violation(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        id: u32,
        r: []const ValueId,
        act: i32,
        adjust: u64,
    ) BfsError!Failure {
        assert(p.node != invalid);
        const name = try self.gpa.dupe(u8, self.env.name_text(p.name));
        errdefer self.gpa.free(name);
        const what: []const u8 = switch (status) {
            .invariant => "Invariant",
            .action_property => "Action property",
            else => "Property",
        };
        const msg = try std.fmt.allocPrint(self.gpa, "{s} {s} is violated.", .{ what, name });
        assert(msg.len > 0);
        if (id != no_parent) return .{
            .status = status,
            .name = name,
            .message = msg,
            .trace_to = id,
            .queue_adjust = adjust,
        };
        return .{
            .status = status,
            .name = name,
            .message = msg,
            .extra_row = r,
            .extra_act = act,
            .queue_adjust = adjust,
        };
    }

    /// Generates and checks the successors of state `sid` (at level `lvl`).
    fn expand(self: *Checker, sid: u32, lvl: u32) BfsError!?Failure {
        assert(sid < self.count());
        const n = self.n;
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        var cur = self.row(sid);
        if (self.frontier == null) {
            try self.expand_row.resize(self.gpa, n);
            @memcpy(self.expand_row.items, cur);
            cur = self.expand_row.items;
        }
        self.env.eval_next(
            cur,
            &self.rows,
            &self.acts,
        ) catch |err| return try self.spec_eval_failure(err, "", sid, null, -1);
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            const step: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor(step, @intCast(k), &fresh)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    /// One generated successor `t` (by action `ai`) of state `sid` (`s`, at level `lvl`).
    const Succ = struct {
        sid: u32,
        lvl: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    };

    fn successor(
        self: *Checker,
        x: Succ,
        ordinal: u32,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(x.lvl >= 1);
        const env = self.env;
        self.sync_stats(x.lvl + 1);
        var in_model = self.all_hold(env.constraints.items, x.t, null) catch |err| {
            return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
        };
        self.sync_stats(x.lvl);
        if (in_model) in_model = self.all_hold(env.action_constraints.items, x.s, x.t) catch |err| {
            return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
        };
        self.sync_stats(x.lvl + 1);
        var unseen = true;
        var id: u32 = no_parent;
        if (in_model) {
            const fp = self.fingerprint(x.t) catch |err| return try self.spec_eval_failure(
                err,
                "",
                x.sid,
                x.t,
                x.ai,
            );
            if (try self.fps.put(self.gpa, fp, self.count())) |existing| {
                unseen = false;
                id = existing;
            } else {
                id = self.store_state(x.t, x.sid, x.lvl + 1, x.ai, ordinal) catch |err| {
                    return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
                };
                fresh.* += 1;
            }
            if (self.record) try self.add_edge(x.sid, id, x.ai, x.t);
            self.sync_stats(x.lvl + 1);
            if (try self.check_possible(x.s, x.t, x.sid, x.ai)) |f| return f;
        }
        return self.successor_checks(x, id, in_model, unseen);
    }

    /// Invariants on a successor not seen before (also outside the constraint), then the
    /// action properties on the step, then on-the-fly safety temporal monitors.
    fn successor_checks(
        self: *Checker,
        x: Succ,
        id: u32,
        in_model: bool,
        unseen: bool,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        const env = self.env;
        var which: usize = 0;
        if (unseen) {
            self.sync_stats(x.lvl + 1);
            const bad = self.first_false(env.invariants.items, x.t, null, &which) catch |err| {
                const p = env.invariants.items[which];
                return try self.invariant_failure(err, p, x, in_model);
            };
            const inv = env.invariants.items;
            if (bad and !self.opts.continue_on_error) return try self.violation_at(
                .invariant,
                inv[which],
                x.sid,
                id,
                x.t,
                x.ai,
                in_model,
            );
        }
        self.sync_stats(x.lvl);
        const bad = self.first_false(env.implied_actions.items, x.s, x.t, &which) catch |err| {
            const what = "Evaluating an action property failed.\n";
            return try self.spec_eval_failure(err, what, x.sid, x.t, x.ai);
        };
        if (bad and !self.opts.continue_on_error) {
            const p = env.implied_actions.items[which];
            return try self.violation_at(
                .action_property,
                p,
                x.sid,
                id,
                x.t,
                x.ai,
                in_model and unseen,
            );
        }
        if (self.hooks) |h| {
            if (h.on_step_fn) |cb| {
                if (try cb(h.ctx, x.sid, id, x.t, x.ai, self.states.items, self.n)) |hit| {
                    if (!self.opts.continue_on_error) {
                        return try self.temporal_hit_failure(hit, x.t, x.ai, false);
                    }
                    switch (hit) {
                        .violated => |v| {
                            self.gpa.free(v.prop_name);
                            self.gpa.free(v.states);
                            self.gpa.free(v.actions);
                        },
                        .eval_error => |m| self.gpa.free(m),
                    }
                }
            }
        }
        return null;
    }

    /// A violation found on successor `t` of `sid`: the trace ends with `t`.
    fn violation_at(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        sid: u32,
        id: u32,
        t: []const ValueId,
        ai: i32,
        adjust: bool,
    ) BfsError!Failure {
        var f = try self.violation(status, p, no_parent, t, ai, @intFromBool(adjust));
        f.trace_to = sid;
        f.extra_row = t;
        f.extra_act = ai;
        assert(f.extra_row != null);
        assert(id == no_parent or id < self.count());
        return f;
    }

    fn add_edge(self: *Checker, from: u32, to: u32, ai: i32, raw_t: []const ValueId) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        try self.edge_from.append(self.gpa, from);
        try self.edge_to.append(self.gpa, to);
        try self.edge_act.append(self.gpa, ai);
        if (self.perms.items.len > 0) {
            assert(raw_t.len == self.n);
            const allow_lazy = self.env.view != null;
            for (raw_t) |v| {
                const kept = (if (allow_lazy)
                    self.env.pool.promote_keep_lazy(v)
                else
                    self.env.pool.promote(v)) catch return error.OutOfMemory;
                try self.edge_raw_rows.append(self.gpa, kept);
            }
        }
    }

    // ---------------------------------------------------------------- results

    fn record_outdegree(self: *Checker, fresh: u32) BfsError!void {
        assert(self.outdeg_count < self.head);
        assert(fresh <= self.count());
        if (fresh >= self.outdeg.items.len) {
            const old = self.outdeg.items.len;
            try self.outdeg.resize(self.gpa, @as(usize, fresh) + 1);
            @memset(self.outdeg.items[old..], 0);
        }
        self.outdeg.items[fresh] += 1;
        self.outdeg_count += 1;
        self.outdeg_sum += fresh;
    }

    fn outdegree(self: *const Checker) types.OutdegreeStats {
        assert(self.outdeg_count <= self.head);
        if (self.outdeg_count == 0) return .{};
        const counts = self.outdeg.items;
        assert(counts[counts.len - 1] > 0);
        const expanded: u64 = self.outdeg_count;
        const rank = (expanded * 95 + 99) / 100;
        var min: ?u32 = null;
        var scanned: u64 = 0;
        for (counts, 0..) |frequency, degree| {
            if (frequency == 0) continue;
            if (min == null) min = @intCast(degree);
            scanned += frequency;
            if (scanned >= rank) return .{
                .min = min.?,
                .avg = @intCast((self.outdeg_sum * 2 + expanded) / (2 * expanded)),
                .p95 = @intCast(degree),
                .max = @intCast(counts.len - 1),
            };
        }
        unreachable;
    }

    fn result(self: *Checker, f: Failure) BfsError!types.CheckResult {
        assert(self.metadata_valid());
        if (f.periodic_result) |pr| return pr;
        const queue: u64 = self.count() - @min(self.head, self.count());
        var r: types.CheckResult = .{
            .status = f.status,
            .violated_name = f.name,
            .message = f.message,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = queue -| f.queue_adjust,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
            .eval_code = f.eval_code,
            .eval_nested = f.eval_nested,
            .initial_violation = f.initial_violation,
            .safety_temporal = f.safety_temporal,
            .trace_text = f.custom_trace,
        };
        errdefer r.deinit(self.gpa);
        if (r.trace_text == null and (f.trace_to != no_parent or f.extra_row != null)) {
            r.trace_text = try self.trace_text(f);
        }
        assert(r.distinct == self.count());
        return r;
    }

    fn trace_text(self: *Checker, f: Failure) BfsError![]const u8 {
        assert(self.metadata_valid());
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(self.gpa);
        var i = f.trace_to;
        while (i != no_parent) : (i = self.parent.items[i]) try ids.append(self.gpa, i);
        std.mem.reverse(u32, ids.items);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        const total = ids.items.len + @intFromBool(f.extra_row != null);
        assert(ids.items.len <= self.depth);
        if (self.frontier != null and ids.items.len > 0) {
            try self.trace_replay(&out, ids.items, f.extra_row);
        } else {
            for (ids.items, 0..) |sid, k| {
                const next_row: ?[]const ValueId = if (k + 1 < ids.items.len)
                    self.row(ids.items[k + 1])
                else
                    f.extra_row;
                try self.trace_state(&out, k + 1, self.act.items[sid], self.row(sid), next_row);
            }
        }
        if (f.extra_row) |t| try self.trace_state(&out, total, f.extra_act, t, null);
        assert(total >= 1);
        return out.toOwnedSlice(self.gpa);
    }

    fn trace_replay(
        self: *Checker,
        out: *std.ArrayList(u8),
        ids: []const u32,
        extra: ?[]const ValueId,
    ) BfsError!void {
        assert(ids[0] < self.init_distinct);
        assert(self.frontier != null);
        const env = self.env;
        const start = @as(usize, ids[0]) * self.n;
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        const total_vals = std.math.mul(usize, ids.len, self.n) catch return error.OutOfMemory;
        try path.ensureTotalCapacity(self.gpa, total_vals);
        path.appendSliceAssumeCapacity(self.states.items[start..][0..self.n]);
        var actions: std.ArrayList(i32) = .empty;
        defer actions.deinit(self.gpa);
        try actions.ensureTotalCapacity(self.gpa, ids.len);
        actions.appendAssumeCapacity(-1);
        // Keep the original expansion alive for a failing successor outside the stored path.
        var bindings: ReplayBindings = .{};
        defer bindings.deinit(self.gpa);
        if (env.alias != null and extra != null) try bindings.save(self.gpa, env);
        var replay_arena: ValueArena = .{};
        std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
        {
            defer {
                env.reset_scratch();
                std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
                bindings.restore(env);
                Frontier.release_arena(&replay_arena, env.gpa);
            }
            env.reset_scratch();
            try self.trace_replay_steps(ids, &path, &actions);
        }
        for (actions.items, 0..) |action, k| {
            const cur = path.items[k * self.n ..][0..self.n];
            const next = if (k + 1 < ids.len) path.items[(k + 1) * self.n ..][0..self.n] else extra;
            try self.trace_state(out, k + 1, action, cur, next);
        }
    }

    fn trace_replay_steps(
        self: *Checker,
        ids: []const u32,
        path: *std.ArrayList(ValueId),
        actions: *std.ArrayList(i32),
    ) BfsError!void {
        assert(ids.len > 0);
        assert(path.items.len == self.n);
        const env = self.env;
        var rows: std.ArrayList(ValueId) = .empty;
        var acts: std.ArrayList(u32) = .empty;
        defer rows.deinit(env.gpa);
        defer acts.deinit(env.gpa);
        for (ids[1..], 0..) |sid, k| {
            const cur = path.items[k * self.n ..][0..self.n];
            rows.clearRetainingCapacity();
            acts.clearRetainingCapacity();
            env.eval_next(cur, &rows, &acts) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => @panic("Next failed while replaying a counterexample"),
            };
            const ordinal = self.step.items[@intCast(sid - self.init_distinct)];
            if (ordinal >= acts.items.len) @panic("Missing successor while replaying a trace");
            const next = rows.items[@as(usize, ordinal) * self.n ..][0..self.n];
            for (next) |v| path.appendAssumeCapacity(env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => @panic("Could not store a replayed counterexample state"),
            });
            actions.appendAssumeCapacity(@intCast(acts.items[ordinal]));
            env.reset_scratch();
        }
    }

    fn trace_state(
        self: *Checker,
        out: *std.ArrayList(u8),
        num: usize,
        act: i32,
        r: []const ValueId,
        nxt: ?[]const ValueId,
    ) BfsError!void {
        assert(num >= 1);
        assert(r.len == self.n);
        const env = self.env;
        if (num > 1) try out.append(self.gpa, '\n');
        try out.print(self.gpa, "State {d}: ", .{num});
        if (act < 0) {
            try out.appendSlice(self.gpa, "<Initial predicate>\n");
        } else {
            const a = env.actions.items[@intCast(act)];
            try out.print(self.gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
            try self.location_text(a.node, out);
            try out.appendSlice(self.gpa, ">\n");
        }
        if (env.alias) |al| {
            if (self.alias_text(out, al, r, nxt)) {
                return;
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
        }
        for (env.vars.items, 0..) |v, k| {
            if (self.n > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(v)});
            try self.format_trace_value(r[k], out);
            try out.append(self.gpa, '\n');
        }
        assert(out.items.len > 0);
    }

    fn location_text(self: *Checker, node: ast.NodeId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(env.frozen);
        assert(env.store.locs.items.len == env.store.nodes.items.len);
        if (node == invalid or node >= env.store.locs.items.len) return;
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.loc_text(node, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.loc_text(node, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    fn format_trace_value(self: *Checker, id: ValueId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(id != none);
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.pool.format_value(id, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.pool.format_value(id, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    /// With an ALIAS, a trace state prints the fields of the alias record instead.
    fn alias_text(
        self: *Checker,
        out: *std.ArrayList(u8),
        al: Pred,
        r: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!void {
        assert(r.len == self.n);
        const env = self.env;
        const rec = try env.eval_value(al, r, nxt orelse r);
        const p = &env.pool;
        if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
        var k: u32 = 0;
        while (k < p.fcn_len(rec)) : (k += 1) {
            if (p.fcn_len(rec) > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
            try self.format_trace_value(p.fcn_val_at(rec, k), out);
            try out.append(self.gpa, '\n');
        }
        assert(k == p.fcn_len(rec));
    }

    fn build_graph(self: *Checker, g: *types.CsrGraph) BfsError!void {
        assert(self.record);
        assert(self.frontier == null);
        const n = self.count();
        if (n == 0) {
            g.* = types.CsrGraph.init_empty();
            return;
        }
        const e: u32 = @intCast(self.edge_to.items.len);
        const init_indices = try self.gpa.dupe(u32, self.inits.items);
        errdefer self.gpa.free(init_indices);
        const offsets = try self.gpa.alloc(u32, n + 1);
        errdefer self.gpa.free(offsets);
        const edges = try self.gpa.dupe(u32, self.edge_to.items);
        errdefer self.gpa.free(edges);
        const edge_acts = try self.gpa.dupe(i32, self.edge_act.items);
        errdefer self.gpa.free(edge_acts);
        const parent = try self.gpa.dupe(u32, self.parent.items);
        errdefer self.gpa.free(parent);
        const level = try self.gpa.dupe(u32, self.level.items);
        errdefer self.gpa.free(level);
        const in_act = try self.gpa.dupe(i32, self.act.items);
        errdefer self.gpa.free(in_act);
        const empty_u32: []u32 = &.{};
        const sym_rows = if (self.edge_raw_rows.items.len > 0)
            try self.gpa.dupe(u32, self.edge_raw_rows.items)
        else
            empty_u32;
        var graph: types.CsrGraph = .{
            .state_count = n,
            .init_indices = init_indices,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .sym_succ_rows = sym_rows,
        };
        @memset(graph.offsets, 0);
        for (self.edge_from.items) |from| graph.offsets[from + 1] += 1;
        var k: u32 = 0;
        while (k < n) : (k += 1) graph.offsets[k + 1] += graph.offsets[k];
        assert(graph.offsets[n] == e);
        graph.validate();
        g.* = graph;
    }
};

/// Runs the general breadth-first search. Evaluation errors are reported in the result (status
/// `runtime_error` or `assertion`); only running out of memory is returned as an error.
/// With `graph`, the reachable state graph is also returned (in-model edges, in generation order).
pub fn run_general_bfs(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    return run_general_bfs_with_rows(gpa, env, opts, graph, null);
}

/// `run_general_bfs`, and with `out_rows` the stored state rows (`var_count` permanent values
/// per state, state `k` at `k * var_count`; the states of `graph`) are appended to it, so the
/// temporal check needs no second expansion.
pub fn run_general_bfs_with_rows(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
) BfsError!types.CheckResult {
    return run_general_bfs_ext(gpa, env, opts, graph, out_rows, null);
}

pub fn run_general_bfs_ext(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (out_rows) |rows| assert(rows.items.len == 0);
    const record = opts.record_graph or graph != null;
    var ck = try Checker.init(gpa, env, opts, record, record or out_rows != null, hooks);
    defer ck.deinit();
    defer if (env.drivers.items.len == 0) env.reset_scratch();
    const f = try ck.run();
    var r = try ck.result(f);
    errdefer r.deinit(gpa);
    r.used_bitpack = false;
    if (out_rows) |rows| {
        // Stored rows are promoted (permanent), so they outlive the scratch resets below.
        try rows.appendSlice(gpa, ck.states.items);
        assert(rows.items.len == @as(usize, ck.count()) * ck.n);
    }
    errdefer if (out_rows) |rows| rows.clearRetainingCapacity();
    if (graph) |g| try ck.build_graph(g);
    assert(r.generated >= r.distinct or r.status != .ok);
    return r;
}

// ==================================================================== tests

const testing = std.testing;
const TestBuilder = eval.TestBuilder;
const invalid = intern.invalid_id;

const Model = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    started: bool,

    fn init(self: *Model) !TestBuilder {
        try self.strings.init_in_place(testing.allocator);
        ast.AstStore.init_in_place(&self.store);
        ast.CfgSpec.init_in_place(&self.cfg);
        self.started = false;
        assert(!self.strings.read_only);
        assert(self.store.nodes.items.len == 0);
        return .{ .gpa = testing.allocator, .strings = &self.strings, .store = &self.store };
    }

    fn start(self: *Model, root: ast.ModuleId) !void {
        assert(root < self.store.modules.items.len);
        assert(!self.started);
        self.env.init_in_place(
            testing.allocator,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
        ) catch |err| {
            std.debug.print("setup failed: {s}\n", .{self.env.pool.error_text()});
            return err;
        };
        self.started = true;
    }

    fn deinit(self: *Model) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.started) {
            assert(self.env.frozen);
            self.env.deinit();
        }
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }

    fn check(self: *Model, opts: types.CheckOptions) !types.CheckResult {
        assert(self.started);
        assert(self.env.frozen);
        return run_general_bfs(testing.allocator, &self.env, opts, null);
    }
};

fn fcn_apply(b: TestBuilder, f: ast.NodeId, arg: ast.NodeId) ast.NodeId {
    assert(f != invalid);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    return b.n(.{ .fcn_apply = .{ .fcn = f, .args = b.nodes(&.{arg}) } });
}

/// Load(c) and Save(c) of the Store model.
fn store_actions(b: TestBuilder) [2]ast.DefId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(b.store.defs.items.len < invalid);
    const load = b.def("Load", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("load") }),
        b.op(.eq, &.{ b.primed("read"), b.except1(b.id("read"), &.{b.id("c")}, b.id("memory")) }),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("save")) }),
            b.op(.unchanged, &.{b.id("memory")}),
        }),
    }));
    const save = b.def("Save", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("save") }),
        b.op(
            .eq,
            &.{
                b.primed("memory"),
                b.op(.add, &.{ fcn_apply(b, b.id("read"), b.id("c")), b.int(1) }),
            },
        ),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("done")) }),
            b.op(.unchanged, &.{b.id("read")}),
        }),
    }));
    return .{ load, save };
}

/// fasttlc's examples/Store.tla: two concurrent load/save calls lose an update.
fn build_store(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(m.cfg.invariants.items.len == 0);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    const calls = b.def("Calls", &.{}, b.op(.set_enum, &.{ b.str("a"), b.str("b") }));
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.eq, &.{ b.id("memory"), b.int(0) }),
        b.op(.eq, &.{ b.id("read"), b.fcn("c", b.id("Calls"), b.int(0)) }),
        b.op(.eq, &.{ b.id("pc"), b.fcn("c", b.id("Calls"), b.str("load")) }),
    }));
    const load, const save = store_actions(b);
    const next = b.def("Next", &.{}, b.quant(false, "c", b.id("Calls"), b.op(.or_op, &.{
        b.app("Load", &.{b.id("c")}),
        b.app("Save", &.{b.id("c")}),
    })));
    const all_done = b.quant(
        true,
        "c",
        b.id("Calls"),
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("done") }),
    );
    const inv = b.def(
        "NoLostUpdates",
        &.{},
        b.op(.imp, &.{ all_done, b.op(.eq, &.{ b.id("memory"), b.int(2) }) }),
    );
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.invariants.append(testing.allocator, b.s("NoLostUpdates"));
    m.cfg.check_deadlock = false;
    return b.module(
        "Store",
        &.{"Naturals"},
        &.{ "memory", "read", "pc" },
        &.{},
        &.{ calls, init, load, save, next, inv },
    );
}

test "FpSet stores, finds and grows" {
    var s = try FpSet.init(testing.allocator, 16);
    defer s.deinit(testing.allocator);
    var k: u32 = 0;
    while (k < 1000) : (k += 1) try testing.expectEqual(
        @as(?u32, null),
        try s.put(testing.allocator, mix64(k + 1), k),
    );
    try testing.expectEqual(@as(?u32, 7), try s.put(testing.allocator, mix64(8), 99));
    try testing.expectEqual(@as(?u32, 999), s.get(mix64(1000)));
    try testing.expectEqual(@as(?u32, null), s.get(mix64(5000)));
    try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, 0, 1));
    try testing.expectEqual(@as(?u32, 1), s.get(0));
}

test "Store: lost update found with 13 generated, 12 distinct, depth 5" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try testing.expectEqual(@as(u64, 13), r.generated);
    try testing.expectEqual(@as(u64, 12), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 3), r.queue);
    try testing.expectEqual(@as(u64, 1), r.init_generated);
    const want =
        \\State 1: <Initial predicate>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "load", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 2: <Load("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 3: <Load("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "save"]
        \\/\ memory = 0
        \\
        \\State 4: <Save("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "save"]
        \\/\ memory = 1
        \\
        \\State 5: <Save("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "done"]
        \\/\ memory = 1
        \\
    ;
    try testing.expectEqualStrings(want, r.trace_text.?);
}

test "Store without the invariant: full state space, deadlock, outdegree, graph" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    m.cfg.invariants.clearRetainingCapacity();
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // fasttlc: 15 generated, 13 distinct, depth 5, outdegree avg 1 (min 0, max 2, p95 2)
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 15), r.generated);
    try testing.expectEqual(@as(u64, 13), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 0), r.queue);
    try testing.expectEqual(
        types.OutdegreeStats{ .min = 0, .avg = 1, .p95 = 2, .max = 2 },
        r.outdegree,
    );
    m.env.check_deadlock = true;
    var g = types.CsrGraph.init_empty();
    defer g.deinit(testing.allocator);
    var r2 = try run_general_bfs(testing.allocator, &m.env, .{}, &g);
    defer r2.deinit(testing.allocator);
    // fasttlc: deadlock after Load("a"), Save("a"), Load("b"), Save("b"); 15 / 13, 2 on queue
    try testing.expectEqual(types.CheckStatus.deadlock, r2.status);
    try testing.expectEqual(@as(u64, 15), r2.generated);
    try testing.expectEqual(@as(u64, 13), r2.distinct);
    try testing.expectEqual(@as(u64, 2), r2.queue);
    try testing.expectEqual(r2.distinct, g.state_count);
    const tr = r2.trace_text.?;
    const order = [_][]const u8{ "<Load(\"a\")", "<Save(\"a\")", "<Load(\"b\")", "<Save(\"b\")" };
    var at: usize = 0;
    for (order) |needle| {
        const i = std.mem.indexOfPos(u8, tr, at, needle) orelse return error.TestUnexpectedResult;
        at = i + needle.len;
    }
}

test "CONSTRAINT bounds the search but invariants still see rejected states" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(.eq, &.{ b.primed("x"), b.op(.add, &.{ b.id("x"), b.int(1) }) }),
    );
    const cons = b.def("Small", &.{}, b.op(.lt, &.{ b.id("x"), b.int(3) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(4) }));
    const root = b.module("C", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next, cons, inv });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.constraints.append(testing.allocator, b.s("Small"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored; x = 3 is generated from 2 but outside the constraint
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    try testing.expectEqual(@as(u64, 4), r.generated);
    m.cfg.invariants.clearRetainingCapacity();
    m.env.invariants.items[0].node = b.op(.lt, &.{ b.id("x"), b.int(3) });
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.generated);
}

test "runtime errors and assertion failures carry a trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(1) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(
            .eq,
            &.{
                b.primed("x"),
                b.op(.div_floor, &.{ b.int(1), b.op(.sub, &.{ b.id("x"), b.int(1) }) }),
            },
        ),
    );
    const root = b.module("E", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    try testing.expect(
        std.mem.indexOf(u8, r.message.?, "The second argument of \\div is 0.") != null,
    );
    try testing.expect(
        std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\nx = 1\n"),
    );
}

/// s grows by one model value of P per step (SPECIFICATION, CONSTANT P = {p1, p2, p3}).
fn build_sym(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(m.cfg.constants.items.len == 0);
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("s"), b.op(.set_enum, &.{}) }));
    const grow = b.op(.and_op, &.{
        b.op(.not_in_set, &.{ b.id("p"), b.id("s") }),
        b.op(.eq, &.{ b.primed("s"), b.op(.cup, &.{ b.id("s"), b.op(.set_enum, &.{b.id("p")}) }) }),
    });
    const next = b.def("Next", &.{}, b.quant(false, "p", b.id("P"), grow));
    const spec = b.def("Spec", &.{}, b.op(.and_op, &.{
        b.id("Init"),
        b.op(.always, &.{b.op(.box_act, &.{ b.id("Next"), b.id("s") })}),
    }));
    const perms = b.def("Perms", &.{}, b.app("Permutations", &.{b.id("P")}));
    const view = b.def("View", &.{}, b.app("Cardinality", &.{b.id("s")}));
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for ([_][]const u8{ "p1", "p2", "p3" }) |name| {
        try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(name) });
    }
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s("P"),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = 3 },
    });
    m.cfg.spec_name = b.s("Spec");
    m.cfg.check_deadlock = false;
    const ds = &.{ init, next, spec, perms, view };
    return b.module("Sym", &.{ "Naturals", "FiniteSets", "TLC" }, &.{"s"}, &.{"P"}, ds);
}

const SymVariant = enum { plain, symmetry, view };

fn expect_sym(variant: SymVariant, generated: u64, distinct: u64) !void {
    assert(generated >= distinct);
    assert(distinct > 0);
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_sym(b, &m);
    if (variant == .symmetry) m.cfg.symmetry = b.s("Perms");
    if (variant == .view) m.cfg.view = b.s("View");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(generated, r.generated);
    try testing.expectEqual(distinct, r.distinct);
    try testing.expectEqual(@as(u32, 4), r.depth);
    try testing.expectEqual(@as(u64, 1), r.init_distinct);
}

test "SPECIFICATION, model-value constants, SYMMETRY and VIEW match fasttlc" {
    // fasttlc: 13 generated / 8 distinct / depth 4; with SYMMETRY or VIEW: 7 / 4 / 4
    try expect_sym(.plain, 13, 8);
    try expect_sym(.symmetry, 7, 4);
    try expect_sym(.view, 7, 4);
}

test "ACTION_CONSTRAINT prunes steps and ALIAS rewrites the trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const step = b.op(.add, &.{ b.id("x"), b.int(1) });
    const next = b.def("Next", &.{}, b.op(.eq, &.{ b.primed("x"), step }));
    const small = b.def("SmallStep", &.{}, b.op(.lt, &.{ b.primed("x"), b.int(4) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(2) }));
    const field_list = [_]ast.FieldNode{
        .{ .name = b.s("x"), .node = b.id("x") },
        .{ .name = b.s("nx"), .node = b.primed("x") },
    };
    const nodes = &m.store.field_nodes;
    const fields = try ast.AstStore.add_slice(ast.FieldNode, nodes, testing.allocator, &field_list);
    const alias = b.def("Alias", &.{}, b.n(.{ .record = fields }));
    const ds = &.{ init, next, small, inv, alias };
    const root = b.module("A", &.{"Naturals"}, &.{"x"}, &.{}, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.action_constraints.append(testing.allocator, b.s("SmallStep"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    m.cfg.alias = b.s("Alias");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored before Inv fails on x = 2 (generated 3)
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u64, 3), r.generated);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    const want_tail = "State 3: <Next line 0, col 0 to line 0, col 0 of module A>\n" ++
        "/\\ x = 2\n/\\ nx = 2\n";
    try testing.expect(std.mem.endsWith(u8, r.trace_text.?, want_tail));
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "/\\ x = 0\n/\\ nx = 1\n") != null);
    m.env.invariants.clearRetainingCapacity();
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    // 0 -> 1 -> 2 -> 3 stored; the step 3 -> 4 is generated but cut by the action constraint
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.distinct);
    try testing.expectEqual(@as(u64, 5), r2.generated);
}

fn add_model_set(b: TestBuilder, m: *Model, cname: []const u8, vals: []const []const u8) !void {
    assert(cname.len > 0);
    assert(vals.len > 0);
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for (vals) |v| try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(v) });
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s(cname),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = @intCast(vals.len) },
    });
}

test "SYMMETRY closes Permutations(N) \\cup Permutations(D) under composition" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    try add_model_set(b, &m, "N", &.{ "n1", "n2" });
    try add_model_set(b, &m, "D", &.{ "d1", "d2" });
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.in_set, &.{ b.id("x"), b.id("N") }),
        b.op(.in_set, &.{ b.id("y"), b.id("D") }),
    }));
    const unch = b.op(.tuple, &.{ b.id("x"), b.id("y") });
    const next = b.def("Next", &.{}, b.op(.unchanged, &.{unch}));
    const sym = b.def("Sym", &.{}, b.op(.cup, &.{
        b.app("Permutations", &.{b.id("N")}),
        b.app("Permutations", &.{b.id("D")}),
    }));
    const ds = &.{ init, next, sym };
    const root = b.module("SymUnion", &.{"TLC"}, &.{ "x", "y" }, &.{ "N", "D" }, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    m.cfg.symmetry = b.s("Sym");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 1), r.distinct);
    try testing.expectEqual(@as(u64, 5), r.generated);
}

const replay_model =
    \\---- MODULE Replay ----
    \\EXTENDS Naturals
    \\CONSTANT Limit
    \\VARIABLES x, payload
    \\vars == <<x, payload>>
    \\Init == x = 0 /\ payload = <<"root">>
    \\Step == /\ x < Limit
    \\        /\ x' = x + 1
    \\        /\ payload' = [value |-> x', previous |-> payload]
    \\Next == Step
    \\Inv == x < Limit
    \\SafeStep == [][x' # Limit]_vars
    \\====
;

fn parse_test_model(model: *Model, source: []const u8, cfg: []const u8) !void {
    assert(!model.started);
    assert(model.store.nodes.items.len == 0);
    const gpa = testing.allocator;
    const root = try @import("parser.zig").parse_module(gpa, &model.strings, &model.store, source);
    try @import("cfg_parser.zig").parse(gpa, &model.strings, cfg, &model.cfg);
    try model.start(root);
}

fn expect_replayed_trace(
    model: *Model,
    status: types.CheckStatus,
    steps: u32,
) !void {
    assert(model.started);
    assert(steps < no_parent);
    var replayed = try model.check(.{});
    defer replayed.deinit(testing.allocator);
    var retained = try model.check(.{ .record_graph = true });
    defer retained.deinit(testing.allocator);
    try testing.expectEqual(status, replayed.status);
    try testing.expectEqual(steps, std.mem.count(u8, replayed.trace_text.?, "\nState "));
    try testing.expectEqualStrings(retained.trace_text.?, replayed.trace_text.?);
    try testing.expectEqualStrings(retained.message.?, replayed.message.?);
    try testing.expectEqual(retained.generated, replayed.generated);
    try testing.expectEqual(retained.distinct, replayed.distinct);
    try testing.expectEqual(retained.depth, replayed.depth);
    try testing.expectEqual(retained.queue, replayed.queue);
    try testing.expectEqual(retained.outdegree, replayed.outdegree);
}

test "frontier traces match retained traces at depths zero, one, five, and twenty" {
    for ([_]u32{ 0, 1, 5, 20 }) |steps| {
        var model: Model = undefined;
        _ = try model.init();
        defer model.deinit();
        var cfg_buffer: [128]u8 = undefined;
        const cfg = try std.fmt.bufPrint(
            &cfg_buffer,
            "INIT Init\nNEXT Next\nCONSTANT Limit = {d}\nINVARIANT Inv\n",
            .{steps},
        );
        try parse_test_model(&model, replay_model, cfg);
        try expect_replayed_trace(&model, .invariant, steps);
    }
}

test "frontier traces replay deadlocks and failing action properties" {
    const options = [_]struct { suffix: []const u8, status: types.CheckStatus }{
        .{ .suffix = "", .status = .deadlock },
        .{ .suffix = "PROPERTY SafeStep\n", .status = .action_property },
    };
    for (options) |option| {
        var model: Model = undefined;
        _ = try model.init();
        defer model.deinit();
        const cfg = try std.fmt.allocPrint(
            testing.allocator,
            "INIT Init\nNEXT Next\nCONSTANT Limit = 5\n{s}",
            .{option.suffix},
        );
        defer testing.allocator.free(cfg);
        try parse_test_model(&model, replay_model, cfg);
        try expect_replayed_trace(&model, option.status, 5);
    }
}

const view_model =
    \\---- MODULE ReplayView ----
    \\EXTENDS Naturals, FiniteSets
    \\VARIABLES x, choice, hidden
    \\Init == x = 0 /\ choice = 0 /\ hidden = SUBSET (1..3)
    \\Next == /\ \E y \in hidden : y = {1, 2}
    \\        /\ x' \in {x + 1, x + 2}
    \\        /\ choice' \in {1, 2}
    \\        /\ hidden' = SUBSET (1..3)
    \\View == x
    \\Keep == x < 6
    \\Inv == x < 6
    \\Alias == [x |-> x, nextX |-> x', choice |-> choice]
    \\====
;

test "VIEW replay follows the first concrete state and includes a rejected state" {
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nCONSTRAINT Keep\nINVARIANT Inv\nALIAS Alias\n";
    try parse_test_model(&model, view_model, cfg);
    try expect_replayed_trace(&model, .invariant, 3);

    var r = try model.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 6), r.distinct);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "choice = 2") == null);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "nextX = 6") != null);
}

test "frontier releases expanded values without promoting them" {
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 40\nCHECK_DEADLOCK FALSE\n";
    try parse_test_model(&model, replay_model, cfg);

    const gpa = testing.allocator;
    const permanent_count = model.env.pool.perm_count();
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    const result = try checker.run();
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u32, 41), checker.count());
    try testing.expectEqual(@as(usize, 2), checker.states.items.len);
    try testing.expectEqual(@as(u32, 0), model.env.pool.scratch_count());
    // The string atom and the single initial tuple are permanent.
    try testing.expectEqual(permanent_count + 2, model.env.pool.perm_count());
    const frontier = checker.frontier.?;
    try testing.expectEqual(checker.count(), frontier.first);
    try testing.expectEqual(@as(usize, 0), frontier.curr_rows.capacity);
    try testing.expectEqual(@as(usize, 0), frontier.next_level_arena.entries.capacity);
}

fn replay_with_allocator(
    gpa: std.mem.Allocator,
    source: []const u8,
    config: []const u8,
    distinct: u64,
) !void {
    assert(config.len > 0);
    assert(distinct > 0);
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, config);
    var result = try run_general_bfs(gpa, &model.env, .{}, null);
    defer result.deinit(gpa);
    assert(result.status == .invariant);
    try testing.expectEqual(distinct, result.distinct);
}

test "frontier and replay handle all checker allocation failures" {
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 5\nINVARIANT Inv\n";
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ replay_model, cfg, 6 },
    );
}

test "function set membership keeps singleton unions symbolic" {
    const source =
        \\---- MODULE Symbolic ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = [f |-> [i \in 1..10 |-> 0]]
        \\Next == UNCHANGED x
        \\TypeOk == x \in [f: UNION { [1..10 -> 0..10] }]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT TypeOk\n");
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 1), result.distinct);
}

test "SYMMETRY replay preserves the concrete first-discovered representative" {
    const source =
        \\---- MODULE ReplaySymmetry ----
        \\EXTENDS Naturals, FiniteSets, TLC
        \\CONSTANT Nodes
        \\VARIABLE picked
        \\Init == picked = {}
        \\Next == \E n \in Nodes \ picked : picked' = picked \cup {n}
        \\Sym == Permutations(Nodes)
        \\Inv == Cardinality(picked) < 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Nodes = {a, b, c}\nSYMMETRY Sym\nINVARIANT Inv\n";
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, cfg);
    try expect_replayed_trace(&model, .invariant, 3);
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ source, cfg, 4 },
    );
}

test "effectful transitions retain states for tracing and execute once per expansion" {
    const source =
        \\---- MODULE ReplayEffects ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == PrintT(x) /\ x' = x + 1
        \\Inv == x < 3
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT Inv\n");

    const gpa = testing.allocator;
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    try testing.expect(checker.frontier == null);
    var result = try checker.result(try checker.run());
    defer result.deinit(gpa);
    try testing.expectEqualStrings("0\n1\n2\n", model.env.ctx.print_log.items);
    try testing.expectEqual(types.CheckStatus.invariant, result.status);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u8, result.trace_text.?, "\nState "));
}

test "replay preserves lazy bindings of a failing successor for ALIAS" {
    const source =
        \\---- MODULE ReplayAliasFailure ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x = 0 /\ s = {0}
        \\Next == /\ x' = x + 1
        \\        /\ s' = IF x' = 3 THEN {n \in Nat : n < x} ELSE {x'}
        \\Alias == [x |-> x, includesZero |-> 0 \in s]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nALIAS Alias\n");
    try expect_replayed_trace(&model, .runtime_error, 3);

    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    const trace = result.trace_text.?;
    try testing.expect(std.mem.endsWith(u8, trace, "/\\ x = 3\n/\\ includesZero = TRUE\n"));
}

test "action-position lazy function applications enumerate branches and primed assignments" {
    const source =
        \\---- MODULE ActionFcnApply ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Safe(b) == LET SA[bb \in 0..2] ==
        \\               \/ bb = 0
        \\               \/ bb > 0 /\ \E q \in {1, 2} : SA[bb - 1]
        \\           IN SA[b]
        \\Next == /\ Safe(2)
        \\        /\ ([k \in {0, 1} |-> k = 1 /\ x' = (x + 1) % 2])[1]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\n");
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 2), result.distinct);
    // Safe(2) has 2*2=4 witness branches per state -> 1 init + 2*4 = 9 generated (TLC parity).
    try testing.expectEqual(@as(u64, 9), result.generated);
}

test "zero-arity constant def caching: TLCGet is not cached, RandomElement is cached" {
    const tlc_get_spec =
        \\---- MODULE NoCacheTlcGet ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\L == TLCGet("level")
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == L < 2
        \\====
    ;
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, tlc_get_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    var r1 = try m1.check(.{});
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r1.status);
    try testing.expectEqual(@as(u64, 2), r1.distinct);

    const rand_spec =
        \\---- MODULE CacheRandConst ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\R == RandomElement(1..10000)
        \\S == {R}
        \\Init == x = R
        \\Next == \E v \in S : x' = v
        \\Inv == x = R
        \\====
    ;
    var m2: Model = undefined;
    _ = try m2.init();
    defer m2.deinit();
    try parse_test_model(&m2, rand_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    var r2 = try m2.check(.{});
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 1), r2.distinct);
}
