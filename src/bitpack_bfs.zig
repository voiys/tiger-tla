const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const types = @import("types.zig");

const Bail = ir.Bail;
const ExpandError = Bail || Allocator.Error || error{ScatterFull};
const Allocator = std.mem.Allocator;
const invalid_id: u32 = types.invalid_id;

pub const batch_capacity: u32 = 128;
pub const prefetch_distance: u32 = 16;
pub const direct_bits_max: u32 = 22;
pub const workers_max: u32 = 8;
const parallel_frontier_min: u32 = 512;
const state_capacity_max: u32 = 1 << 26;
const edge_capacity_max: u32 = 1 << 28;
const scatter_capacity_max: u32 = 1 << 20;
const uncommitted: u32 = invalid_id - 1;

pub const Options = struct {
    check: types.CheckOptions = .{},
    /// Zero uses the global limit. The table grows as reachable states are discovered.
    state_capacity: u32 = 0,
    /// Zero uses the global edge limit when recording a graph.
    edge_capacity: u32 = 0,
    scatter_capacity: u32 = 8192,
};

pub const DirectBitSet = struct {
    buckets: []u64,
    domain_size: u32,

    pub fn init(gpa: Allocator, total_bits: u32) !DirectBitSet {
        if (total_bits > direct_bits_max) return error.Bail;
        assert(total_bits < 32);
        const domain_size = @as(u32, 1) << @intCast(total_bits);
        const buckets = try gpa.alloc(u64, (domain_size + 63) / 64);
        @memset(buckets, 0);
        assert(buckets.len > 0);
        return .{ .buckets = buckets, .domain_size = domain_size };
    }

    pub fn deinit(self: *DirectBitSet, gpa: Allocator) void {
        assert(self.domain_size > 0);
        assert(self.buckets.len == (self.domain_size + 63) / 64);
        gpa.free(self.buckets);
        self.* = undefined;
    }

    pub inline fn insert(self: *DirectBitSet, key: u32, parallel: bool) Bail!bool {
        if (key >= self.domain_size) return error.Bail;
        assert(key / 64 < self.buckets.len);
        const bucket = &self.buckets[key / 64];
        const bit = @as(u64, 1) << @as(u6, @truncate(key));
        assert(@popCount(bit) == 1);
        return visit_bucket(bucket, bit, parallel);
    }
};

// Allocate visited bits only for portions of the packed address space that are reached.
const PagedBitSet = struct {
    const page_bits = 13;
    const page_slots = 1 << page_bits;
    const group_bits = 8;
    const group_slots = 1 << group_bits;
    const Page = [page_slots / 64]u64;
    const Group = [group_slots]?*Page;
    const flat_bits_max = 31;
    const max_bits = 35;

    pages: []?*Page = &.{},
    groups: []?*Group = &.{},

    fn init(gpa: Allocator, total_bits: u32) !PagedBitSet {
        assert(total_bits > direct_bits_max);
        assert(total_bits <= max_bits);
        if (total_bits <= flat_bits_max) {
            const pages = try gpa.alloc(?*Page, @as(u32, 1) << @intCast(total_bits - page_bits));
            @memset(pages, null);
            return .{ .pages = pages };
        }
        const groups = try gpa.alloc(
            ?*Group,
            @as(u32, 1) << @intCast(total_bits - page_bits - group_bits),
        );
        @memset(groups, null);
        return .{ .groups = groups };
    }

    fn deinit(self: *PagedBitSet, gpa: Allocator) void {
        assert(self.pages.len == 0 or self.groups.len == 0);
        assert(std.math.isPowerOfTwo(@max(self.pages.len, self.groups.len)));
        free_pages(self.pages, gpa);
        gpa.free(self.pages);
        for (self.groups) |entry| {
            if (entry) |group| {
                free_pages(group, gpa);
                gpa.destroy(group);
            }
        }
        gpa.free(self.groups);
    }

    fn free_pages(pages: []const ?*Page, gpa: Allocator) void {
        assert(pages.len == 0 or std.math.isPowerOfTwo(pages.len));
        assert(pages.len <= @as(u32, 1) << (flat_bits_max - page_bits));
        for (pages) |entry| {
            if (entry) |page| gpa.destroy(page);
        }
    }

    inline fn insert(
        self: *PagedBitSet,
        gpa: Allocator,
        key: u64,
        lock: ?*std.atomic.Mutex,
    ) Allocator.Error!bool {
        const index: u32 = @intCast(key >> page_bits);
        assert(key < @as(u64, 1) << max_bits);
        const entry = if (self.pages.len != 0) &self.pages[index] else group: {
            const slot = index >> group_bits;
            assert(slot < self.groups.len);
            const group = try lookup(Group, gpa, &self.groups[slot], lock);
            break :group &group[index & (group_slots - 1)];
        };
        const page = try lookup(Page, gpa, entry, lock);
        const offset = key & (page_slots - 1);
        assert(offset / 64 < page.len);
        const bucket = &page[offset / 64];
        const bit = @as(u64, 1) << @as(u6, @truncate(key));
        return visit_bucket(bucket, bit, lock != null);
    }

    inline fn lookup(
        comptime T: type,
        gpa: Allocator,
        entry: *?*T,
        lock: ?*std.atomic.Mutex,
    ) Allocator.Error!*T {
        comptime assert(T == Group or T == Page);
        const cached = if (lock != null) @atomicLoad(?*T, entry, .acquire) else entry.*;
        return cached orelse try create(T, gpa, entry, lock);
    }

    noinline fn create(
        comptime T: type,
        gpa: Allocator,
        entry: *?*T,
        lock: ?*std.atomic.Mutex,
    ) Allocator.Error!*T {
        comptime assert(T == Group or T == Page);
        if (lock) |mutex| {
            while (!mutex.tryLock()) std.atomic.spinLoopHint();
            if (@atomicLoad(?*T, entry, .monotonic)) |ptr| {
                mutex.unlock();
                return ptr;
            }
        }
        defer if (lock) |mutex| mutex.unlock();
        const ptr = try gpa.create(T);
        ptr.* = std.mem.zeroes(T);
        if (lock != null) {
            @atomicStore(?*T, entry, ptr, .release);
        } else {
            entry.* = ptr;
        }
        return ptr;
    }
};

inline fn visit_bucket(bucket: *u64, bit: u64, parallel: bool) bool {
    assert(@popCount(bit) == 1);
    if (parallel) {
        if (@atomicLoad(u64, bucket, .monotonic) & bit != 0) return false;
        return @atomicRmw(u64, bucket, .Or, bit, .monotonic) & bit == 0;
    }
    const present = bucket.*;
    if (present & bit != 0) return false;
    bucket.* = present | bit;
    return true;
}

const Probe = struct { slot: u32, fresh: bool };

// The factory is comptime-only. Its methods count individually in the style checker.
pub noinline fn StaticHashSet(comptime Word: type) type {
    return struct {
        const Self = @This();
        const Ops = ir.PackedOps(Word);

        keys: []Word,
        ids: []u32,
        mask: u32,
        threshold: u32,
        count: u32 = 0,

        pub fn init(gpa: Allocator, estimate: u32) !Self {
            const table = try init_indexed(gpa, estimate, true);
            assert(table.count == 0);
            assert(table.keys.len == table.ids.len);
            return table;
        }

        fn init_indexed(gpa: Allocator, estimate: u32, indexed: bool) !Self {
            if (estimate == 0 or estimate > state_capacity_max) return error.Bail;
            assert(estimate * 2 <= state_capacity_max * 2);
            const size = std.math.ceilPowerOfTwo(u32, @max(16, estimate * 2)) catch unreachable;
            const keys = try gpa.alloc(Word, size);
            errdefer gpa.free(keys);
            const ids: []u32 = if (indexed) try gpa.alloc(u32, size) else &.{};
            @memset(keys, Ops.empty);
            assert(std.math.isPowerOfTwo(size));
            // The unindexed table can retain more keys without moving graph metadata.
            const threshold = if (indexed) size / 2 else size / 2 + size / 8;
            return .{ .keys = keys, .ids = ids, .mask = size - 1, .threshold = threshold };
        }

        pub fn deinit(self: *Self, gpa: Allocator) void {
            assert(self.ids.len == 0 or self.keys.len == self.ids.len);
            assert(self.keys.len == @as(u64, self.mask) + 1);
            gpa.free(self.ids);
            gpa.free(self.keys);
            self.* = undefined;
        }

        pub inline fn insert(self: *Self, key: Word, hash: u32) Bail!Probe {
            if (Ops.eql(key, Ops.empty)) return error.Bail;
            assert(self.keys.len == @as(u64, self.mask) + 1);
            assert(self.count <= self.threshold);
            var slot = hash & self.mask;
            var probes: u32 = 0;
            while (probes <= self.mask) : (probes += 1) {
                if (Ops.eql(self.keys[slot], key)) return .{ .slot = slot, .fresh = false };
                if (Ops.eql(self.keys[slot], Ops.empty)) {
                    if (self.count == self.threshold) return error.Bail;
                    self.keys[slot] = key;
                    if (self.ids.len != 0) self.ids[slot] = uncommitted;
                    self.count += 1;
                    return .{ .slot = slot, .fresh = true };
                }
                slot = (slot + 1) & self.mask;
            }
            unreachable;
        }

        fn find(self: *const Self, key: Word, hash: u32) u32 {
            assert(self.count <= self.threshold);
            assert(!Ops.eql(key, Ops.empty));
            var slot = hash & self.mask;
            while (!Ops.eql(self.keys[slot], key)) {
                if (Ops.eql(self.keys[slot], Ops.empty)) return invalid_id;
                slot = (slot + 1) & self.mask;
            }
            return slot;
        }

        inline fn insert_growing(
            self: *Self,
            gpa: Allocator,
            key: Word,
            hash: u32,
            lock: ?*std.atomic.Mutex,
        ) !Probe {
            assert(self.count <= self.threshold);
            assert(!Ops.eql(key, Ops.empty));
            if (self.count == self.threshold) {
                const slot = self.find(key, hash);
                if (slot != invalid_id) return .{ .slot = slot, .fresh = false };
                if (self.count >= state_capacity_max or self.keys.len > state_capacity_max) {
                    return error.Bail;
                }
                if (lock) |mutex| {
                    while (!mutex.tryLock()) std.atomic.spinLoopHint();
                }
                defer if (lock) |mutex| mutex.unlock();
                try self.grow(gpa);
            }
            return self.insert(key, hash);
        }

        fn grow(self: *Self, gpa: Allocator) !void {
            assert(self.count == self.threshold);
            assert(self.count < state_capacity_max);
            const indexed = self.ids.len != 0;
            var larger = try init_indexed(gpa, @intCast(self.keys.len), indexed);
            errdefer larger.deinit(gpa);
            for (self.keys, 0..) |key, i| {
                if (Ops.eql(key, Ops.empty)) continue;
                const entry = try larger.insert(key, ir.hash_word(Word, key));
                if (indexed) larger.ids[entry.slot] = self.ids[i];
            }
            assert(larger.count == self.count);
            self.deinit(gpa);
            self.* = larger;
        }

        fn prefetch(self: *const Self, hash: u32) void {
            assert(self.keys.len == @as(u64, self.mask) + 1);
            const slot = hash & self.mask;
            assert(slot < self.keys.len);
            @prefetch(&self.keys[slot], .{ .rw = .write, .locality = 3 });
        }
    };
}

const ThreadGate = enum(u32) { pending, running, cancelled };

const SpinBarrier = struct {
    total: u32,
    arrived: std.atomic.Value(u32) = .init(0),
    generation: std.atomic.Value(u32) = .init(0),

    fn init(total: u32) SpinBarrier {
        assert(total > 0);
        assert(total <= workers_max);
        return .{ .total = total };
    }

    fn wait(self: *SpinBarrier) void {
        assert(self.total > 0);
        const gen = self.generation.load(.acquire);
        const prev = self.arrived.fetchAdd(1, .acq_rel);
        assert(prev < self.total);
        if (prev + 1 == self.total) {
            self.arrived.store(0, .monotonic);
            self.generation.store(gen +% 1, .release);
            return;
        }
        while (self.generation.load(.acquire) == gen) std.atomic.spinLoopHint();
    }
};

const GraphStorage = struct {
    offsets: []u32,
    edges: []u32,
    edge_acts: []i32,
    parent: []u32,
    level: []u32,
    in_act: []i32,
    init_indices: []u32,
    edge_count: u32 = 0,

    fn init(gpa: Allocator, state_capacity: u32, edge_capacity: u32) !GraphStorage {
        assert(state_capacity > 0 and state_capacity <= state_capacity_max);
        assert(edge_capacity <= edge_capacity_max);
        const offsets = try gpa.alloc(u32, state_capacity + 1);
        errdefer gpa.free(offsets);
        const edges = try gpa.alloc(u32, edge_capacity);
        errdefer gpa.free(edges);
        const edge_acts = try gpa.alloc(i32, edge_capacity);
        errdefer gpa.free(edge_acts);
        const parent = try gpa.alloc(u32, state_capacity);
        errdefer gpa.free(parent);
        const level = try gpa.alloc(u32, state_capacity);
        errdefer gpa.free(level);
        const in_act = try gpa.alloc(i32, state_capacity);
        errdefer gpa.free(in_act);
        const init_indices = try gpa.alloc(u32, state_capacity);
        offsets[0] = 0;
        return .{
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .init_indices = init_indices,
        };
    }

    fn deinit(self: *GraphStorage, gpa: Allocator) void {
        assert(self.edge_count <= self.edges.len);
        assert(self.parent.len + 1 <= self.offsets.len);
        gpa.free(self.init_indices);
        gpa.free(self.in_act);
        gpa.free(self.level);
        gpa.free(self.parent);
        gpa.free(self.edge_acts);
        gpa.free(self.edges);
        gpa.free(self.offsets);
        self.* = undefined;
    }

    fn grow_states(self: *GraphStorage, gpa: Allocator, cap: u32) Allocator.Error!void {
        assert(cap > self.parent.len and cap <= state_capacity_max);
        assert(self.offsets.len == self.parent.len + 1);
        self.offsets = try gpa.realloc(self.offsets, cap + 1);
        self.level = try gpa.realloc(self.level, cap);
        self.in_act = try gpa.realloc(self.in_act, cap);
        self.init_indices = try gpa.realloc(self.init_indices, cap);
        self.parent = try gpa.realloc(self.parent, cap);
    }

    fn append_edge(self: *GraphStorage, gpa: Allocator, cap: u32, dst: u32, act: i32) !void {
        assert(self.edge_count <= cap);
        assert(self.edge_count <= self.edges.len);
        if (self.edge_count == self.edges.len) {
            if (self.edge_count == cap) return error.Bail;
            const next = @min(cap, @max(1, self.edge_count * 2));
            self.edges = try gpa.realloc(self.edges, next);
            self.edge_acts = try gpa.realloc(self.edge_acts, next);
        }
        self.edges[self.edge_count] = dst;
        self.edge_acts[self.edge_count] = act;
        self.edge_count += 1;
    }

    fn finish(self: *const GraphStorage, gpa: Allocator, states: u32, inits: u32) !types.CsrGraph {
        assert(states > 0 and states <= self.parent.len);
        assert(inits <= states and self.offsets[states] == self.edge_count);
        const offsets = try gpa.dupe(u32, self.offsets[0 .. states + 1]);
        errdefer gpa.free(offsets);
        const edges = try gpa.dupe(u32, self.edges[0..self.edge_count]);
        errdefer gpa.free(edges);
        const edge_acts = try gpa.dupe(i32, self.edge_acts[0..self.edge_count]);
        errdefer gpa.free(edge_acts);
        const parent = try gpa.dupe(u32, self.parent[0..states]);
        errdefer gpa.free(parent);
        const level = try gpa.dupe(u32, self.level[0..states]);
        errdefer gpa.free(level);
        const in_act = try gpa.dupe(i32, self.in_act[0..states]);
        errdefer gpa.free(in_act);
        const init_indices = try gpa.dupe(u32, self.init_indices[0..inits]);
        const graph: types.CsrGraph = .{
            .state_count = states,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .init_indices = init_indices,
        };
        graph.validate();
        return graph;
    }
};

pub fn Result(comptime Word: type) type {
    return struct {
        stats: types.CheckResult,
        graph: ?types.CsrGraph,
        all_states: []Word,

        pub fn deinit(self: *@This(), gpa: Allocator) void {
            assert(self.stats.used_bitpack);
            assert(self.all_states.len == if (self.graph != null) self.stats.distinct else 0);
            if (self.graph) |*graph| graph.deinit(gpa);
            gpa.free(self.all_states);
            self.stats.deinit(gpa);
            self.* = undefined;
        }
    };
}

pub fn worker_count(check: types.CheckOptions) !u32 {
    if (!check.auto_workers and check.workers <= 1) return 1;
    const available = @min(try cpu_count(), workers_max);
    if (available == 0) return error.Bail;
    const requested = if (check.auto_workers) available else @min(check.workers, available);
    const count = std.math.floorPowerOfTwo(u32, @intCast(requested));
    assert(std.math.isPowerOfTwo(count));
    assert(count <= workers_max);
    return count;
}

fn cpu_count() !usize {
    if (comptime builtin.os.tag == .macos and builtin.cpu.arch == .aarch64) {
        var count: u32 = 0;
        var count_len: usize = @sizeOf(u32);
        const status = std.posix.system.sysctlbyname(
            "hw.perflevel0.physicalcpu",
            &count,
            &count_len,
            null,
            0,
        );
        if (status != 0 or count_len != @sizeOf(u32) or count == 0) return error.Bail;
        assert(count_len == @sizeOf(u32));
        assert(count > 0);
        return count;
    }
    return std.Thread.getCpuCount();
}

fn capacity_for(total_bits: u32, options: *const Options) Bail!u32 {
    const requested = if (options.state_capacity == 0)
        state_capacity_max
    else
        options.state_capacity;
    if (requested > state_capacity_max) return error.Bail;
    assert(requested > 0);
    const cap = if (total_bits < 27)
        @min(requested, @as(u32, 1) << @intCast(total_bits))
    else
        requested;
    assert(cap <= requested);
    return cap;
}

pub fn run(
    comptime Word: type,
    gpa: Allocator,
    model: *const ir.CompiledModel(Word),
    options: Options,
) !Result(Word) {
    comptime assert(ir.PackedOps(Word).bits <= 512);
    return ShardedBfs(Word).run(gpa, model, options);
}

pub noinline fn ShardedBfs(comptime Word: type) type {
    return struct {
        const Self = @This();
        const Ops = ir.PackedOps(Word);
        const Model = ir.CompiledModel(Word);
        const Transition = ir.Transition(Word);
        const HashSet = StaticHashSet(Word);

        const Candidate = struct {
            transition: Transition,
            hash: u32,
            source: u32,
            probe: Probe = undefined,
        };

        const Chunk = struct {
            candidates: []Candidate,
            radix: []u32,
            keys: []Word = &.{},
            offsets: [workers_max + 1]u32 = undefined,
            len: u32 = 0,
            source_start: u32 = 0,
            source_end: u32 = 0,
            generated: u64 = 0,
            expand_error: ?ExpandError = null,
            scatter_full: bool = false,
            merge_error: ?(Bail || Allocator.Error) = null,
            fresh: std.ArrayList(Word) = .empty,
        };

        const Emitter = struct {
            engine: *Self,
            chunk: *Chunk,
            source: u32,
            current: Word = Ops.empty,
            current_key: Word = Ops.empty,
            mode: enum { serial, scatter, atomic },
            ring: [prefetch_distance]Candidate = undefined,
            ring_keys: [prefetch_distance]Word = undefined,
            recent: [64]Word = @splat(Ops.empty),
            cursor: u32 = 0,
            pending: u32 = 0,
            out_of_memory: bool = false,

            fn emit(self: *Emitter, transition: Transition) Bail!void {
                assert(self.mode == .serial or self.pending == 0);
                assert(self.mode == .serial or self.source != invalid_id);
                return self.accept(transition) catch |err| switch (err) {
                    error.Bail => error.Bail,
                    error.OutOfMemory => {
                        self.out_of_memory = true;
                        return error.Bail;
                    },
                };
            }

            fn accept(self: *Emitter, transition: Transition) (Bail || Allocator.Error)!void {
                const engine = self.engine;
                const chunk = self.chunk;
                const is_init = self.source == invalid_id;
                assert(is_init or self.source < engine.state_count);
                assert(!Ops.eql(transition.state, Ops.empty));
                assert(Ops.eql(Ops.bit_and(transition.state, engine.state_mask), transition.state));
                chunk.generated = std.math.add(u64, chunk.generated, 1) catch return error.Bail;
                if (engine.dense_seed) return;
                if (!engine.model.trusted_domains) {
                    try ir.validate_state(Word, engine.model, transition.state);
                } else if (engine.model.state_domain) |domain| {
                    if (!try ir.eval_predicate(Word, engine.model, transition.state, domain)) {
                        return error.Bail;
                    }
                }
                if (engine.model.constraints) |constraint| {
                    const allowed = if (engine.model.constraints_fast) |*fast|
                        try fast.eval(engine.model, transition.state)
                    else
                        try ir.eval_predicate(Word, engine.model, transition.state, constraint);
                    if (!allowed) {
                        try engine.check_candidate(transition, is_init);
                        if (!is_init and engine.model.implied_actions.len != 0) {
                            try ir.check_implied_actions(
                                Word,
                                engine.model,
                                self.current,
                                transition.state,
                            );
                        }
                        return;
                    }
                }
                if (!is_init and engine.model.implied_actions.len != 0) {
                    try ir.check_implied_actions(
                        Word,
                        engine.model,
                        self.current,
                        transition.state,
                    );
                }
                const quotient = engine.has_quotient();
                const key = if (quotient)
                    try engine.state_key(transition.state)
                else
                    transition.state;
                if (engine.graph == null and Ops.eql(key, self.current_key)) return;
                if (try self.accept_bitmap(transition)) return;
                const candidate: Candidate = .{
                    .transition = transition,
                    .hash = if (engine.direct != null and self.mode == .serial)
                        0
                    else
                        ir.hash_word(Word, key),
                    .source = self.source,
                };
                if (self.mode == .serial) return self.enqueue(candidate, key);
                if (chunk.len == chunk.candidates.len) {
                    chunk.scatter_full = true;
                    return error.Bail;
                }
                chunk.candidates[chunk.len] = candidate;
                if (quotient) chunk.keys[chunk.len] = key;
                chunk.len += 1;
            }

            inline fn accept_bitmap(self: *Emitter, transition: Transition) !bool {
                const engine = self.engine;
                if (self.mode == .scatter or engine.graph != null) return false;
                assert(self.mode != .atomic or self.source != invalid_id);
                assert(!Ops.eql(transition.state, Ops.empty));
                if (engine.direct == null and engine.paged == null) return false;
                if (self.mode == .atomic) {
                    try self.insert_bitmap(transition, true);
                } else {
                    try self.insert_bitmap(transition, false);
                }
                return true;
            }

            inline fn insert_bitmap(
                self: *Emitter,
                transition: Transition,
                comptime parallel: bool,
            ) !void {
                const engine = self.engine;
                assert(engine.model.total_bits <= PagedBitSet.max_bits);
                assert(!parallel or self.source != invalid_id);
                const key = Ops.get_field(transition.state, 0, @min(Ops.bits, 64));
                const fresh = if (engine.direct) |*direct|
                    try direct.insert(@intCast(key), parallel)
                else
                    try engine.paged.?.insert(
                        engine.gpa,
                        key,
                        if (parallel) &engine.alloc_lock else null,
                    );
                if (!fresh) return;
                if (parallel) {
                    try engine.check_candidate(transition, false);
                    try engine.append_worker(self.chunk, transition.state);
                } else {
                    try engine.append_serial(transition, self.source);
                }
            }

            fn emit_bitmap(comptime parallel: bool) type {
                return struct {
                    fn emit(self: *Emitter, transition: Transition) Bail!void {
                        const engine = self.engine;
                        assert(if (parallel) self.mode == .atomic else self.mode == .serial);
                        assert(self.source != invalid_id and self.source < engine.state_count);
                        assert(!engine.dense_seed);
                        self.chunk.generated += 1;
                        if (Ops.eql(transition.state, self.current)) return;
                        self.insert_bitmap(transition, parallel) catch |err| switch (err) {
                            error.Bail => return error.Bail,
                            error.OutOfMemory => {
                                self.out_of_memory = true;
                                return error.Bail;
                            },
                        };
                    }
                };
            }

            fn enqueue(self: *Emitter, candidate: Candidate, key: Word) !void {
                const engine = self.engine;
                assert(self.mode == .serial);
                assert(self.pending <= prefetch_distance);
                if (engine.direct != null or
                    (engine.graph != null and engine.state_count <= 16384))
                {
                    return engine.insert_serial(candidate, key);
                }
                if (engine.graph == null) {
                    const slot = candidate.hash & (self.recent.len - 1);
                    if (Ops.eql(self.recent[slot], key)) return;
                    self.recent[slot] = key;
                }
                engine.shards[engine.shard_for(candidate.hash)].prefetch(candidate.hash);
                if (self.pending == prefetch_distance) try self.pop();
                const pos = (self.cursor + self.pending) % prefetch_distance;
                self.ring[pos] = candidate;
                if (engine.has_quotient()) self.ring_keys[pos] = key;
                self.pending += 1;
            }

            fn pop(self: *Emitter) !void {
                assert(self.pending > 0 and self.pending <= prefetch_distance);
                assert(self.cursor < prefetch_distance);
                const candidate = self.ring[self.cursor];
                const key = if (self.engine.has_quotient())
                    self.ring_keys[self.cursor]
                else
                    candidate.transition.state;
                try self.engine.insert_serial(candidate, key);
                self.cursor = (self.cursor + 1) % prefetch_distance;
                self.pending -= 1;
            }

            fn drain(self: *Emitter) !void {
                assert(self.mode == .serial);
                assert(self.pending <= prefetch_distance);
                while (self.pending != 0) try self.pop();
            }
        };

        gpa: Allocator,
        alloc_lock: std.atomic.Mutex = .unlocked,
        model: *const Model,
        state_mask: Word,
        state_cap: u32,
        edge_cap: u32,
        scatter_capacity: u32,
        scatter_grain: u32,
        workers: u32,
        check_deadlock: bool,
        states: []Word,
        outdegree: []u32,
        state_count: u32 = 0,
        init_count: u32 = 0,
        depth: u32 = 0,
        generated: u64 = 0,
        init_generated: u64 = 0,
        dense_seed: bool = false,
        graph: ?GraphStorage = null,
        direct: ?DirectBitSet = null,
        paged: ?PagedBitSet = null,
        direct_ids: []u32 = &.{},
        shards: [workers_max]HashSet = undefined,
        shard_count: u32 = 0,
        chunks: [workers_max]Chunk = undefined,
        candidates: []Candidate = &.{},
        radix: []u32 = &.{},
        candidate_keys: []Word = &.{},
        threads: [workers_max - 1]std.Thread = undefined,
        thread_count: u32 = 0,
        thread_gate: std.atomic.Value(ThreadGate) = .init(.pending),
        start: SpinBarrier,
        expanded: SpinBarrier,
        merged: SpinBarrier,
        stopping: bool = false,

        pub fn run(gpa: Allocator, model: *const Model, options: Options) !Result(Word) {
            try ir.validate_model(Word, model);
            var engine: Self = undefined;
            try engine.init(gpa, model, &options);
            defer engine.deinit(gpa);
            try engine.search();
            engine.stop_threads();
            assert(engine.state_count <= engine.states.len);
            assert(engine.init_count <= engine.state_count);
            const states: []Word = if (engine.graph != null)
                try gpa.dupe(Word, engine.states[0..engine.state_count])
            else
                &.{};
            errdefer gpa.free(states);
            const graph = if (engine.graph) |*graph| value: {
                if (engine.state_count == 0) break :value types.CsrGraph.init_empty();
                break :value try graph.finish(gpa, engine.state_count, engine.init_count);
            } else null;
            return .{
                .stats = .{
                    .used_bitpack = true,
                    .generated = engine.generated,
                    .distinct = engine.state_count,
                    .depth = engine.depth,
                    .init_generated = engine.init_generated,
                    .init_distinct = engine.init_count,
                    .outdegree = outdegree_stats(engine.outdegree[0..engine.state_count]),
                },
                .graph = graph,
                .all_states = states,
            };
        }

        fn init(self: *Self, gpa: Allocator, model: *const Model, options: *const Options) !void {
            const workers = try worker_count(options.check);
            const state_cap = try capacity_for(model.total_bits, options);
            const scratch = options.scatter_capacity;
            if (scratch == 0 or scratch > scatter_capacity_max) return error.Bail;
            assert(workers <= workers_max);
            assert(state_cap <= state_capacity_max);
            const edge_cap = if (options.edge_capacity == 0)
                edge_capacity_max
            else
                options.edge_capacity;
            if (edge_cap > edge_capacity_max) return error.Bail;
            const indexed = options.check.record_graph;
            const estimate = @min(state_cap, if (indexed) @as(u32, 4096) else 16384);
            const states = try gpa.alloc(Word, estimate);
            errdefer gpa.free(states);
            const outdegree = try gpa.alloc(u32, estimate);
            errdefer gpa.free(outdegree);
            self.* = .{
                .gpa = gpa,
                .model = model,
                .state_mask = Ops.low_mask(model.total_bits),
                .state_cap = state_cap,
                .edge_cap = edge_cap,
                .scatter_capacity = scratch,
                .scatter_grain = scratch,
                .workers = workers,
                .check_deadlock = options.check.check_deadlock,
                .states = states,
                .outdegree = outdegree,
                .start = SpinBarrier.init(workers),
                .expanded = SpinBarrier.init(workers),
                .merged = SpinBarrier.init(workers),
            };
            for (self.chunks[0..workers]) |*chunk| chunk.* = .{ .candidates = &.{}, .radix = &.{} };
            errdefer self.deinit_seen(gpa);
            try self.init_seen(gpa, indexed);
            if (indexed) {
                self.graph = try GraphStorage.init(gpa, estimate, @min(edge_cap, 16384));
            }
        }

        fn init_scatter(self: *Self) !void {
            assert(self.workers > 1);
            assert(self.candidates.len == 0 and self.radix.len == 0);
            if (self.atomic_bitmap()) return;
            const scratch = self.scatter_capacity;
            const candidates = try self.gpa.alloc(Candidate, self.workers * scratch);
            errdefer self.gpa.free(candidates);
            const radix = try self.gpa.alloc(u32, self.workers * scratch);
            errdefer self.gpa.free(radix);
            const keys: []Word = if (self.has_quotient())
                try self.gpa.alloc(Word, self.workers * scratch)
            else
                &.{};
            self.candidates = candidates;
            self.radix = radix;
            self.candidate_keys = keys;
            for (self.chunks[0..self.workers], 0..) |*chunk, id| {
                chunk.candidates = candidates[id * scratch ..][0..scratch];
                chunk.radix = radix[id * scratch ..][0..scratch];
                chunk.keys = if (keys.len != 0) keys[id * scratch ..][0..scratch] else &.{};
            }
        }

        fn atomic_bitmap(self: *const Self) bool {
            assert(self.workers > 0 and self.workers <= workers_max);
            assert(self.model.total_bits < Ops.bits);
            return (self.direct != null or self.paged != null) and self.graph == null;
        }

        inline fn has_quotient(self: *const Self) bool {
            assert(self.model.total_bits < Ops.bits);
            assert(self.workers > 0 and self.workers <= workers_max);
            return self.model.view != null or self.model.symmetry != null;
        }

        fn state_key(self: *const Self, state: Word) Bail!Word {
            assert(self.model.total_bits < Ops.bits);
            assert(!Ops.eql(state, Ops.empty));
            if (!self.has_quotient()) return state;
            const canon = try ir.canonicalize_word(Word, self.model, state);
            return ir.eval_view(Word, self.model, canon);
        }

        fn init_seen(self: *Self, gpa: Allocator, indexed: bool) !void {
            assert(self.shard_count == 0);
            assert(self.states.len <= state_capacity_max);
            if (!self.has_quotient()) {
                if (self.model.total_bits <= direct_bits_max) {
                    self.direct = try DirectBitSet.init(gpa, self.model.total_bits);
                    if (indexed) self.direct_ids = try gpa.alloc(u32, self.direct.?.domain_size);
                    return;
                }
                if (!indexed and self.model.total_bits <= PagedBitSet.max_bits) {
                    self.paged = try PagedBitSet.init(gpa, self.model.total_bits);
                    return;
                }
            }
            // Power-of-two tables retain headroom for moderately uneven radix partitions.
            const estimate: u32 = @intCast((self.states.len + self.workers - 1) / self.workers);
            const headroom = @min(state_capacity_max, estimate + estimate / 4);
            while (self.shard_count < self.workers) : (self.shard_count += 1) {
                self.shards[self.shard_count] = try HashSet.init_indexed(gpa, headroom, indexed);
            }
        }

        fn deinit_seen(self: *Self, gpa: Allocator) void {
            assert(self.shard_count <= self.workers);
            assert(self.direct == null or self.shard_count == 0);
            for (self.shards[0..self.shard_count]) |*shard| shard.deinit(gpa);
            if (self.direct) |*direct| direct.deinit(gpa);
            if (self.paged) |*paged| paged.deinit(gpa);
            gpa.free(self.direct_ids);
        }

        fn deinit(self: *Self, gpa: Allocator) void {
            assert(self.thread_count < self.workers);
            self.stop_threads();
            if (self.graph) |*graph| graph.deinit(gpa);
            self.deinit_seen(gpa);
            for (self.chunks[0..self.workers]) |*chunk| chunk.fresh.deinit(gpa);
            gpa.free(self.candidate_keys);
            gpa.free(self.radix);
            gpa.free(self.candidates);
            gpa.free(self.outdegree);
            gpa.free(self.states);
            assert(self.thread_count == 0);
        }

        fn search(self: *Self) !void {
            assert(self.state_count == 0);
            assert(self.depth == 0);
            self.dense_seed = try self.seed_dense();
            if (!self.dense_seed) try self.seed_streaming();
            self.init_generated = self.generated;
            if (self.dense_seed) {
                if (self.dense_successors()) |count| {
                    self.depth = 1;
                    self.generated += count;
                    @memset(self.outdegree[0..self.state_count], 0);
                    return;
                }
                self.fill_dense();
            }
            if (self.state_count == 0 and self.generated > 0) self.depth = 1;
            var level_start: u32 = 0;
            while (level_start < self.state_count) {
                const level_end = self.state_count;
                assert(level_end <= self.states.len);
                self.depth += 1;
                try self.search_level(level_start, level_end);
                level_start = level_end;
            }
        }

        fn seed_streaming(self: *Self) !void {
            assert(self.depth == 0);
            assert(self.state_count == 0 and self.init_count == 0);
            var init_emitter: Emitter = .{
                .engine = self,
                .chunk = &self.chunks[0],
                .source = invalid_id,
                .mode = .serial,
            };
            ir.initial_states(Word, self.model, &init_emitter, Emitter.emit) catch |err| {
                return if (init_emitter.out_of_memory) error.OutOfMemory else err;
            };
            try init_emitter.drain();
            self.generated = init_emitter.chunk.generated;
        }

        fn seed_dense(self: *Self) !bool {
            assert(self.state_count == 0);
            assert(self.depth == 0 and self.init_count == 0);
            if (self.graph != null or !self.model.trusted_domains or
                self.has_quotient() or self.model.implied_actions.len != 0 or
                self.model.constraints != null or self.model.state_domain != null or
                self.model.invariants.len != 0 or self.model.implied_inits.len != 0 or
                self.model.init_states != null or self.model.init_ops != null) return false;
            const direct = if (self.direct) |*direct| direct else return false;
            const product = self.model.init_product orelse return false;
            var mask = Ops.zero;
            for (product.fields) |field| {
                if (field.width >= 32 or field.codes != null or field.first != 0 or
                    field.count != @as(u32, 1) << @intCast(field.width)) return false;
                const bits = Ops.set_field(Ops.zero, field.offset, field.width, field.count - 1);
                if (!Ops.eql(Ops.bit_and(mask, bits), Ops.zero)) return false;
                mask = Ops.bit_or(mask, bits);
            }
            if (!Ops.eql(mask, self.state_mask)) return false;
            const count = direct.domain_size;
            try self.ensure_states(count);
            self.state_count = count;
            self.init_count = count;
            self.generated = count;
            return true;
        }

        fn fill_dense(self: *Self) void {
            assert(self.dense_seed and self.state_count == self.init_count);
            const direct = &self.direct.?;
            assert(self.state_count == direct.domain_size);
            for (self.states[0..self.state_count], 0..) |*word, key| {
                word.* = Ops.set_field(Ops.zero, 0, self.model.total_bits, key);
            }
            @memset(direct.buckets, std.math.maxInt(u64));
        }

        fn dense_successors(self: *const Self) ?u64 {
            const model = self.model;
            assert(self.dense_seed and self.state_count == self.init_count);
            assert(model.total_bits <= direct_bits_max);
            if (model.delta_rules.len != 0) return null;
            var count: u64 = 0;
            var always_enabled = false;
            const rules = &model.bit_rules;
            for (0..rules.len) |i| {
                const fixed = Ops.popcount(self.state_mask, rules.guard_masks[i]);
                count += @as(u64, self.state_count) >> @intCast(fixed);
                always_enabled = always_enabled or fixed == 0;
            }
            for (model.det_actions) |action| {
                const grid = action.pop_grid orelse return null;
                if (action.guard != null or grid.len != model.total_bits or
                    grid.start > model.pop_grid_cells.len or
                    grid.len > model.pop_grid_cells.len - grid.start) return null;
                if (!self.dense_grid(action, grid)) return null;
                // The dense seed already contains every result of the total grid update.
                count += self.state_count;
                always_enabled = true;
            }
            if (self.check_deadlock and !always_enabled) return null;
            return count;
        }

        fn dense_grid(self: *const Self, action: ir.DetAction, grid: ir.Range) bool {
            const model = self.model;
            assert(grid.start + grid.len <= model.pop_grid_cells.len);
            assert(model.total_bits <= direct_bits_max);
            if (Word == u32 or Word == u64) {
                if (action.pop_blocks) |blocks| {
                    if (blocks.len == 0 or blocks.start > model.pop_grid_blocks.len or
                        blocks.len > model.pop_grid_blocks.len - blocks.start) return false;
                    for (model.pop_grid_blocks[blocks.start..][0..blocks.len]) |*block| {
                        for (block.output_bits) |bits| {
                            if (!Ops.eql(Ops.bit_and(bits, self.state_mask), bits)) return false;
                        }
                    }
                    return true;
                }
            }
            if (grid.len == 0) return false;
            for (model.pop_grid_cells[grid.start..][0..grid.len]) |*cell| {
                if (cell.rule.self_bit >= Ops.bits or cell.output_bit >= model.total_bits) {
                    return false;
                }
            }
            return true;
        }

        fn search_level(self: *Self, first: u32, end: u32) !void {
            assert(first < end);
            assert(end <= self.state_count);
            if (self.workers == 1 or end - first < parallel_frontier_min) {
                return self.serial_level(first, end);
            }
            if (self.thread_count == 0) {
                try self.init_scatter();
                try self.start_threads();
            }
            const share = (end - first + self.workers - 1) / self.workers;
            var grain = @max(1024, share);
            if (!self.atomic_bitmap()) grain = @min(grain, self.scatter_grain);
            var source = first;
            while (source < end) {
                const next = self.prepare_chunks(source, end, grain);
                self.process_parallel() catch |err| switch (err) {
                    error.ScatterFull => {
                        if (grain == 1) return error.Bail;
                        grain /= 2;
                        self.scatter_grain = grain;
                        continue;
                    },
                    else => |e| return e,
                };
                source = next;
            }
        }

        fn bitmap_fast(self: *const Self) bool {
            assert(self.model.total_bits < Ops.bits);
            assert(self.direct == null or self.paged == null);
            return self.atomic_bitmap() and !self.dense_seed and self.model.trusted_domains and
                !self.has_quotient() and self.model.implied_actions.len == 0 and
                self.model.constraints == null and self.model.state_domain == null;
        }

        fn serial_level(self: *Self, first: u32, end: u32) !void {
            assert(first < end);
            assert(end <= self.state_count);
            const chunk = &self.chunks[0];
            chunk.generated = 0;
            var emitter: Emitter = .{
                .engine = self,
                .chunk = chunk,
                .source = first,
                .mode = .serial,
            };
            const fast = self.bitmap_fast();
            const quotient = self.has_quotient();
            while (emitter.source < end) : (emitter.source += 1) {
                const source = emitter.source;
                const state = self.states[source];
                emitter.current = state;
                if (!fast) {
                    emitter.current_key = if (quotient) try self.state_key(state) else state;
                }
                self.outdegree[source] = 0;
                const generated_before = chunk.generated;
                const emitted = if (fast)
                    ir.successors(
                        Word,
                        self.model,
                        state,
                        &emitter,
                        Emitter.emit_bitmap(false).emit,
                    )
                else
                    ir.successors(Word, self.model, state, &emitter, Emitter.emit);
                emitted catch |err| {
                    return if (emitter.out_of_memory) error.OutOfMemory else err;
                };
                if (self.check_deadlock and chunk.generated == generated_before) return error.Bail;
                if (self.graph) |*graph| {
                    try emitter.drain();
                    graph.offsets[source + 1] = graph.edge_count;
                }
            }
            try emitter.drain();
            self.generated = std.math.add(u64, self.generated, chunk.generated) catch
                return error.Bail;
        }

        fn prepare_chunks(self: *Self, first: u32, end: u32, grain: u32) u32 {
            assert(first < end and end <= self.state_count);
            assert(self.workers > 1 and grain > 0);
            const block_end = first + @min(end - first, grain * self.workers);
            const share = (block_end - first + self.workers - 1) / self.workers;
            var source = first;
            for (self.chunks[0..self.workers]) |*chunk| {
                chunk.source_start = source;
                source = @min(source + share, block_end);
                chunk.source_end = source;
                chunk.len = 0;
                chunk.generated = 0;
                chunk.expand_error = null;
                chunk.scatter_full = false;
                chunk.merge_error = null;
                chunk.fresh.clearRetainingCapacity();
            }
            return source;
        }

        fn start_threads(self: *Self) !void {
            assert(self.thread_count == 0);
            assert(self.workers > 1);
            self.stopping = false;
            self.thread_gate.store(.pending, .monotonic);
            errdefer {
                self.thread_gate.store(.cancelled, .release);
                for (self.threads[0..self.thread_count]) |thread| thread.join();
                self.thread_count = 0;
            }
            while (self.thread_count + 1 < self.workers) : (self.thread_count += 1) {
                const id = self.thread_count + 1;
                self.threads[self.thread_count] = try std.Thread.spawn(
                    .{},
                    thread_main,
                    .{ self, id },
                );
            }
            self.thread_gate.store(.running, .release);
        }

        fn stop_threads(self: *Self) void {
            if (self.thread_count == 0) return;
            assert(self.thread_count + 1 == self.workers);
            assert(!self.stopping);
            self.stopping = true;
            self.start.wait();
            for (self.threads[0..self.thread_count]) |thread| thread.join();
            self.thread_count = 0;
        }

        fn thread_main(self: *Self, id: u32) void {
            assert(id > 0);
            assert(id < self.workers);
            while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
            if (self.thread_gate.load(.acquire) == .cancelled) return;
            while (true) {
                self.start.wait();
                if (self.stopping) return;
                self.process_worker(id);
            }
        }

        fn process_worker(self: *Self, id: u32) void {
            assert(self.workers > 1);
            assert(id < self.workers);
            self.expand(id) catch |err| {
                self.chunks[id].expand_error = err;
            };
            self.expanded.wait();
            if (self.atomic_bitmap()) return;
            if (self.expansion_ok()) {
                self.merge(id) catch |err| {
                    self.chunks[id].merge_error = err;
                };
            }
            self.merged.wait();
        }

        fn expansion_ok(self: *const Self) bool {
            assert(self.workers > 0);
            assert(self.workers <= self.chunks.len);
            for (self.chunks[0..self.workers]) |*chunk| {
                if (chunk.expand_error != null) return false;
            }
            return true;
        }

        fn process_parallel(self: *Self) ExpandError!void {
            assert(self.workers > 1);
            assert(self.thread_count + 1 == self.workers);
            self.start.wait();
            self.process_worker(0);
            var scatter_full = false;
            for (self.chunks[0..self.workers]) |*chunk| {
                if (chunk.merge_error) |err| return err;
                if (chunk.expand_error) |err| switch (err) {
                    error.ScatterFull => scatter_full = true,
                    else => |e| return e,
                };
            }
            if (scatter_full) return error.ScatterFull;
            for (self.chunks[0..self.workers]) |*chunk| {
                if (self.atomic_bitmap()) {
                    try self.commit_fresh(chunk);
                } else {
                    try self.commit(chunk);
                }
            }
        }

        fn append_worker(self: *Self, chunk: *Chunk, state: Word) !void {
            assert(self.atomic_bitmap());
            assert(!Ops.eql(state, Ops.empty));
            const fresh = &chunk.fresh;
            if (fresh.items.len == self.state_cap) return error.Bail;
            if (fresh.items.len == fresh.capacity) {
                const capacity = @min(self.state_cap, @max(16, 2 * fresh.capacity));
                while (!self.alloc_lock.tryLock()) std.atomic.spinLoopHint();
                defer self.alloc_lock.unlock();
                try fresh.ensureTotalCapacityPrecise(self.gpa, capacity);
            }
            fresh.appendAssumeCapacity(state);
        }

        fn commit_fresh(self: *Self, chunk: *const Chunk) !void {
            assert(self.atomic_bitmap());
            assert(chunk.source_end <= self.state_count);
            const end = self.state_count + @as(u32, @intCast(chunk.fresh.items.len));
            try self.ensure_states(end);
            @memcpy(self.states[self.state_count..end], chunk.fresh.items);
            self.state_count = end;
            self.generated = std.math.add(u64, self.generated, chunk.generated) catch
                return error.Bail;
        }

        fn expand(self: *Self, id: u32) ExpandError!void {
            assert(id < self.workers);
            const chunk = &self.chunks[id];
            assert(chunk.source_end <= self.state_count);
            var emitter: Emitter = .{
                .engine = self,
                .chunk = chunk,
                .source = chunk.source_start,
                .mode = if (self.atomic_bitmap()) .atomic else .scatter,
            };
            const fast = self.bitmap_fast();
            const quotient = self.has_quotient();
            while (emitter.source < chunk.source_end) : (emitter.source += 1) {
                const generated_before = chunk.generated;
                const distinct_before = chunk.fresh.items.len;
                const state = self.states[emitter.source];
                emitter.current = state;
                if (!fast) {
                    emitter.current_key = if (quotient) try self.state_key(state) else state;
                }
                const emitted = if (fast)
                    ir.successors(Word, self.model, state, &emitter, Emitter.emit_bitmap(true).emit)
                else
                    ir.successors(Word, self.model, state, &emitter, Emitter.emit);
                emitted catch |err| {
                    if (emitter.out_of_memory) return error.OutOfMemory;
                    return if (chunk.scatter_full) error.ScatterFull else err;
                };
                if (self.check_deadlock and chunk.generated == generated_before) return error.Bail;
                if (emitter.mode == .atomic) {
                    const fresh = chunk.fresh.items.len - distinct_before;
                    self.outdegree[emitter.source] = @intCast(fresh);
                }
            }
            if (emitter.mode == .scatter) self.partition(chunk);
        }

        fn shard_for(self: *const Self, hash: u32) u32 {
            assert(std.math.isPowerOfTwo(self.workers));
            assert(self.workers <= workers_max);
            return (hash >> 29) & (self.workers - 1);
        }

        fn partition(self: *const Self, chunk: *Chunk) void {
            assert(chunk.len <= chunk.candidates.len);
            assert(chunk.len <= chunk.radix.len);
            var counts: [workers_max]u32 = @splat(0);
            for (chunk.candidates[0..chunk.len]) |*candidate| {
                counts[self.shard_for(candidate.hash)] += 1;
            }
            chunk.offsets[0] = 0;
            for (0..self.workers) |id| chunk.offsets[id + 1] = chunk.offsets[id] + counts[id];
            assert(chunk.offsets[self.workers] == chunk.len);
            var next = chunk.offsets;
            for (chunk.candidates[0..chunk.len], 0..) |*candidate, index| {
                const id = self.shard_for(candidate.hash);
                chunk.radix[next[id]] = @intCast(index);
                next[id] += 1;
            }
        }

        fn merge(self: *Self, id: u32) !void {
            assert(id < self.workers);
            assert(self.workers > 1);
            for (self.chunks[0..self.workers]) |*chunk| {
                var cursor = chunk.offsets[id];
                const end = chunk.offsets[id + 1];
                while (cursor < end) {
                    const len = @min(end - cursor, batch_capacity);
                    try self.merge_batch(id, chunk, chunk.radix[cursor..][0..len]);
                    cursor += len;
                }
            }
        }

        fn merge_batch(self: *Self, id: u32, chunk: *Chunk, indices: []const u32) !void {
            assert(id < self.workers);
            assert(indices.len <= batch_capacity);
            if (self.direct == null) {
                for (indices[0..@min(indices.len, prefetch_distance)]) |index| {
                    self.shards[id].prefetch(chunk.candidates[index].hash);
                }
            }
            for (indices, 0..) |index, position| {
                const next = position + prefetch_distance;
                if (self.direct == null and next < indices.len) {
                    self.shards[id].prefetch(chunk.candidates[indices[next]].hash);
                }
                const candidate = &chunk.candidates[index];
                const key = if (self.has_quotient())
                    chunk.keys[index]
                else
                    candidate.transition.state;
                candidate.probe = try self.probe(id, candidate, key, true);
                if (candidate.probe.fresh) try self.check_candidate(candidate.transition, false);
            }
        }

        fn check_candidate(self: *const Self, transition: Transition, initial: bool) Bail!void {
            assert(self.model.total_bits < Ops.bits);
            assert(!Ops.eql(transition.state, Ops.empty));
            if (initial) return ir.check_initial(Word, self.model, transition.state);
            return ir.check_successor(Word, self.model, transition);
        }

        fn probe(
            self: *Self,
            id: u32,
            candidate: *const Candidate,
            key: Word,
            parallel: bool,
        ) !Probe {
            assert(id < self.workers);
            assert(self.shard_for(candidate.hash) == id);
            if (self.direct) |*direct| {
                const slot: u32 = @intCast(Ops.get_field(
                    candidate.transition.state,
                    0,
                    self.model.total_bits,
                ));
                return .{ .slot = slot, .fresh = try direct.insert(slot, parallel) };
            }
            return self.shards[id].insert_growing(
                self.gpa,
                key,
                candidate.hash,
                if (parallel) &self.alloc_lock else null,
            );
        }

        fn append_serial(self: *Self, transition: Transition, source: u32) !void {
            const initial = source == invalid_id;
            assert(initial == (self.depth == 0));
            assert(initial or source < self.state_count);
            try self.check_candidate(transition, initial);
            const id = self.state_count;
            if (id == self.states.len) try self.ensure_states(id + 1);
            self.states[id] = transition.state;
            self.state_count = id + 1;
            if (initial) {
                self.init_count += 1;
            } else {
                self.outdegree[source] += 1;
            }
        }

        fn insert_serial(self: *Self, value_: Candidate, key: Word) !void {
            var candidate = value_;
            const initial = candidate.source == invalid_id;
            assert(initial == (self.depth == 0));
            assert(!initial or self.state_count == self.init_count);
            const shard = self.shard_for(candidate.hash);
            if (self.graph == null) {
                assert(self.direct == null);
                const probe_ = try self.shards[shard].insert_growing(
                    self.gpa,
                    key,
                    candidate.hash,
                    null,
                );
                if (probe_.fresh) try self.append_serial(candidate.transition, candidate.source);
                return;
            }
            candidate.probe = try self.probe(shard, &candidate, key, false);
            if (candidate.probe.fresh) {
                try self.check_candidate(candidate.transition, initial);
                if (!initial) self.outdegree[candidate.source] += 1;
            }
            try self.record_candidate(&candidate, key, initial);
        }

        fn record_candidate(
            self: *Self,
            candidate: *const Candidate,
            key: Word,
            initial: bool,
        ) !void {
            assert(initial or candidate.source < self.state_count);
            assert(!initial or candidate.source == invalid_id);
            const target = if (candidate.probe.fresh)
                try self.commit_state(candidate, key, initial)
            else if (!initial and self.graph != null)
                self.state_id(candidate, key)
            else
                return;
            if (!initial) {
                if (self.graph) |*graph| {
                    const action_id: i32 = @intCast(candidate.transition.action_id);
                    try graph.append_edge(self.gpa, self.edge_cap, target, action_id);
                }
            }
        }

        fn commit(self: *Self, chunk: *const Chunk) !void {
            assert(chunk.len <= chunk.candidates.len);
            assert(chunk.source_end <= self.state_count);
            self.generated = std.math.add(u64, self.generated, chunk.generated) catch
                return error.Bail;
            const quotient = self.has_quotient();
            var cursor: u32 = 0;
            var source = chunk.source_start;
            while (source < chunk.source_end) : (source += 1) {
                const before = self.state_count;
                while (cursor < chunk.len and chunk.candidates[cursor].source == source) {
                    const key = if (quotient)
                        chunk.keys[cursor]
                    else
                        chunk.candidates[cursor].transition.state;
                    try self.record_candidate(&chunk.candidates[cursor], key, false);
                    cursor += 1;
                }
                assert(self.state_count >= before);
                self.outdegree[source] = self.state_count - before;
                if (self.graph) |*graph| graph.offsets[source + 1] = graph.edge_count;
            }
            assert(cursor == chunk.len);
        }

        fn ensure_states(self: *Self, needed: u32) !void {
            assert(self.states.len <= self.state_cap);
            assert(needed >= self.state_count);
            if (needed <= self.states.len) return;
            if (needed > self.state_cap) return error.Bail;
            const cap = @min(self.state_cap, @max(needed, 2 * @as(u32, @intCast(self.states.len))));
            self.states = try self.gpa.realloc(self.states, cap);
            self.outdegree = try self.gpa.realloc(self.outdegree, cap);
            if (self.graph) |*graph| try graph.grow_states(self.gpa, cap);
        }

        fn commit_state(self: *Self, candidate: *const Candidate, key: Word, initial: bool) !u32 {
            assert(candidate.probe.fresh);
            assert(initial == (candidate.source == invalid_id));
            const id = self.state_count;
            try self.ensure_states(id + 1);
            assert(id < uncommitted);
            self.states[id] = candidate.transition.state;
            self.state_count += 1;
            if (self.graph) |*graph| {
                self.save_id(candidate, key, id);
                graph.parent[id] = candidate.source;
                graph.level[id] = self.depth + 1;
                graph.in_act[id] = if (initial) -1 else @intCast(candidate.transition.action_id);
                if (initial) graph.init_indices[self.init_count] = id;
            }
            self.init_count += @intFromBool(initial);
            return id;
        }

        fn save_id(self: *Self, candidate: *const Candidate, key: Word, id: u32) void {
            assert(self.graph != null and candidate.probe.fresh);
            assert(id < self.state_count);
            if (self.direct != null) {
                self.direct_ids[candidate.probe.slot] = id;
            } else {
                const shard = &self.shards[self.shard_for(candidate.hash)];
                const slot = shard.find(key, candidate.hash);
                assert(slot < shard.ids.len and shard.ids[slot] == uncommitted);
                shard.ids[slot] = id;
            }
        }

        fn state_id(self: *const Self, candidate: *const Candidate, key: Word) u32 {
            assert(!candidate.probe.fresh);
            assert(self.graph != null);
            const id = if (self.direct != null)
                self.direct_ids[candidate.probe.slot]
            else id: {
                const shard = &self.shards[self.shard_for(candidate.hash)];
                const slot = shard.find(key, candidate.hash);
                assert(slot < shard.ids.len);
                break :id shard.ids[slot];
            };
            assert(id < self.state_count);
            return id;
        }
    };
}

fn outdegree_stats(counts: []u32) types.OutdegreeStats {
    if (counts.len == 0) return .{};
    assert(counts.len <= state_capacity_max);
    var histogram: [64]u32 = @splat(0);
    var total: u64 = 0;
    var min: u32 = std.math.maxInt(u32);
    var max: u32 = 0;
    for (counts) |count| {
        total += count;
        min = @min(min, count);
        max = @max(max, count);
        if (count < histogram.len) histogram[count] += 1;
    }
    const percentile = (counts.len * 95 + 99) / 100 - 1;
    assert(percentile < counts.len);
    return .{
        .min = min,
        .avg = @intCast((total + counts.len / 2) / counts.len),
        .p95 = outdegree_percentile(counts, &histogram, percentile),
        .max = max,
    };
}

fn outdegree_percentile(counts: []u32, histogram: []const u32, rank: usize) u32 {
    assert(histogram.len > 0);
    assert(rank < counts.len);
    var before: usize = 0;
    for (histogram, 0..) |frequency, i| {
        before += frequency;
        if (before > rank) return @intCast(i);
    }
    // Only the tail can contain values outside the small fixed histogram.
    var len: usize = 0;
    for (counts) |count| {
        if (count < histogram.len) continue;
        counts[len] = count;
        len += 1;
    }
    assert(before + len == counts.len);
    std.sort.heap(u32, counts[0..len], {}, std.sort.asc(u32));
    return counts[rank - before];
}

test "direct bit set inserts across buckets and rejects out-of-domain keys" {
    const gpa = std.testing.allocator;
    var set = try DirectBitSet.init(gpa, 7);
    defer set.deinit(gpa);
    try std.testing.expect(try set.insert(63, false));
    try std.testing.expect(try set.insert(64, true));
    try std.testing.expect(try set.insert(65, true));
    try std.testing.expect(!try set.insert(63, true));
    try std.testing.expect(!try set.insert(64, false));
    try std.testing.expectError(error.Bail, set.insert(128, true));
    try std.testing.expectError(error.Bail, DirectBitSet.init(gpa, 23));
}

test "direct mixed BFS preserves duplicate edges, action ids and shortest parents" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const ops = [_]ir.BytecodeOp(Word){
        .{ .read_bit = 0 },
        .bool_not,
        .guard_bail_if_false,
        .{ .or_bit = 0 },
        .emit_state,
    };
    const model: ir.CompiledModel(Word) = .{
        .total_bits = 1,
        .init_states = &.{ 0, 0 },
        .ops = &ops,
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 1, 0, 0, 0 },
            .write_sets = &.{ 1, 0, 0, 0 },
            .action_ids = &.{ 5, 0, 0, 0 },
            .inv_masks = &.{ ir.all_invariants, 0, 0, 0 },
        },
        .det_actions = &.{.{ .ops = .{ .len = ops.len }, .action_id = 7 }},
    };
    var result = try run(Word, gpa, &model, .{ .check = .{ .record_graph = true } });
    defer result.deinit(gpa);
    const graph = result.graph.?;
    try std.testing.expectEqualSlices(Word, &.{ 0, 1 }, result.all_states);
    try std.testing.expectEqualSlices(u32, &.{0}, graph.init_indices);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3 }, graph.offsets);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 1 }, graph.edges);
    try std.testing.expectEqualSlices(i32, &.{ 5, 7, 5 }, graph.edge_acts);
    try std.testing.expectEqualSlices(u32, &.{ invalid_id, 0 }, graph.parent);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, graph.level);
    try std.testing.expectEqualSlices(i32, &.{ -1, 5 }, graph.in_act);
    try std.testing.expectEqual(@as(u64, 5), result.stats.generated);
    try std.testing.expectEqual(@as(u64, 2), result.stats.init_generated);
    try std.testing.expectEqual(@as(u32, 2), result.stats.depth);
}

fn parallel_model(comptime Word: type, total_bits: u32) !void {
    assert(total_bits >= 11);
    assert(total_bits < ir.PackedOps(Word).bits);
    const Ops = ir.PackedOps(Word);
    const ops = [_]ir.BytecodeOp(Word){
        // Init emits consecutive keys, exercising repeated flushes of the initial slab.
        .{ .push = 0 },
        .{ .push = 1023 },
        .{ .loop_int = .{ .mode = .emit, .slot = 0, .end = 9 } },
        .{ .load_local = 0 },
        .{ .assign_field = .{ .offset = 0, .width = 11 } },
        .{ .push = 0 },
        .{ .assign_field = .{ .offset = 11, .width = @intCast(total_bits - 11) } },
        .emit_state,
        .loop_end,
    };
    const model: ir.CompiledModel(Word) = .{
        .total_bits = total_bits,
        .init_ops = .{ .len = ops.len },
        .ops = &ops,
        .bit_rules = .{
            .len = 3,
            .guard_masks = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .guard_vals = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .write_keeps = &.{ Ops.low_mask(10), Ops.low_mask(10), Ops.zero, Ops.zero },
            .write_sets = &.{ Ops.set_bit(Ops.zero, 10), Ops.zero, Ops.zero, Ops.zero },
            .action_ids = &.{ 4, 5, 6, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    try parallel_compare(Word, &model);
}

fn parallel_compare(comptime Word: type, model: *const ir.CompiledModel(Word)) !void {
    const gpa = std.testing.allocator;
    assert(model.total_bits < ir.PackedOps(Word).bits);
    assert(model.bit_rules.len == 3);
    const options: Options = .{
        .check = .{ .record_graph = true },
        .state_capacity = 4096,
        .scatter_capacity = 128,
    };
    var serial = try run(Word, gpa, model, options);
    defer serial.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 7168), serial.stats.generated);
    try std.testing.expectEqual(@as(u64, 2048), serial.stats.distinct);
    try std.testing.expectEqual(@as(u32, 2), serial.stats.depth);
    for ([_]u32{ 4, 8 }) |workers| {
        var parallel_options = options;
        parallel_options.check.workers = workers;
        var parallel = try run(Word, gpa, model, parallel_options);
        defer parallel.deinit(gpa);
        try std.testing.expectEqualDeep(serial.stats, parallel.stats);
        try std.testing.expectEqualDeep(serial.all_states, parallel.all_states);
        try std.testing.expectEqualDeep(serial.graph.?, parallel.graph.?);
    }
    if (model.total_bits <= direct_bits_max) {
        var no_graph = options;
        no_graph.check.record_graph = false;
        no_graph.check.workers = 4;
        var direct = try run(Word, gpa, model, no_graph);
        defer direct.deinit(gpa);
        try std.testing.expectEqualDeep(serial.stats, direct.stats);
        try std.testing.expectEqual(@as(usize, 0), direct.all_states.len);
        try std.testing.expect(direct.graph == null);
    }
}

test "radix shards preserve deterministic BFS on hash and atomic direct backends" {
    try parallel_model(u64, 23);
    try parallel_model(u32, 11);
}

fn wide_graph(comptime Word: type) !void {
    const Ops = ir.PackedOps(Word);
    const key = Ops.set_bit(Ops.zero, Ops.bits - 2);
    const gpa = std.testing.allocator;
    assert(!Ops.eql(key, Ops.zero));
    assert(!Ops.eql(key, Ops.empty));
    const model: ir.CompiledModel(Word) = .{
        .total_bits = Ops.bits - 1,
        .init_states = &.{ key, Ops.zero, key },
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .guard_vals = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .write_keeps = &.{ Ops.zero, Ops.zero, Ops.zero, Ops.zero },
            .write_sets = &.{ key, Ops.zero, Ops.zero, Ops.zero },
            .action_ids = &.{ 0, 0, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    const options: Options = .{ .check = .{ .record_graph = true }, .state_capacity = 4 };
    var result = try run(Word, gpa, &model, options);
    defer result.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 5), result.stats.generated);
    try std.testing.expectEqualDeep(@as([]const Word, &.{ key, Ops.zero }), result.all_states);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0 }, result.graph.?.edges);
}

test "wide hash exploration keeps high bits in rule evaluation and identity" {
    try wide_graph(u128);
    try wide_graph([4]u64);
    try wide_graph([8]u64);
}

test "BFS bails on deadlock, overflow, invalid domains and partial assignments" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const ops = [_]ir.BytecodeOp(Word){
        .{ .push = std.math.maxInt(i32) },
        .{ .push = 1 },
        .int_add,
        .{ .assign_field = .{ .offset = 0, .width = 2 } },
        .emit_state,
        .{ .or_bit = 0 },
        .emit_state,
    };
    var model: ir.CompiledModel(Word) = .{ .total_bits = 2, .init_states = &.{0}, .ops = &ops };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.det_actions = &.{.{ .ops = .{ .len = 5 }, .action_id = 0 }};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.det_actions = &.{.{ .ops = .{ .start = 5, .len = 2 }, .action_id = 0 }};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.init_states = &.{3};
    model.state_fields = &.{.{ .offset = 0, .width = 2, .max_code = 2 }};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
}

test "successor invariants also run on states excluded by constraints" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const ops = [_]ir.BytecodeOp(Word){
        .{ .or_bit = 0 },
        .emit_state,
        .{ .read_bit = 0 },
        .bool_not,
        .{ .push = 1 },
    };
    var model: ir.CompiledModel(Word) = .{
        .total_bits = 1,
        .init_states = &.{0},
        .ops = &ops,
        .det_actions = &.{.{ .ops = .{ .len = 2 }, .action_id = 0 }},
        .constraints = .{ .start = 2, .len = 2 },
        .invariants = &.{ .{ .start = 4, .len = 1 }, .{ .start = 2, .len = 2 } },
        .action_inv_indices = &.{.{ .len = 1 }},
        .inv_indices = &.{1},
    };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.constraints = null;
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
    model.invariants = &.{};
    model.action_inv_indices = &.{};
    model.implied_inits = &.{.{ .start = 2, .len = 2 }};
    model.init_states = &.{1};
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{}));
}

test "parallel invariant bailout joins workers and releases graph storage" {
    const Word = u64;
    const gpa = std.testing.allocator;
    var inits: [512]Word = undefined;
    for (&inits, 0..) |*state, index| state.* = index;
    const model: ir.CompiledModel(Word) = .{
        .total_bits = 23,
        .init_states = &inits,
        .ops = &.{ .{ .read_bit = 9 }, .bool_not },
        .invariants = &.{.{ .len = 2 }},
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 511, 0, 0, 0 },
            .write_sets = &.{ 512, 0, 0, 0 },
            .action_ids = &.{ 0, 0, 0, 0 },
            .inv_masks = &.{ 1, 0, 0, 0 },
        },
    };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{
        .check = .{ .workers = 4, .record_graph = true },
        .state_capacity = 2048,
    }));
}

test "state and graph capacity limits bail cleanly" {
    const Word = u32;
    const gpa = std.testing.allocator;
    const model: ir.CompiledModel(Word) = .{
        .total_bits = 1,
        .init_states = &.{0},
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .write_keeps = &.{ 0, 0, 0, 0 },
            .write_sets = &.{ 1, 0, 0, 0 },
            .action_ids = &.{ 0, 0, 0, 0 },
            .inv_masks = &.{ 0, 0, 0, 0 },
        },
    };
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{ .state_capacity = 1 }));
    try std.testing.expectError(error.Bail, run(Word, gpa, &model, .{
        .check = .{ .record_graph = true },
        .edge_capacity = 1,
    }));
}

test "growing indexed hash shards retain assigned state ids" {
    const gpa = std.testing.allocator;
    var table = try StaticHashSet(u64).init(gpa, 1);
    defer table.deinit(gpa);
    for (0..256) |i| {
        const key: u64 = i * 8191;
        const hash = ir.hash_word(u64, key);
        const probe_ = try table.insert_growing(gpa, key, hash, null);
        try std.testing.expect(probe_.fresh);
        table.ids[probe_.slot] = @intCast(i);
    }
    for (0..256) |i| {
        const key: u64 = i * 8191;
        const slot = table.find(key, ir.hash_word(u64, key));
        try std.testing.expectEqual(@as(u32, @intCast(i)), table.ids[slot]);
    }
    try std.testing.expectEqual(@as(u32, 256), table.count);
}

test "static hash collisions retain slots and report saturation" {
    const Word = [4]u64;
    const gpa = std.testing.allocator;
    var table = try StaticHashSet(Word).init(gpa, 1);
    defer table.deinit(gpa);
    const hash = table.mask;
    for (0..8) |index| {
        const key: Word = .{ @intCast(index), 0, 0, 1 };
        const inserted = try table.insert(key, hash);
        try std.testing.expect(inserted.fresh);
        try std.testing.expectEqual((hash + @as(u32, @intCast(index))) & hash, inserted.slot);
        const duplicate = try table.insert(key, hash);
        try std.testing.expect(!duplicate.fresh);
        try std.testing.expectEqual(inserted.slot, duplicate.slot);
    }
    try std.testing.expectError(error.Bail, table.insert(.{ 8, 0, 0, 1 }, hash));
    try std.testing.expectError(error.Bail, table.insert(ir.PackedOps(Word).empty, hash));
    try std.testing.expectEqual(@as(u32, 8), table.count);
}
