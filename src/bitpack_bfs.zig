const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const types = @import("types.zig");

const Bail = ir.Bail;
const ExpandError = Bail || error{ScatterFull};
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
const expand_grain: u32 = 128;
const uncommitted: u32 = invalid_id - 1;

pub const Options = struct {
    check: types.CheckOptions = .{},
    /// Zero picks a capacity from the packed domain size, capped at 65536 states.
    /// A run which exceeds its capacity returns Bail for the general engine.
    state_capacity: u32 = 0,
    /// Zero reserves eight edges per estimated state when recording a graph.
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

    pub fn insert(self: *DirectBitSet, key: u32, parallel: bool) Bail!bool {
        if (key >= self.domain_size) return error.Bail;
        assert(key / 64 < self.buckets.len);
        const bucket = &self.buckets[key / 64];
        const bit = @as(u64, 1) << @as(u6, @truncate(key));
        assert(@popCount(bit) == 1);
        if (parallel) return @atomicRmw(u64, bucket, .Or, bit, .monotonic) & bit == 0;
        const fresh = bucket.* & bit == 0;
        bucket.* |= bit;
        return fresh;
    }
};

const Probe = struct { slot: u32, fresh: bool };

// The factory is comptime-only. Its methods count individually in the style checker.
pub noinline fn StaticHashSet(comptime Word: type) type {
    return struct {
        const Self = @This();
        const Ops = ir.PackedOps(Word);

        keys: []Word,
        ids: []u32,
        mask: u32,
        count: u32 = 0,

        pub fn init(gpa: Allocator, estimate: u32) !Self {
            if (estimate == 0 or estimate > state_capacity_max) return error.Bail;
            assert(estimate * 2 <= state_capacity_max * 2);
            const size = try std.math.ceilPowerOfTwo(u32, @max(16, estimate * 2));
            const keys = try gpa.alloc(Word, size);
            errdefer gpa.free(keys);
            const ids = try gpa.alloc(u32, size);
            @memset(keys, Ops.empty);
            assert(std.math.isPowerOfTwo(size));
            return .{ .keys = keys, .ids = ids, .mask = size - 1 };
        }

        pub fn deinit(self: *Self, gpa: Allocator) void {
            assert(self.keys.len == self.ids.len);
            assert(self.keys.len == @as(u64, self.mask) + 1);
            gpa.free(self.ids);
            gpa.free(self.keys);
            self.* = undefined;
        }

        pub fn insert(self: *Self, key: Word, hash: u32) Bail!Probe {
            if (Ops.eql(key, Ops.empty)) return error.Bail;
            assert(self.keys.len == @as(u64, self.mask) + 1);
            assert(self.count <= self.keys.len / 2);
            var slot = hash & self.mask;
            var probes: u32 = 0;
            while (probes <= self.mask) : (probes += 1) {
                if (Ops.eql(self.keys[slot], key)) return .{ .slot = slot, .fresh = false };
                if (Ops.eql(self.keys[slot], Ops.empty)) {
                    if (self.count == self.keys.len / 2) return error.Bail;
                    self.keys[slot] = key;
                    self.ids[slot] = uncommitted;
                    self.count += 1;
                    return .{ .slot = slot, .fresh = true };
                }
                slot = (slot + 1) & self.mask;
            }
            unreachable;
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
        assert(self.parent.len + 1 == self.offsets.len);
        gpa.free(self.init_indices);
        gpa.free(self.in_act);
        gpa.free(self.level);
        gpa.free(self.parent);
        gpa.free(self.edge_acts);
        gpa.free(self.edges);
        gpa.free(self.offsets);
        self.* = undefined;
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
            assert(self.stats.distinct == self.all_states.len);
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
    const domain_estimate = @as(u32, 1) << @intCast(@min(total_bits, 16));
    const requested = if (options.state_capacity == 0) domain_estimate else options.state_capacity;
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
            offsets: [workers_max + 1]u32 = undefined,
            len: u32 = 0,
            source_start: u32 = 0,
            source_end: u32 = 0,
            generated: u64 = 0,
            expand_error: ?ExpandError = null,
            scatter_full: bool = false,
            merge_failed: bool = false,
        };

        const Emitter = struct {
            engine: *Self,
            chunk: *Chunk,
            source: u32,

            fn emit(self: *Emitter, transition: Transition) Bail!void {
                const engine = self.engine;
                const chunk = self.chunk;
                assert(chunk.len <= chunk.candidates.len);
                const is_init = self.source == invalid_id;
                assert(is_init or self.source < engine.state_count);
                if (is_init and chunk.len == chunk.candidates.len) try engine.flush_initial();
                chunk.generated = std.math.add(u64, chunk.generated, 1) catch return error.Bail;
                try ir.validate_state(Word, engine.model, transition.state);
                if (engine.model.constraints) |constraint| {
                    if (!try ir.eval_predicate(Word, engine.model, transition.state, constraint)) {
                        if (is_init) {
                            try ir.check_initial(Word, engine.model, transition.state);
                        } else {
                            try ir.check_successor(Word, engine.model, transition);
                        }
                        return;
                    }
                }
                if (chunk.len == chunk.candidates.len) {
                    assert(!is_init);
                    chunk.scatter_full = true;
                    return error.Bail;
                }
                assert(chunk.len < chunk.candidates.len);
                chunk.candidates[chunk.len] = .{
                    .transition = transition,
                    .hash = ir.hash_word(Word, transition.state),
                    .source = self.source,
                };
                chunk.len += 1;
            }
        };

        model: *const Model,
        workers: u32,
        check_deadlock: bool,
        states: []Word,
        outdegree: []u32,
        state_count: u32 = 0,
        init_count: u32 = 0,
        depth: u32 = 0,
        generated: u64 = 0,
        init_generated: u64 = 0,
        graph: ?GraphStorage = null,
        direct: ?DirectBitSet = null,
        direct_ids: []u32 = &.{},
        shards: [workers_max]HashSet = undefined,
        shard_count: u32 = 0,
        chunks: [workers_max]Chunk = undefined,
        candidates: []Candidate,
        radix: []u32,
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
            const states = try gpa.dupe(Word, engine.states[0..engine.state_count]);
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
            const states = try gpa.alloc(Word, state_cap);
            errdefer gpa.free(states);
            const outdegree = try gpa.alloc(u32, state_cap);
            errdefer gpa.free(outdegree);
            const candidates = try gpa.alloc(Candidate, workers * scratch);
            errdefer gpa.free(candidates);
            const radix = try gpa.alloc(u32, workers * scratch);
            errdefer gpa.free(radix);
            self.* = .{
                .model = model,
                .workers = workers,
                .check_deadlock = options.check.check_deadlock,
                .states = states,
                .outdegree = outdegree,
                .candidates = candidates,
                .radix = radix,
                .start = SpinBarrier.init(workers),
                .expanded = SpinBarrier.init(workers),
                .merged = SpinBarrier.init(workers),
            };
            for (0..workers) |id| {
                self.chunks[id] = .{
                    .candidates = candidates[id * scratch ..][0..scratch],
                    .radix = radix[id * scratch ..][0..scratch],
                };
            }
            errdefer self.deinit_seen(gpa);
            try self.init_seen(gpa, options.check.record_graph);
            if (options.check.record_graph) {
                const requested = options.edge_capacity;
                const edges = if (requested == 0)
                    @min(state_cap * 8, edge_capacity_max)
                else
                    requested;
                if (edges > edge_capacity_max) return error.Bail;
                self.graph = try GraphStorage.init(gpa, state_cap, edges);
            }
        }

        fn init_seen(self: *Self, gpa: Allocator, indexed: bool) !void {
            assert(self.shard_count == 0);
            assert(self.states.len <= state_capacity_max);
            if (self.model.total_bits <= direct_bits_max) {
                self.direct = try DirectBitSet.init(gpa, self.model.total_bits);
                if (indexed) self.direct_ids = try gpa.alloc(u32, self.direct.?.domain_size);
                return;
            }
            // Power-of-two tables retain headroom for moderately uneven radix partitions.
            const estimate: u32 = @intCast((self.states.len + self.workers - 1) / self.workers);
            const headroom = @min(state_capacity_max, estimate + estimate / 4);
            while (self.shard_count < self.workers) : (self.shard_count += 1) {
                self.shards[self.shard_count] = try HashSet.init(gpa, headroom);
            }
        }

        fn deinit_seen(self: *Self, gpa: Allocator) void {
            assert(self.shard_count <= self.workers);
            assert(self.direct == null or self.shard_count == 0);
            for (self.shards[0..self.shard_count]) |*shard| shard.deinit(gpa);
            if (self.direct) |*direct| direct.deinit(gpa);
            gpa.free(self.direct_ids);
        }

        fn deinit(self: *Self, gpa: Allocator) void {
            assert(self.thread_count < self.workers);
            self.stop_threads();
            if (self.graph) |*graph| graph.deinit(gpa);
            self.deinit_seen(gpa);
            gpa.free(self.radix);
            gpa.free(self.candidates);
            gpa.free(self.outdegree);
            gpa.free(self.states);
            assert(self.thread_count == 0);
        }

        fn search(self: *Self) !void {
            assert(self.state_count == 0);
            assert(self.depth == 0);
            var init_emitter: Emitter = .{
                .engine = self,
                .chunk = &self.chunks[0],
                .source = invalid_id,
            };
            try ir.initial_states(Word, self.model, &init_emitter, Emitter.emit);
            try self.flush_initial();
            self.init_generated = self.generated;
            var level_start: u32 = 0;
            while (level_start < self.state_count) {
                const level_end = self.state_count;
                assert(level_end <= self.states.len);
                self.depth += 1;
                try self.search_level(level_start, level_end);
                level_start = level_end;
            }
        }

        fn search_level(self: *Self, first: u32, end: u32) !void {
            assert(first < end);
            assert(end <= self.state_count);
            const parallel = self.workers > 1 and end - first >= parallel_frontier_min;
            if (parallel and self.thread_count == 0) try self.start_threads();
            if (!parallel) self.stop_threads();
            const producers = if (parallel) self.workers else 1;
            var grain: u32 = expand_grain;
            var source = first;
            while (source < end) {
                const next = self.prepare_chunks(source, end, producers, grain);
                const result = if (parallel) self.process_parallel() else self.process_serial();
                result catch |err| {
                    if (err == error.Bail or grain == 1) return error.Bail;
                    // Expansion has made no visited or graph writes, so this block can retry.
                    grain /= 2;
                    continue;
                };
                source = next;
            }
        }

        fn prepare_chunks(self: *Self, first: u32, end: u32, producers: u32, grain: u32) u32 {
            assert(first < end and end <= self.state_count);
            assert(producers <= self.workers and grain > 0);
            var source = first;
            for (self.chunks[0..producers]) |*chunk| {
                chunk.source_start = source;
                source = @min(source + grain, end);
                chunk.source_end = source;
                chunk.len = 0;
                chunk.generated = 0;
                chunk.expand_error = null;
                chunk.scatter_full = false;
                chunk.merge_failed = false;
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
            if (self.expansion_ok()) {
                self.merge(id, self.workers, true) catch {
                    self.chunks[id].merge_failed = true;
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
                if (chunk.merge_failed) return error.Bail;
                if (chunk.expand_error) |err| switch (err) {
                    error.Bail => return error.Bail,
                    error.ScatterFull => scatter_full = true,
                };
            }
            if (scatter_full) return error.ScatterFull;
            for (self.chunks[0..self.workers]) |*chunk| try self.commit(chunk, false);
        }

        fn process_serial(self: *Self) ExpandError!void {
            assert(self.workers > 0);
            assert(self.chunks[0].source_start < self.chunks[0].source_end);
            try self.expand(0);
            for (0..self.workers) |id| try self.merge(@intCast(id), 1, false);
            try self.commit(&self.chunks[0], false);
        }

        fn flush_initial(self: *Self) Bail!void {
            assert(self.depth == 0);
            assert(self.state_count == self.init_count);
            const chunk = &self.chunks[0];
            self.partition(chunk);
            for (0..self.workers) |id| try self.merge(@intCast(id), 1, false);
            try self.commit(chunk, true);
            chunk.len = 0;
            chunk.generated = 0;
        }

        fn expand(self: *Self, id: u32) ExpandError!void {
            assert(id < self.workers);
            const chunk = &self.chunks[id];
            assert(chunk.source_end <= self.state_count);
            var emitter: Emitter = .{
                .engine = self,
                .chunk = chunk,
                .source = chunk.source_start,
            };
            while (emitter.source < chunk.source_end) : (emitter.source += 1) {
                const generated_before = chunk.generated;
                const state = self.states[emitter.source];
                ir.successors(Word, self.model, state, &emitter, Emitter.emit) catch |err| {
                    return if (chunk.scatter_full) error.ScatterFull else err;
                };
                if (self.check_deadlock and chunk.generated == generated_before) return error.Bail;
            }
            self.partition(chunk);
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

        fn merge(self: *Self, id: u32, producers: u32, parallel: bool) Bail!void {
            assert(id < self.workers);
            assert(producers > 0 and producers <= self.workers);
            for (self.chunks[0..producers]) |*chunk| {
                var cursor = chunk.offsets[id];
                const end = chunk.offsets[id + 1];
                while (cursor < end) {
                    const len = @min(end - cursor, batch_capacity);
                    try self.merge_batch(id, chunk, chunk.radix[cursor..][0..len], parallel);
                    cursor += len;
                }
            }
        }

        fn merge_batch(
            self: *Self,
            id: u32,
            chunk: *Chunk,
            indices: []const u32,
            parallel: bool,
        ) Bail!void {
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
                candidate.probe = try self.probe(id, candidate, parallel);
                if (candidate.probe.fresh) {
                    if (candidate.source == invalid_id) {
                        try ir.check_initial(Word, self.model, candidate.transition.state);
                    } else {
                        try ir.check_successor(Word, self.model, candidate.transition);
                    }
                }
            }
        }

        fn probe(self: *Self, id: u32, candidate: *const Candidate, parallel: bool) Bail!Probe {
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
            return self.shards[id].insert(candidate.transition.state, candidate.hash);
        }

        fn commit(self: *Self, chunk: *const Chunk, initial: bool) Bail!void {
            assert(chunk.len <= chunk.candidates.len);
            assert(chunk.source_end <= self.state_count);
            self.generated = std.math.add(u64, self.generated, chunk.generated) catch
                return error.Bail;
            if (initial) {
                for (chunk.candidates[0..chunk.len]) |*candidate| {
                    if (candidate.probe.fresh) _ = try self.commit_state(candidate, true);
                }
                return;
            }
            var cursor: u32 = 0;
            var source = chunk.source_start;
            while (source < chunk.source_end) : (source += 1) {
                const before = self.state_count;
                while (cursor < chunk.len and chunk.candidates[cursor].source == source) {
                    const candidate = &chunk.candidates[cursor];
                    if (self.graph) |*graph| {
                        if (graph.edge_count == graph.edges.len) return error.Bail;
                        const target = if (candidate.probe.fresh)
                            try self.commit_state(candidate, false)
                        else
                            self.state_id(candidate);
                        graph.edges[graph.edge_count] = target;
                        const action_id: i32 = @intCast(candidate.transition.action_id);
                        graph.edge_acts[graph.edge_count] = action_id;
                        graph.edge_count += 1;
                    } else if (candidate.probe.fresh) {
                        _ = try self.commit_state(candidate, false);
                    }
                    cursor += 1;
                }
                assert(self.state_count >= before);
                self.outdegree[source] = self.state_count - before;
                if (self.graph) |*graph| graph.offsets[source + 1] = graph.edge_count;
            }
            assert(cursor == chunk.len);
        }

        fn commit_state(self: *Self, candidate: *const Candidate, initial: bool) Bail!u32 {
            if (self.state_count == self.states.len) return error.Bail;
            assert(candidate.probe.fresh);
            assert(initial == (candidate.source == invalid_id));
            const id = self.state_count;
            assert(id < uncommitted);
            self.states[id] = candidate.transition.state;
            self.state_count += 1;
            if (self.graph) |*graph| {
                const slot = candidate.probe.slot;
                if (self.direct != null) {
                    self.direct_ids[slot] = id;
                } else {
                    const shard = &self.shards[self.shard_for(candidate.hash)];
                    assert(shard.ids[slot] == uncommitted);
                    shard.ids[slot] = id;
                }
                graph.parent[id] = candidate.source;
                graph.level[id] = self.depth + 1;
                graph.in_act[id] = if (initial) -1 else @intCast(candidate.transition.action_id);
                if (initial) graph.init_indices[self.init_count] = id;
            }
            self.init_count += @intFromBool(initial);
            return id;
        }

        fn state_id(self: *const Self, candidate: *const Candidate) u32 {
            assert(!candidate.probe.fresh);
            assert(self.graph != null);
            const slot = candidate.probe.slot;
            const id = if (self.direct != null)
                self.direct_ids[slot]
            else
                self.shards[self.shard_for(candidate.hash)].ids[slot];
            assert(id < self.state_count);
            return id;
        }
    };
}

fn outdegree_stats(counts: []u32) types.OutdegreeStats {
    if (counts.len == 0) return .{};
    assert(counts.len <= state_capacity_max);
    std.sort.heap(u32, counts, {}, std.sort.asc(u32));
    var total: u64 = 0;
    for (counts) |count| total += count;
    const percentile = (counts.len * 95 + 99) / 100 - 1;
    assert(percentile < counts.len);
    return .{
        .min = counts[0],
        .avg = @intCast((total + counts.len / 2) / counts.len),
        .p95 = counts[percentile],
        .max = counts[counts.len - 1],
    };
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
