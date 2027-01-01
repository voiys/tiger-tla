//! Deterministic multi-worker parallel runner for `-simulate -workers N`.
//!
//! Zero imports of `ast.zig`; gated on `build_options.enable_threads` so WASM/freestanding
//! builds emit zero `std.Thread` references. Master builds initial states, `PackedSim`, and
//! native JIT code once before spawning `n_workers - 1` threads (+ worker 0 on the main thread).
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");
const eval = @import("eval.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");

const Sim = simulate.Sim;
const Error = simulate.Error;

const max_sim_workers: usize = 64;

/// Deterministic per-worker aril mix (worker 0 keeps the exact caller aril).
pub fn worker_aril(base_aril: u64, worker_idx: u32) u64 {
    assert(worker_idx < max_sim_workers);
    assert(worker_idx == 0 or (@as(u64, worker_idx) *% 0x9E37_79B9_7F4A_7C15) != 0);
    if (worker_idx == 0) return base_aril;
    const mix = (@as(u64, worker_idx) *% 0x9E37_79B9_7F4A_7C15) +% @as(u64, worker_idx);
    return base_aril ^ mix;
}

const WorkerSlot = struct {
    gpa: std.mem.Allocator align(64),
    master: *const Sim,
    stop_flag: *std.atomic.Value(bool),
    worker_idx: u32,
    trace_count: u64,
    env_storage: eval.ModelEnv = undefined,
    sim: Sim = undefined,
    initialized: bool = false,
    oom: bool = false,
    failure: ?types.CheckResult = null,
    completed: u64 = 0,
    generated: u64 = 0,
    depth_sum: u64 = 0,
    longest: u32 = 0,

    fn init_slot(self: *WorkerSlot) Error!void {
        assert(!self.initialized);
        assert(self.master.env.frozen);
        try eval.ModelEnv.init_worker(&self.env_storage, self.gpa, self.master.env);
        errdefer self.env_storage.deinit_worker();
        // Keep master's counterexample buffers untouched by worker threads.
        self.env_storage.ce_capture = false;
        self.env_storage.ce_rows = .empty;
        self.env_storage.ce_acts = .empty;
        self.sim = Sim.init_worker(
            self.gpa,
            self.master,
            &self.env_storage,
            self.worker_idx,
            self.stop_flag,
        );
        self.initialized = true;
    }

    fn deinit_slot(self: *WorkerSlot) void {
        assert(self.initialized or self.failure == null);
        if (self.failure) |*f| {
            f.deinit(self.gpa);
            self.failure = null;
        }
        if (!self.initialized) return;
        self.sim.deinit();
        self.env_storage.deinit_worker();
        self.initialized = false;
    }

    fn run(self: *WorkerSlot) void {
        assert(self.initialized);
        assert(self.sim.is_worker);
        var traces: u64 = 0;
        while (traces < self.trace_count and !self.stop_flag.load(.acquire)) : (traces += 1) {
            const res = self.sim.behaviour(traces) catch {
                self.oom = true;
                self.stop_flag.store(true, .release);
                break;
            };
            if (res) |r| {
                self.failure = r;
                self.stop_flag.store(true, .release);
                break;
            }
        }
        self.completed = self.sim.completed;
        self.generated = self.sim.generated;
        self.depth_sum = self.sim.depth_sum;
        self.longest = self.sim.longest;
    }
};

fn worker_thread_main(slot: *WorkerSlot) void {
    assert(slot.initialized);
    assert(slot.worker_idx > 0);
    slot.run();
}

/// Runs `total_traces` across `min(master.opts.workers, total_traces, 64)` deterministic
/// workers. Returns `null` if all behaviours passed, or the lowest-index worker's failure.
pub fn run_parallel(master: *Sim, total_traces: u64) Error!?types.CheckResult {
    assert(master.env.frozen);
    assert(total_traces >= 2);
    if (comptime !build_options.enable_threads) return null;
    const raw_w: usize = @intCast(@min(@as(u64, master.opts.workers), total_traces));
    const n_workers: usize = @min(raw_w, max_sim_workers);
    assert(n_workers >= 2);
    const gpa = master.gpa;
    const slots = try gpa.alloc(WorkerSlot, n_workers);
    defer {
        for (slots) |*sl| sl.deinit_slot();
        gpa.free(slots);
    }
    var stop_flag = std.atomic.Value(bool).init(false);
    try init_slots(gpa, master, slots, total_traces, &stop_flag);
    try spawn_and_join(gpa, slots);
    return merge_slots(master, slots);
}

fn init_slots(
    gpa: std.mem.Allocator,
    master: *const Sim,
    slots: []WorkerSlot,
    total_traces: u64,
    stop_flag: *std.atomic.Value(bool),
) Error!void {
    assert(slots.len >= 2);
    assert(slots.len <= max_sim_workers);
    const n_u64: u64 = slots.len;
    const base = total_traces / n_u64;
    const rem = total_traces % n_u64;
    for (slots, 0..) |*sl, w| {
        sl.* = .{
            .gpa = gpa,
            .master = master,
            .stop_flag = stop_flag,
            .worker_idx = @intCast(w),
            .trace_count = base + @intFromBool(@as(u64, w) < rem),
        };
    }
    for (slots) |*sl| try sl.init_slot();
}

fn spawn_and_join(gpa: std.mem.Allocator, slots: []WorkerSlot) Error!void {
    assert(slots.len >= 2);
    assert(slots[0].initialized);
    const threads = try gpa.alloc(?std.Thread, slots.len - 1);
    defer gpa.free(threads);
    @memset(threads, null);
    var spawned: usize = 0;
    for (slots[1..], 0..) |*sl, i| {
        threads[i] = std.Thread.spawn(.{}, worker_thread_main, .{sl}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => null,
        };
        if (threads[i] != null) spawned += 1;
    }
    // Worker 0 runs on the calling thread; any slot whose thread spawn failed runs sequentially.
    slots[0].run();
    for (slots[1..], 0..) |*sl, i| {
        if (threads[i] == null) sl.run();
    }
    for (threads) |th| {
        if (th) |t| t.join();
    }
    assert(spawned <= slots.len - 1);
}

fn merge_slots(master: *Sim, slots: []WorkerSlot) Error!?types.CheckResult {
    assert(slots.len >= 2);
    assert(master.env.frozen);
    var first_fail: ?types.CheckResult = null;
    errdefer if (first_fail) |*f| f.deinit(master.gpa);
    for (slots) |*sl| {
        if (sl.oom) return error.OutOfMemory;
        master.completed += sl.completed;
        master.generated += sl.generated;
        master.depth_sum += sl.depth_sum;
        master.longest = @max(master.longest, sl.longest);
        if (first_fail == null and sl.failure != null) {
            first_fail = sl.failure;
            sl.failure = null;
        }
    }
    return first_fail;
}
