//! Unified persistent worker thread pool shared across BFS, AOT, compact, and liveness.
//! Zero locks or mutexes: coordinates via per-helper ticket gates (keeping unused helpers
//! parked on subset dispatches) and a release/acquire `ThreadGate`. Single-thread no-op on WASM.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");
const dst_yield = @import("dst_yield.zig");
const plan = @import("plan.zig");
const spin_barrier = @import("spin_barrier.zig");

const Allocator = std.mem.Allocator;
const ThreadGate = spin_barrier.ThreadGate;

pub const is_single_thread_target: bool =
    builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding or
    !build_options.enable_threads;

pub const max_workers: u32 = plan.AotThresholds.workers_max;
pub const default_stack_size: usize = plan.AotThresholds.worker_stack_size;
pub const Error = error{OutOfMemory};
pub const JobFn = *const fn (ctx: *anyopaque, worker_id: u32) void;

pub const WorkerPool = if (is_single_thread_target) SinglePool else NativePool;

const SinglePool = struct {
    worker_count: u32 = 1,
    thread_count: u32 = 0,

    pub fn init(gpa: Allocator, count: u32, io: ?std.Io, stack_size: usize) Error!SinglePool {
        _ = gpa;
        _ = io;
        _ = stack_size;
        assert(count >= 1);
        assert(count <= max_workers);
        return .{ .worker_count = 1, .thread_count = 0 };
    }

    pub fn deinit(self: *SinglePool) void {
        assert(self.worker_count == 1);
        assert(self.thread_count == 0);
        self.* = undefined;
    }

    pub fn set_spin_limit(self: *SinglePool, limit: u32) void {
        _ = limit;
        assert(self.worker_count == 1);
    }

    pub fn ensure_threads(self: *SinglePool) Error!void {
        assert(self.worker_count == 1);
        assert(self.thread_count == 0);
    }

    pub fn ensure_threads_best_effort(self: *SinglePool) Error!u32 {
        assert(self.worker_count == 1);
        assert(self.thread_count == 0);
        return 1;
    }

    pub fn stop_threads(self: *SinglePool) void {
        assert(self.worker_count == 1);
        assert(self.thread_count == 0);
    }

    pub fn dispatch(self: *SinglePool, ctx: *anyopaque, job_fn: JobFn) void {
        assert(self.worker_count == 1);
        assert(self.thread_count == 0);
        job_fn(ctx, 0);
    }

    pub fn dispatch_subset(
        self: *SinglePool,
        ctx: *anyopaque,
        job_fn: JobFn,
        active_count: u32,
    ) void {
        _ = active_count;
        assert(self.worker_count == 1);
        assert(self.thread_count == 0);
        job_fn(ctx, 0);
    }
};

const HelperSlot = struct {
    ticket: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    waiters: std.atomic.Value(u32) = .init(0),
};

fn futex_wake_one(io_opt: ?std.Io, ptr: *const u32) void {
    assert(@intFromPtr(ptr) % @alignOf(u32) == 0);
    assert(comptime !is_single_thread_target);
    if (io_opt) |io| {
        io.futexWake(u32, ptr, 1);
    } else {
        var io_t: std.Io.Threaded = .init_single_threaded;
        io_t.io().futexWake(u32, ptr, 1);
    }
}

fn futex_wait_val(io_opt: ?std.Io, ptr: *const u32, expected: u32) void {
    assert(@intFromPtr(ptr) % @alignOf(u32) == 0);
    assert(comptime !is_single_thread_target);
    if (io_opt) |io| {
        io.futexWaitUncancelable(u32, ptr, expected);
    } else {
        var io_t: std.Io.Threaded = .init_single_threaded;
        io_t.io().futexWaitUncancelable(u32, ptr, expected);
    }
}

const StartIo = struct {
    io: ?std.Io = null,
};

const NativePool = struct {
    gpa: Allocator,
    worker_count: u32,
    stack_size: usize,
    spin_limit: u32 = 256,
    threads: []std.Thread = &.{},
    helpers: []align(std.atomic.cache_line) HelperSlot = &.{},
    thread_count: u32 = 0,
    io_owned: ?*std.Io.Threaded = null,
    start: StartIo = .{},
    stopping: bool = false,
    job_ctx: ?*anyopaque = null,
    job_fn: ?JobFn = null,
    thread_gate: std.atomic.Value(ThreadGate) align(std.atomic.cache_line) = .init(.pending),
    active_remaining: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    coord_waiters: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    pub fn init(gpa: Allocator, count: u32, io: ?std.Io, stack_size: usize) Error!NativePool {
        assert(count >= 1);
        assert(count <= max_workers);
        assert(stack_size >= 64 * 1024);
        var io_owned: ?*std.Io.Threaded = null;
        var real_io: ?std.Io = io;
        if (count > 1 and real_io == null) {
            const owned = try gpa.create(std.Io.Threaded);
            owned.* = .init(gpa, .{});
            io_owned = owned;
            real_io = owned.io();
        }
        errdefer if (io_owned) |owned| {
            owned.deinit();
            gpa.destroy(owned);
        };
        const threads: []std.Thread = if (count > 1)
            try gpa.alloc(std.Thread, count - 1)
        else
            &.{};
        errdefer if (threads.len > 0) gpa.free(threads);
        const helpers: []align(std.atomic.cache_line) HelperSlot = if (count > 1)
            try gpa.alignedAlloc(HelperSlot, .fromByteUnits(std.atomic.cache_line), count - 1)
        else
            &.{};
        for (helpers) |*h| h.* = .{};
        return .{
            .gpa = gpa,
            .worker_count = count,
            .stack_size = stack_size,
            .threads = threads,
            .helpers = helpers,
            .io_owned = io_owned,
            .start = .{ .io = real_io },
        };
    }

    pub fn deinit(self: *NativePool) void {
        assert(self.worker_count >= 1);
        assert(self.worker_count <= max_workers);
        assert(!self.stopping);
        self.stop_threads();
        if (self.helpers.len > 0) self.gpa.free(self.helpers);
        if (self.threads.len > 0) self.gpa.free(self.threads);
        if (self.io_owned) |owned| {
            owned.deinit();
            self.gpa.destroy(owned);
        }
        self.* = undefined;
    }

    pub fn set_spin_limit(self: *NativePool, limit: u32) void {
        assert(self.worker_count >= 1);
        assert(self.worker_count <= max_workers);
        self.spin_limit = limit;
    }

    pub fn ensure_threads(self: *NativePool) Error!void {
        _ = try self.spawn_threads(false);
    }

    /// Spawns up to `worker_count - 1` helpers, shrinking cleanly on OS thread-limit errors.
    /// Propagates `error.OutOfMemory` loudly after cancelling and joining spawned threads.
    pub fn ensure_threads_best_effort(self: *NativePool) Error!u32 {
        return self.spawn_threads(true);
    }

    fn spawn_threads(self: *NativePool, comptime best_effort: bool) Error!u32 {
        assert(self.worker_count >= 1);
        assert(self.worker_count <= max_workers);
        assert(!self.stopping);
        if (self.worker_count <= 1 or self.thread_count > 0) return self.worker_count;
        assert(self.worker_count <= self.threads.len + 1);
        self.thread_gate.store(.pending, .monotonic);
        for (self.helpers) |*h| h.* = .{};
        errdefer self.cancel_spawn();
        const cfg: std.Thread.SpawnConfig = .{ .stack_size = self.stack_size };
        while (self.thread_count + 1 < self.worker_count) : (self.thread_count += 1) {
            const id: u32 = self.thread_count + 1;
            self.threads[self.thread_count] = std.Thread.spawn(
                cfg,
                thread_main,
                .{ self, id },
            ) catch |err| {
                if (comptime !best_effort) return error.OutOfMemory;
                switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ThreadQuotaExceeded,
                    error.SystemResources,
                    error.LockedMemoryLimitExceeded,
                    error.Unexpected,
                    => break,
                }
            };
        }
        const active: u32 = self.thread_count + 1;
        self.worker_count = active;
        if (self.thread_count > 0) {
            dst_yield.yield_point(.pool_after_spawn);
            self.thread_gate.store(.running, .release);
        }
        assert(self.worker_count >= 1);
        return active;
    }

    fn cancel_spawn(self: *NativePool) void {
        assert(self.thread_count <= self.threads.len);
        dst_yield.yield_point(.pool_before_gate_cancel);
        self.thread_gate.store(.cancelled, .release);
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
    }

    fn wake_helper(self: *NativePool, h_idx: usize) void {
        assert(h_idx < self.helpers.len);
        assert(h_idx < self.thread_count);
        const sl = &self.helpers[h_idx];
        const next_t = sl.ticket.load(.monotonic) +% 1;
        sl.ticket.store(next_t, .seq_cst);
        dst_yield.yield_point(.barrier_after_store_gen);
        dst_yield.yield_point(.barrier_before_wake);
        if (sl.waiters.load(.seq_cst) != 0) futex_wake_one(self.start.io, &sl.ticket.raw);
    }

    fn wait_done(self: *NativePool) void {
        assert(self.worker_count > 1);
        assert(!self.stopping);
        var spins: u32 = 0;
        while (true) {
            const rem = self.active_remaining.load(.acquire);
            if (rem == 0) return;
            if (spins < self.spin_limit) {
                std.atomic.spinLoopHint();
                spins += 1;
                continue;
            }
            self.coord_waiters.store(1, .seq_cst);
            dst_yield.yield_point(.barrier_park_after_inc);
            const rem2 = self.active_remaining.load(.seq_cst);
            if (rem2 != 0) {
                dst_yield.yield_point(.barrier_park_before_wait);
                futex_wait_val(self.start.io, &self.active_remaining.raw, rem2);
            }
            dst_yield.yield_point(.barrier_park_before_dec);
            self.coord_waiters.store(0, .release);
        }
    }

    pub fn stop_threads(self: *NativePool) void {
        assert(self.worker_count >= 1);
        if (self.thread_count == 0) return;
        assert(self.thread_count + 1 == self.worker_count);
        assert(!self.stopping);
        self.stopping = true;
        for (0..self.thread_count) |h| self.wake_helper(h);
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
        self.stopping = false;
    }

    pub fn dispatch(self: *NativePool, ctx: *anyopaque, job_fn: JobFn) void {
        self.dispatch_subset(ctx, job_fn, self.worker_count);
    }

    /// Runs `job_fn` across workers `0 .. eff-1` (`eff = clamp(active_count, 1, worker_count)`).
    /// Helpers `eff .. worker_count-1` remain parked with zero wakeups or barrier traffic.
    pub fn dispatch_subset(
        self: *NativePool,
        ctx: *anyopaque,
        job_fn: JobFn,
        active_count: u32,
    ) void {
        assert(self.worker_count >= 1);
        assert(!self.stopping);
        assert(self.worker_count == 1 or self.thread_count + 1 == self.worker_count);
        const eff: u32 = @min(self.worker_count, @max(active_count, 1));
        if (eff <= 1) {
            job_fn(ctx, 0);
            return;
        }
        self.job_ctx = ctx;
        self.job_fn = job_fn;
        self.active_remaining.store(eff - 1, .release);
        for (0..eff - 1) |h| self.wake_helper(h);
        job_fn(ctx, 0);
        self.wait_done();
    }

    fn wait_helper_ticket(self: *NativePool, sl: *HelperSlot, my_ticket: u32) void {
        assert(self.worker_count > 1);
        assert(self.helpers.len > 0);
        var spins: u32 = 0;
        while (sl.ticket.load(.acquire) == my_ticket) {
            if (spins < self.spin_limit) {
                std.atomic.spinLoopHint();
                spins += 1;
                continue;
            }
            sl.waiters.store(1, .seq_cst);
            dst_yield.yield_point(.barrier_park_after_inc);
            if (sl.ticket.load(.seq_cst) == my_ticket) {
                dst_yield.yield_point(.barrier_park_before_wait);
                futex_wait_val(self.start.io, &sl.ticket.raw, my_ticket);
            }
            dst_yield.yield_point(.barrier_park_before_dec);
            sl.waiters.store(0, .release);
        }
    }

    fn thread_main(self: *NativePool, id: u32) void {
        assert(id > 0);
        while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
        dst_yield.yield_point(.pool_worker_after_gate);
        if (self.thread_gate.load(.acquire) == .cancelled) return;
        assert(id < self.worker_count);
        const sl = &self.helpers[id - 1];
        var my_ticket: u32 = 0;
        while (true) {
            dst_yield.yield_point(.pool_worker_before_start);
            self.wait_helper_ticket(sl, my_ticket);
            my_ticket +%= 1;
            if (self.stopping) return;
            self.job_fn.?(self.job_ctx.?, id);
            const prev = self.active_remaining.fetchSub(1, .seq_cst);
            assert(prev >= 1);
            if (prev == 1 and self.coord_waiters.load(.seq_cst) != 0) {
                futex_wake_one(self.start.io, &self.active_remaining.raw);
            }
        }
    }
};

const TestCtx = struct {
    round: u32 = 0,
    hits: []std.atomic.Value(u32),
};

fn test_job_cb(ctx_ptr: *anyopaque, id: u32) void {
    const ctx: *TestCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(id < ctx.hits.len);
    _ = ctx.hits[id].fetchAdd(ctx.round, .acq_rel);
}

test "WorkerPool: persistent dispatch across multiple rounds and clean shutdown" {
    const gpa = std.testing.allocator;
    const count: u32 = if (comptime is_single_thread_target) 1 else 4;
    var pool = try WorkerPool.init(gpa, count, null, default_stack_size);
    defer pool.deinit();
    try pool.ensure_threads();
    var hits: [4]std.atomic.Value(u32) = @splat(.init(0));
    var ctx: TestCtx = .{ .hits = hits[0..count] };
    var r: u32 = 1;
    while (r <= 8) : (r += 1) {
        ctx.round = r;
        pool.dispatch(@ptrCast(&ctx), test_job_cb);
    }
    for (hits[0..count]) |*h| {
        try std.testing.expectEqual(@as(u32, 36), h.load(.seq_cst));
    }
}

test "WorkerPool: subset dispatch keeps unused helpers parked and shuts down cleanly" {
    if (comptime is_single_thread_target) return;
    const gpa = std.testing.allocator;
    var pool = try WorkerPool.init(gpa, 4, null, default_stack_size);
    defer pool.deinit();
    pool.set_spin_limit(0);
    try pool.ensure_threads();
    var hits: [4]std.atomic.Value(u32) = @splat(.init(0));
    var ctx: TestCtx = .{ .round = 1, .hits = &hits };
    // Active subset 1 -> only worker 0 runs.
    pool.dispatch_subset(@ptrCast(&ctx), test_job_cb, 1);
    try std.testing.expectEqual(@as(u32, 1), hits[0].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 0), hits[1].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 0), hits[2].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 0), hits[3].load(.seq_cst));
    // Active subset 2 -> only workers 0 and 1 run; workers 2 and 3 stay parked.
    pool.dispatch_subset(@ptrCast(&ctx), test_job_cb, 2);
    try std.testing.expectEqual(@as(u32, 2), hits[0].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 1), hits[1].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 0), hits[2].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 0), hits[3].load(.seq_cst));
    // Full team dispatch -> all 4 workers run.
    pool.dispatch(@ptrCast(&ctx), test_job_cb);
    try std.testing.expectEqual(@as(u32, 3), hits[0].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 2), hits[1].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 1), hits[2].load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 1), hits[3].load(.seq_cst));
}

test "WorkerPool: best-effort spawn and single-worker mode" {
    const gpa = std.testing.allocator;
    var p1 = try WorkerPool.init(gpa, 1, null, default_stack_size);
    defer p1.deinit();
    try std.testing.expectEqual(@as(u32, 1), try p1.ensure_threads_best_effort());
    var hits: [1]std.atomic.Value(u32) = .{.init(0)};
    var ctx: TestCtx = .{ .round = 7, .hits = &hits };
    p1.dispatch(@ptrCast(&ctx), test_job_cb);
    try std.testing.expectEqual(@as(u32, 7), hits[0].load(.seq_cst));
}
