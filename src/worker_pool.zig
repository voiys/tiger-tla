//! Unified persistent worker thread pool shared across BFS, AOT, compact, and liveness.
//! Zero locks or mutexes: coordinates via `SpinBarrier` with a real persistent `std.Io`
//! and a release/acquire `ThreadGate`. Compiles to a single-thread no-op on WASM/freestanding.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");
const dst_yield = @import("dst_yield.zig");
const plan = @import("plan.zig");
const spin_barrier = @import("spin_barrier.zig");

const Allocator = std.mem.Allocator;
const SpinBarrier = spin_barrier.SpinBarrier;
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
};

const NativePool = struct {
    gpa: Allocator,
    worker_count: u32,
    stack_size: usize,
    threads: []std.Thread = &.{},
    thread_count: u32 = 0,
    io_owned: ?*std.Io.Threaded = null,
    stopping: bool = false,
    job_ctx: ?*anyopaque = null,
    job_fn: ?JobFn = null,
    thread_gate: std.atomic.Value(ThreadGate) align(std.atomic.cache_line) = .init(.pending),
    start: SpinBarrier,
    done: SpinBarrier,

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
        return .{
            .gpa = gpa,
            .worker_count = count,
            .stack_size = stack_size,
            .threads = threads,
            .io_owned = io_owned,
            .start = SpinBarrier.init(count, real_io),
            .done = SpinBarrier.init(count, real_io),
        };
    }

    pub fn deinit(self: *NativePool) void {
        assert(self.worker_count >= 1);
        assert(self.worker_count <= max_workers);
        assert(!self.stopping);
        self.stop_threads();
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
        self.start.spin_limit = limit;
        self.done.spin_limit = limit;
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
        assert(self.worker_count >= 1);
        assert(self.worker_count <= self.threads.len + 1);
        self.thread_gate.store(.pending, .monotonic);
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
        self.start.total = active;
        self.done.total = active;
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

    pub fn stop_threads(self: *NativePool) void {
        assert(self.worker_count >= 1);
        if (self.thread_count == 0) return;
        assert(self.thread_count + 1 == self.worker_count);
        assert(!self.stopping);
        self.stopping = true;
        self.start.wait();
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
        self.stopping = false;
    }

    pub fn dispatch(self: *NativePool, ctx: *anyopaque, job_fn: JobFn) void {
        assert(self.worker_count >= 1);
        assert(!self.stopping);
        assert(self.worker_count == 1 or self.thread_count + 1 == self.worker_count);
        self.job_ctx = ctx;
        self.job_fn = job_fn;
        if (self.worker_count > 1) {
            self.start.wait();
            job_fn(ctx, 0);
            self.done.wait();
        } else {
            job_fn(ctx, 0);
        }
    }

    fn thread_main(self: *NativePool, id: u32) void {
        assert(id > 0);
        while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
        dst_yield.yield_point(.pool_worker_after_gate);
        if (self.thread_gate.load(.acquire) == .cancelled) return;
        assert(id < self.worker_count);
        while (true) {
            dst_yield.yield_point(.pool_worker_before_start);
            self.start.wait();
            if (self.stopping) return;
            self.job_fn.?(self.job_ctx.?, id);
            self.done.wait();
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
