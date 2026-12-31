//! Shared generation-based spin/futex barrier for parallel BFS engines (`aot` and
//! `general_bfs`).

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");
const dst_yield = @import("dst_yield.zig");

const is_single_thread = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding or !build_options.enable_threads;

pub const ThreadGate = enum(u32) { pending, running, cancelled };

pub const SpinBarrier = struct {
    total: u32,
    io: ?std.Io = null,
    spin_limit: u32 = 256,
    arrived: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    generation: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    waiters: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    pub fn init(total: u32, io: ?std.Io) SpinBarrier {
        assert(total > 0);
        assert(total <= 256);
        return .{ .total = total, .io = io };
    }

    pub fn wait(self: *SpinBarrier) void {
        assert(self.total > 0);
        assert(self.total <= 256);
        if (comptime is_single_thread) return;
        const gen = self.generation.load(.acquire);
        dst_yield.yield_point(.barrier_after_load_gen);
        const prev = self.arrived.fetchAdd(1, .acq_rel);
        dst_yield.yield_point(.barrier_after_fetch_add);
        assert(prev < self.total);
        if (prev + 1 == self.total) {
            self.arrived.store(0, .monotonic);
            dst_yield.yield_point(.barrier_after_reset_arrived);
            self.generation.store(gen +% 1, .seq_cst);
            dst_yield.yield_point(.barrier_after_store_gen);
            dst_yield.yield_point(.barrier_before_wake);
            if (self.waiters.load(.seq_cst) != 0) {
                if (self.io) |io| {
                    io.futexWake(u32, &self.generation.raw, std.math.maxInt(u32));
                } else {
                    var io_t: std.Io.Threaded = .init_single_threaded;
                    io_t.io().futexWake(u32, &self.generation.raw, std.math.maxInt(u32));
                }
            }
            return;
        }
        var spins: u32 = 0;
        while (self.generation.load(.acquire) == gen) {
            if (spins < self.spin_limit) {
                std.atomic.spinLoopHint();
                spins += 1;
                continue;
            }
            self.park(gen);
        }
    }

    fn park(self: *SpinBarrier, gen: u32) void {
        assert(self.total > 1);
        assert(self.total <= 256);
        if (comptime is_single_thread) return;
        _ = self.waiters.fetchAdd(1, .seq_cst);
        dst_yield.yield_point(.barrier_park_after_inc);
        defer {
            dst_yield.yield_point(.barrier_park_before_dec);
            _ = self.waiters.fetchSub(1, .acq_rel);
        }
        if (self.generation.load(.seq_cst) == gen) {
            dst_yield.yield_point(.barrier_park_before_wait);
            if (self.io) |io| {
                io.futexWaitUncancelable(u32, &self.generation.raw, gen);
            } else {
                var io_t: std.Io.Threaded = .init_single_threaded;
                io_t.io().futexWaitUncancelable(u32, &self.generation.raw, gen);
            }
        }
    }
};

fn test_barrier_worker(
    barrier: *SpinBarrier,
    slot: *std.atomic.Value(u32),
    peers: []const std.atomic.Value(u32),
    rounds: u32,
    mismatch: *std.atomic.Value(u32),
) void {
    assert(rounds > 0);
    assert(peers.len == barrier.total);
    var r: u32 = 1;
    while (r <= rounds) : (r += 1) {
        slot.store(r, .release);
        barrier.wait();
        for (peers) |*p| {
            if (p.load(.acquire) != r) _ = mismatch.fetchAdd(1, .monotonic);
        }
        barrier.wait();
    }
}

fn run_barrier_case(spin_limit: u32, rounds: u32) !void {
    assert(rounds > 0);
    assert(rounds <= 1024);
    const n_threads = 4;
    var io_t: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer io_t.deinit();
    var barrier = SpinBarrier.init(n_threads, io_t.io());
    barrier.spin_limit = spin_limit;
    var slots: [n_threads]std.atomic.Value(u32) = @splat(.init(0));
    var mismatch: std.atomic.Value(u32) = .init(0);
    var threads: [n_threads]std.Thread = undefined;
    for (0..n_threads) |i| {
        threads[i] = try std.Thread.spawn(
            .{},
            test_barrier_worker,
            .{ &barrier, &slots[i], &slots, rounds, &mismatch },
        );
    }
    for (&threads) |*t| t.join();
    try std.testing.expectEqual(@as(u32, 0), mismatch.load(.seq_cst));
    try std.testing.expectEqual(rounds * 2, barrier.generation.load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 0), barrier.waiters.load(.seq_cst));
}

test "SpinBarrier: spin and forced-futex multi-generation sync" {
    if (comptime is_single_thread) return;
    try run_barrier_case(256, 32);
    try run_barrier_case(0, 32);
}
