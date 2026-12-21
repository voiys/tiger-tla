//! Unit tests for `aot.zig`.
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");

const testing = std.testing;
const Shared = aot.Shared;
const Worker = aot.Worker;
const Library = aot.Library;
const Engine = aot.Engine;

const MockLib = struct {
    var rehash_slots: std.atomic.Value(u64) = .init(0);

    fn work(sh: *Shared, w: *Worker) callconv(.c) c_int {
        assert(sh.tab_mask > 0);
        assert(w.worker_id < aot.workers_max);
        return aot.status_done;
    }

    fn seed(sh: *Shared, w: *Worker, _: [*]const u64, _: u64) callconv(.c) c_int {
        assert(sh.tab_mask > 0);
        assert(w.worker_id == 0);
        return aot.status_done;
    }

    fn rehash(sh: *Shared, _: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int {
        assert(sh.tab_mask > 0);
        assert(lo <= hi);
        _ = rehash_slots.fetchAdd(hi - lo, .monotonic);
        return 0;
    }

    fn lib(lanes: u32) Library {
        return .{ .work = work, .seed = seed, .rehash = rehash, .lanes = lanes };
    }
};

test "aot outdegree statistics follow the general-tier histogram rule" {
    var hist: [aot.deg_cap]u64 = @splat(0);
    hist[0] = 10;
    hist[1] = 80;
    hist[3] = 9;
    hist[7] = 1;
    const s = aot.outdegree_stats(&hist, 100, 80 + 27 + 7);
    try testing.expectEqual(@as(u32, 0), s.min);
    try testing.expectEqual(@as(u32, 7), s.max);
    try testing.expectEqual(@as(u32, 3), s.p95);
    try testing.expectEqual(@as(u32, 1), s.avg);
    const empty = aot.outdegree_stats(&hist, 0, 0);
    try testing.expectEqual(@as(u32, 0), empty.max);
}

test "aot table sizing, 62.5% load factor, byte-capped growth, and lazy out cap" {
    const s1 = aot.table_slots(1, 0);
    const s4 = aot.table_slots(4, 1000);
    try testing.expect(std.math.isPowerOfTwo(s1) and s1 >= 1 << 16);
    try testing.expect(s4 >= @as(u64, 1) << 16);
    try testing.expectEqual(@as(u64, 1 << 16), aot.table_slots(4, 1000));
    try testing.expect(aot.table_slots(16, 1000) >= 16 * aot.reserve_block * 2);
    try testing.expect(aot.table_slots(1, 1 << 20) >= 4 << 20);
    try testing.expectEqual(@as(u64, 32768), aot.grow_limit(1 << 16, 1));
    try testing.expectEqual(@as(u64, 10485760), aot.grow_limit(1 << 24, 1));
    try testing.expectEqual(@as(u64, 10485760), aot.grow_limit(1 << 24, 2));
    try testing.expectEqual(@as(u64, 4), aot.grow_factor(2 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), aot.grow_factor(4 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), aot.grow_factor(8 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), aot.grow_factor(16 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), aot.grow_factor(256 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 8192), aot.next_out_cap(0, 8192, 4));
    try testing.expectEqual(@as(u64, 16384), aot.next_out_cap(8192, 9000, 4));
    try testing.expectEqual(@as(u64, 196608), aot.next_out_cap(131072, 132000, 4));
}

test "aot 1-worker gather swaps pointers zero-copy without allocating a third buffer" {
    const lib = MockLib.lib(2);
    var eng: Engine = undefined;
    try eng.init(testing.allocator, &lib, 1, false, 2);
    defer eng.deinit();
    try eng.reserve_out(0, 4);
    const out0_ptr = eng.outs[0].ptr;
    eng.outs[0][0] = 11;
    eng.outs[0][1] = 22;
    eng.outs[0][2] = 33;
    eng.outs[0][3] = 44;
    eng.ws[0].out_len = 2;
    const f1 = try eng.gather();
    try testing.expectEqual(out0_ptr, f1.ptr);
    try testing.expectEqual(@as(usize, 4), f1.len);
    try testing.expectEqual(@as(u64, 0), eng.ws[0].out_len);
    try testing.expectEqual(@as(u64, 0), eng.ws[0].out_cap);
    try eng.reserve_out(0, 4);
    const out1_ptr = eng.outs[0].ptr;
    try testing.expect(out1_ptr != out0_ptr);
    eng.outs[0][0] = 55;
    eng.outs[0][1] = 66;
    eng.ws[0].out_len = 1;
    const f2 = try eng.gather();
    try testing.expectEqual(out1_ptr, f2.ptr);
    try testing.expectEqual(out0_ptr, eng.outs[0].ptr);
    try testing.expectEqual(@as(u64, 4), eng.ws[0].out_cap);
}

test "aot lazy worker out reservation and streaming 8 MiB chunked rehash" {
    const lib = MockLib.lib(4);
    var eng: Engine = undefined;
    try eng.init(testing.allocator, &lib, 4, false, 1);
    defer eng.deinit();
    const tiny_front = [_]u64{ 1, 0, 0, 0 };
    const active = eng.active_workers(1);
    try testing.expectEqual(@as(usize, 1), active);
    try eng.prepare_round(&tiny_front, active);
    try testing.expect(eng.outs[0].len > 0);
    for (eng.outs[1..]) |o| try testing.expectEqual(@as(usize, 0), o.len);
    // Grow from 2 MiB -> 8 MiB (4x), then 8 MiB -> 16 MiB (2x) via streaming 2 MiB chunks.
    MockLib.rehash_slots.store(0, .monotonic);
    const s0 = eng.slots();
    try eng.grow();
    try testing.expectEqual(s0, MockLib.rehash_slots.load(.monotonic));
    try testing.expectEqual(s0 * 4, eng.slots());
    try testing.expectEqual(aot.grow_limit(eng.slots(), eng.lanes), eng.shared.grow_at);
    MockLib.rehash_slots.store(0, .monotonic);
    const s1 = eng.slots();
    try eng.grow();
    try testing.expectEqual(s1, MockLib.rehash_slots.load(.monotonic));
    try testing.expectEqual(s1 * 2, eng.slots());
}

test "aot declines options it does not reproduce" {
    try testing.expect(aot.options_decline(.{}) == null);
    try testing.expect(aot.options_decline(.{ .simulate = true }) != null);
    try testing.expect(aot.options_decline(.{ .tier_mode = .force_general }) != null);
    try testing.expect(aot.options_decline(.{ .por = true }) != null);
}

fn expect_jit_decline(io: std.Io, tla: []const u8, cfg_text: []const u8, needle: []const u8) !void {
    assert(needle.len > 0);
    assert(tla.len > 0);
    assert(cfg_text.len > 0);
    const gpa = testing.allocator;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg_text);
    defer loaded.deinit(gpa);
    const out = try aot.try_run_jit(gpa, &loaded.env, .{ .workers = 2 });
    try testing.expect(out == .declined);
    if (std.mem.indexOf(u8, out.declined, needle) == null) {
        std.debug.print("decline reason '{s}' lacks '{s}'\n", .{ out.declined, needle });
        return error.TestUnexpectedResult;
    }
}

const test_diehard_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLES small, big
    \\TypeOK == small \in 0..3 /\ big \in 0..5
    \\Init == small = 0 /\ big = 0
    \\FillSmall == small' = 3 /\ big' = big
    \\FillBig == big' = 5 /\ small' = small
    \\EmptySmall == small' = 0 /\ big' = big
    \\EmptyBig == big' = 0 /\ small' = small
    \\SmallToBig == IF big + small <= 5 THEN /\ big' = big + small /\ small' = 0
    \\              ELSE /\ big' = 5 /\ small' = small - (5 - big)
    \\BigToSmall == IF small + big <= 3 THEN /\ small' = small + big /\ big' = 0
    \\              ELSE /\ small' = 3 /\ big' = big - (3 - small)
    \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
    \\NotSolved == big /= 4
    \\====
;
const test_diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";

const test_deadlock_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..3
    \\Init == x = 0
    \\Next == x < 3 /\ x' = x + 1
    \\====
;
const test_deadlock_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

const test_live_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..2
    \\Init == x = 0
    \\Next == x' = (x + 1) % 3
    \\Spec == Init /\ [][Next]_x
    \\Never == <>(x = 7)
    \\====
;
const test_live_cfg = "SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY Never\n";

test "jit: violations and liveness decline to the default engine" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    try expect_jit_decline(io, test_diehard_tla, test_diehard_cfg, "invariant violation");
    try expect_jit_decline(io, test_deadlock_tla, test_deadlock_cfg, "deadlock");
    try expect_jit_decline(io, test_live_tla, test_live_cfg, "temporal");
}
