//! Unit tests for `gpu_host_rt.zig`.
const gpu_ir = @import("gpu_ir.zig");
const gpu_lower = @import("gpu_lower.zig");
const host_rt = @import("gpu_host_rt.zig");
const std = @import("std");

const WordVal = gpu_ir.WordVal;
const HostRuntime = host_rt.HostRuntime;

test "gpu_host_rt: lazy small memo starts at 0 bytes and grows cleanly without leaks" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla_src =
        \\---- MODULE HostMemoLazy ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\RECURSIVE SumTo(_)
        \\SumTo(n) == IF n = 0 THEN 0 ELSE n + SumTo(n - 1)
        \\TypeOK == x \in 0..6
        \\Init == x = 0
        \\Next == x' = SumTo(x)
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_lower.try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.host_regions.len > 0);

    var rt = try HostRuntime.init(gpa, &loaded.env, &prog, 1);
    defer rt.deinit();
    try testing.expectEqual(@as(usize, 0), rt.workers[0].memo.len);

    var cur: [8]u64 = .{ 2, 0, 0, 0, 0, 0, 0, 0 };
    var out_v: u64 = 0;
    try testing.expectEqual(@as(c_int, 0), HostRuntime.eval_c(&rt, 0, 0, &cur, null, null, &out_v));
    try testing.expectEqual(@as(u64, 3), out_v);
    try testing.expectEqual(host_rt.memo_init_slots, rt.workers[0].memo.len);
    try testing.expectEqual(@as(c_int, 0), HostRuntime.eval_c(&rt, 0, 0, &cur, null, null, &out_v));
    try testing.expectEqual(@as(u64, 1), rt.workers[0].hits);

    for (0..600) |i| {
        try rt.ensure_worker_memo(&rt.workers[0]);
        var k: WordVal = gpu_ir.word_zero;
        k[0] = @intCast(i + 100);
        var v: WordVal = gpu_ir.word_zero;
        v[0] = @intCast(i * 3 + 7);
        const h = host_rt.hash_key(1, &k, rt.lanes);
        const tag = (h | 2) & ~@as(u64, 1);
        host_rt.memo_store(
            rt.workers[0].memo,
            &rt.workers[0].memo_used,
            1,
            &k,
            &v,
            rt.lanes,
            h,
            tag,
        );
    }
    try testing.expectEqual(@as(usize, 4096), rt.workers[0].memo.len);
    var hits: usize = 0;
    for (0..600) |i| {
        var k: WordVal = gpu_ir.word_zero;
        k[0] = @intCast(i + 100);
        var out_hit: WordVal = gpu_ir.word_zero;
        const h = host_rt.hash_key(1, &k, rt.lanes);
        const tag = (h | 2) & ~@as(u64, 1);
        if (host_rt.memo_lookup(rt.workers[0].memo, 1, &k, rt.lanes, h, tag, &out_hit)) {
            try testing.expectEqual(@as(u64, i * 3 + 7), out_hit[0]);
            hits += 1;
        }
    }
    try testing.expect(hits >= 550);
}
