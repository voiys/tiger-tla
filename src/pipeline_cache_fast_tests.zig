//! End-to-end pipeline tests for T1704 `--cache` fast-tier misses and Stage-2 skip masks.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const pipeline = @import("pipeline.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const CacheCounts = struct {
    s1: u32 = 0,
    s2: u32 = 0,
    vf: u32 = 0,
};

fn scan_cache_counts(io: std.Io, parent: std.Io.Dir, sub: []const u8) !CacheCounts {
    assert(sub.len > 0);
    assert(!std.fs.path.isAbsolute(sub));
    var dir = try parent.openDir(io, sub, .{ .iterate = true });
    defer dir.close(io);
    var counts: CacheCounts = .{};
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (std.mem.startsWith(u8, e.name, "s1_")) counts.s1 += 1;
        if (std.mem.startsWith(u8, e.name, "s2_")) counts.s2 += 1;
        if (std.mem.startsWith(u8, e.name, "vf_")) counts.vf += 1;
    }
    return counts;
}

fn run_ok_cached(
    gpa: std.mem.Allocator,
    io: std.Io,
    tio: *test_support.TmpIo,
    sub: []const u8,
    cpath: []const u8,
    tla: []const u8,
    cfg: []const u8,
    want_distinct: u64,
    want_counts: CacheCounts,
) !types.CheckResult {
    assert(cpath.len > 0);
    assert(want_distinct > 0);
    var res = pipeline.check_buffers(gpa, io, tla, cfg, .{ .use_cache = true, .cache_dir = cpath });
    errdefer res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, res.status);
    try testing.expectEqual(want_distinct, res.distinct);
    try testing.expectEqual(want_counts, try scan_cache_counts(io, tio.tmp.dir, sub));
    return res;
}

test "pipeline: --cache large JIT model runs fast tier without Stage-2 capture and hits Stage 1" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    try tio.tmp.dir.createDirPath(io, "fast_cache");
    const cpath = try tio.join(gpa, "fast_cache");
    defer gpa.free(cpath);

    // 70 * 70 = 4,900 distinct states (> 4,096 small Stage-2 cap), Pure-JIT eligible.
    const tla =
        \\---- MODULE FastGrid ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == (x < 69 /\ x' = x + 1 /\ y' = y) \/ (y < 69 /\ y' = y + 1 /\ x' = x)
        \\OkInv == x <= 69 /\ y <= 69
        \\BadInv == x + y < 100
        \\====
    ;
    const cfg_ok = "INIT Init\nNEXT Next\nINVARIANT OkInv\nCHECK_DEADLOCK FALSE\n";
    const cfg_bad = "INIT Init\nNEXT Next\nINVARIANT BadInv\nCHECK_DEADLOCK FALSE\n";

    var miss = try run_ok_cached(
        gpa,
        io,
        &tio,
        "fast_cache",
        cpath,
        tla,
        cfg_ok,
        4900,
        .{ .s1 = 1, .s2 = 0, .vf = 0 },
    );
    defer miss.deinit(gpa);

    var hit = try run_ok_cached(
        gpa,
        io,
        &tio,
        "fast_cache",
        cpath,
        tla,
        cfg_ok,
        4900,
        .{ .s1 = 1, .s2 = 0, .vf = 0 },
    );
    defer hit.deinit(gpa);
    try testing.expectEqual(miss.generated, hit.generated);
    try testing.expectEqual(miss.depth, hit.depth);

    var edited = pipeline.check_buffers(gpa, io, tla, cfg_bad, .{
        .use_cache = true,
        .cache_dir = cpath,
    });
    defer edited.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, edited.status);
    try testing.expectEqualStrings("BadInv", edited.violated_name.?);
    try testing.expect(edited.trace_text != null);
}

test "pipeline: --cache small model populates Stage 2, skips verified, traces violations" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    try tio.tmp.dir.createDirPath(io, "small_cache");
    const cpath = try tio.join(gpa, "small_cache");
    defer gpa.free(cpath);

    const tla =
        \\---- MODULE SmallStage2 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == (x < 5 /\ x' = x + 1 /\ y' = y) \/ (y < 5 /\ y' = y + 1 /\ x' = x)
        \\InvA == x <= 5
        \\InvB == y <= 5
        \\InvBad == x + y < 4
        \\====
    ;
    const cfg_a = "INIT Init\nNEXT Next\nINVARIANT InvA\nCHECK_DEADLOCK FALSE\n";
    const cfg_ab = "INIT Init\nNEXT Next\nINVARIANT InvA\nINVARIANT InvB\nCHECK_DEADLOCK FALSE\n";
    const cfg_bad =
        "INIT Init\nNEXT Next\nINVARIANT InvA\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n";

    var r1 = try run_ok_cached(
        gpa,
        io,
        &tio,
        "small_cache",
        cpath,
        tla,
        cfg_a,
        36,
        .{ .s1 = 1, .s2 = 1, .vf = 1 },
    );
    defer r1.deinit(gpa);

    // Adding InvB hits Stage 2, skips verified InvA, checks InvB, writes vf_ for InvB + s1_.
    var r2 = try run_ok_cached(
        gpa,
        io,
        &tio,
        "small_cache",
        cpath,
        tla,
        cfg_ab,
        36,
        .{ .s1 = 2, .s2 = 1, .vf = 2 },
    );
    defer r2.deinit(gpa);
    try testing.expectEqual(r1.generated, r2.generated);

    // Adding violating InvBad detects violation in Stage 2 and falls back for shortest trace.
    var r_unc = pipeline.check_buffers(gpa, io, tla, cfg_bad, .{});
    defer r_unc.deinit(gpa);
    var r3 = pipeline.check_buffers(gpa, io, tla, cfg_bad, .{
        .use_cache = true,
        .cache_dir = cpath,
    });
    defer r3.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r3.status);
    try testing.expectEqualStrings("InvBad", r3.violated_name.?);
    try testing.expectEqual(r_unc.depth, r3.depth);
    try testing.expectEqualStrings(r_unc.trace_text.?, r3.trace_text.?);
}

test "pipeline: --cache Pass-2 Stage-2 capture clears node_cache after restore_reuse_snapshot" {
    if (comptime builtin.target.os.tag == .freestanding) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    try tio.tmp.dir.createDirPath(io, "nc_cache");
    const cpath = try tio.join(gpa, "nc_cache");
    defer gpa.free(cpath);

    // 0-arg def returning a compound set populates def_cache + node_cache with permanent ValueIds
    // during Pass 1; Pass 2 must clear node_cache after restore_reuse_snapshot truncates perm.
    const tla =
        \\---- MODULE NodeCacheReuse ----
        \\EXTENDS Naturals, FiniteSets
        \\VARIABLES x, s
        \\ConstPairs == {<<0, 0>>, <<0, 1>>, <<1, 0>>, <<1, 1>>, <<2, 0>>}
        \\Init == x = 0 /\ s = {}
        \\Next == (x < 2 /\ x' = x + 1 /\ s' = s \cup {<<x, 0>>}) \/ UNCHANGED <<x, s>>
        \\Inv == s \subseteq ConstPairs /\ Cardinality(ConstPairs) = 5
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r1 = try run_ok_cached(
        gpa,
        io,
        &tio,
        "nc_cache",
        cpath,
        tla,
        cfg,
        3,
        .{ .s1 = 1, .s2 = 1, .vf = 1 },
    );
    defer r1.deinit(gpa);
    var r2 = try run_ok_cached(
        gpa,
        io,
        &tio,
        "nc_cache",
        cpath,
        tla,
        cfg,
        3,
        .{ .s1 = 1, .s2 = 1, .vf = 1 },
    );
    defer r2.deinit(gpa);
    try testing.expectEqual(r1.generated, r2.generated);
}
