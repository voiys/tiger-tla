//! Unit tests for `gpu_host_rt.zig`, `gpu_host_rt_memo.zig`, `gpu_host_rt_subdag.zig`, and
//! mixed perm/scratch pair-set fast paths in `value_pair.zig`.
const gpu_ir = @import("gpu_ir.zig");
const gpu_lower = @import("gpu_lower.zig");
const host_rt = @import("gpu_host_rt.zig");
const intern = @import("intern.zig");
const std = @import("std");
const value = @import("value.zig");

const WordVal = gpu_ir.WordVal;
const HostRuntime = host_rt.HostRuntime;

const LoadedProg = struct {
    loaded: gpu_ir.LoadedEnv = undefined,
    prog: gpu_ir.GpuProgram = undefined,

    fn init(
        self: *LoadedProg,
        gpa: std.mem.Allocator,
        io: std.Io,
        tla: []const u8,
        cfg: []const u8,
    ) !void {
        std.debug.assert(tla.len > 0);
        std.debug.assert(cfg.len > 0);
        try self.loaded.load_buffers(gpa, io, tla, cfg);
        errdefer self.loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        self.prog = try gpu_lower.try_lower_extended(gpa, &self.loaded.env, .{}, &diag);
    }

    fn deinit(self: *LoadedProg, gpa: std.mem.Allocator) void {
        self.prog.deinit(gpa);
        self.loaded.deinit(gpa);
    }
};

test "gpu_host_rt: lazy compact lane-sized memo grows cleanly without leaks" {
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
    var lp: LoadedProg = .{};
    try lp.init(gpa, io, tla_src, cfg_src);
    defer lp.deinit(gpa);
    try testing.expect(lp.prog.host_regions.len > 0);

    var rt = try HostRuntime.init(gpa, &lp.loaded.env, &lp.prog, 1);
    defer rt.deinit();
    try testing.expectEqual(@as(usize, 0), rt.workers[0].memo.slots);
    try testing.expectEqual(@as(u8, 1), rt.memo_layout.key_lanes);
    try testing.expectEqual(@as(u8, 1), rt.memo_layout.val_lanes);
    try testing.expectEqual(@as(u8, 3), rt.memo_layout.stride);

    var cur: [8]u64 = .{ 2, 0, 0, 0, 0, 0, 0, 0 };
    var out_v: u64 = 0;
    try testing.expectEqual(@as(c_int, 0), HostRuntime.eval_c(&rt, 0, 0, &cur, null, null, &out_v));
    try testing.expectEqual(@as(u64, 3), out_v);
    try testing.expectEqual(host_rt.memo_init_slots, rt.workers[0].memo.slots);
    try testing.expectEqual(@as(c_int, 0), HostRuntime.eval_c(&rt, 0, 0, &cur, null, null, &out_v));
    try testing.expectEqual(@as(u64, 1), rt.workers[0].hits);

    for (0..600) |i| {
        try rt.ensure_worker_memo(&rt.workers[0]);
        var k: WordVal = gpu_ir.word_zero;
        k[0] = @intCast(i + 100);
        var v: WordVal = gpu_ir.word_zero;
        v[0] = @intCast(i * 3 + 7);
        const h = host_rt.hash_key(1, &k, rt.memo_layout.key_lanes);
        const tag = host_rt.make_tag(1, h);
        rt.workers[0].memo.store(rt.memo_layout, 1, &k, &v, h, tag);
    }
    try testing.expectEqual(@as(usize, 4096), rt.workers[0].memo.slots);
    var hits: usize = 0;
    for (0..600) |i| {
        var k: WordVal = gpu_ir.word_zero;
        k[0] = @intCast(i + 100);
        var out_hit: WordVal = gpu_ir.word_zero;
        const h = host_rt.hash_key(1, &k, rt.memo_layout.key_lanes);
        const tag = host_rt.make_tag(1, h);
        if (rt.workers[0].memo.lookup(rt.memo_layout, 1, &k, h, tag, &out_hit)) {
            try testing.expectEqual(@as(u64, i * 3 + 7), out_hit[0]);
            hits += 1;
        }
    }
    try testing.expect(hits >= 550);
}

test "value_pair: mixed perm and scratch tuple2 sets never dereference perm arena for scratch" {
    const testing = std.testing;
    const gpa = testing.allocator;
    var sp: intern.StringPool = undefined;
    try sp.init_in_place(gpa);
    defer sp.deinit(gpa);
    var p: value.ValuePool = undefined;
    try p.init_in_place(gpa, &sp);
    defer p.deinit();

    const s_a = try p.mk_str(try sp.intern(gpa, "a"));
    const s_b = try p.mk_str(try sp.intern(gpa, "b"));
    const s_c = try p.mk_str(try sp.intern(gpa, "c"));

    const k_a1_s = try p.mk_tuple(&.{ s_a, try p.mk_int(1) });
    const k_b1_p = try p.promote(try p.mk_tuple(&.{ s_b, try p.mk_int(1) }));
    const k_b2_s = try p.mk_tuple(&.{ s_b, try p.mk_int(2) });
    const k_c1_p = try p.promote(try p.mk_tuple(&.{ s_c, try p.mk_int(1) }));

    // Mixed set of 2-tuples of 2-tuples: scratch at index 0, perm in middle, scratch at end.
    const e0 = try p.mk_tuple(&.{ k_a1_s, k_b1_p });
    const e1 = try p.promote(try p.mk_tuple(&.{ k_b1_p, k_c1_p }));
    const e2 = try p.mk_tuple(&.{ k_b2_s, k_b1_p });
    const e3 = try p.promote(try p.mk_tuple(&.{ k_c1_p, k_b1_p }));
    const e4 = try p.mk_tuple(&.{ k_c1_p, k_b2_s });
    const mixed_edges = try p.mk_set(&.{ e0, e1, e2, e3, e4 });
    try testing.expect((mixed_edges & value.scratch_bit) != 0);

    // Search with both scratch and perm keys across mixed edge set.
    const r_a1 = (try p.pair_prefix_range(mixed_edges, k_a1_s)).?;
    try testing.expectEqual(@as(u32, 1), r_a1.hi - r_a1.lo);
    const r_b1 = (try p.pair_prefix_range(mixed_edges, k_b1_p)).?;
    try testing.expectEqual(@as(u32, 1), r_b1.hi - r_b1.lo);
    const r_b2 = (try p.pair_prefix_range(mixed_edges, k_b2_s)).?;
    try testing.expectEqual(@as(u32, 1), r_b2.hi - r_b2.lo);
    const r_c1 = (try p.pair_prefix_range(mixed_edges, k_c1_p)).?;
    try testing.expectEqual(@as(u32, 2), r_c1.hi - r_c1.lo);

    // Membership and pair_contains_fast on mixed scratch set.
    const mixed_verts = try p.mk_set(&.{ k_a1_s, k_b1_p, k_b2_s, k_c1_p });
    try testing.expect(try p.bsearch_set_enum_deep(mixed_verts, 4, k_a1_s));
    try testing.expect(try p.bsearch_set_enum_deep(mixed_verts, 4, k_b1_p));
    try testing.expect(try p.bsearch_set_enum_deep(mixed_verts, 4, k_b2_s));
    const miss_v = try p.mk_tuple(&.{ s_c, try p.mk_int(9) });
    try testing.expect(!try p.bsearch_set_enum_deep(mixed_verts, 4, miss_v));
    try testing.expectEqual(
        @as(?bool, true),
        try p.pair_contains_fast(mixed_edges, k_a1_s, k_b1_p),
    );
    try testing.expectEqual(
        @as(?bool, true),
        try p.pair_contains_fast(mixed_edges, k_c1_p, k_b2_s),
    );
    try testing.expectEqual(
        @as(?bool, false),
        try p.pair_contains_fast(mixed_edges, k_b1_p, k_a1_s),
    );
}

test "gpu_host_rt_subdag: prunes unreachable DAG edges and refuses non-localized functions" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const localized_tla =
        \\---- MODULE SubDagPruneOk ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES vs, es, out
        \\Vertices(d) == d[1]
        \\Edges(d) == d[2]
        \\RECURSIVE Desc(_, _)
        \\Desc(d, s) == IF s = {} THEN {} ELSE
        \\    LET ch == {c \in Vertices(d) : \E v \in s : <<v, c>> \in Edges(d)}
        \\    IN ch \cup Desc(d, ch)
        \\SD(d, s) == LET vs2 == Desc(d, s) \cup s
        \\                es2 == {e \in Edges(d) : e[1] \in vs2}
        \\            IN <<vs2, es2>>
        \\Pick(d) == CHOOSE x \in Vertices(d) : TRUE
        \\RECURSIVE Walk(_, _)
        \\Walk(d, l) == IF Vertices(d) = {0} THEN <<>> ELSE
        \\    LET d1 == SD(d, {l})
        \\        p == Pick(d1)
        \\        d2 == SD(d, {p})
        \\    IN IF p = l THEN <<l>> ELSE Walk(d2, p) \o <<l>>
        \\dag == <<vs, es>>
        \\TypeOK == vs \in SUBSET {0, 1, 2, 3}
        \\       /\ es \in SUBSET {<<1, 0>>, <<2, 1>>, <<3, 2>>}
        \\       /\ out \in Seq({0, 1, 2, 3}) /\ Len(out) <= 4
        \\Init == vs = {0, 1, 2, 3} /\ es = {<<1, 0>>, <<2, 1>>} /\ out = <<>>
        \\Next == /\ vs' \in {{0, 1, 2, 3}, {0, 1, 2}}
        \\        /\ es' \in {{<<1, 0>>, <<2, 1>>}, {<<1, 0>>, <<2, 1>>, <<3, 2>>}}
        \\        /\ out' = Walk(dag, 1)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var lp1: LoadedProg = .{};
    try lp1.init(gpa, io, localized_tla, cfg);
    defer lp1.deinit(gpa);
    try testing.expect(lp1.prog.host_regions.len > 0);

    var rt = try HostRuntime.init(gpa, &lp1.loaded.env, &lp1.prog, 1);
    defer rt.deinit();
    var any_pruner = false;
    for (rt.region_pruners) |p| {
        if (p != null) any_pruner = true;
    }
    try testing.expect(any_pruner);

    const non_localized_tla =
        \\---- MODULE SubDagPruneNo ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES vs, es, out
        \\Vertices(d) == d[1]
        \\Edges(d) == d[2]
        \\RECURSIVE CountAll(_, _)
        \\CountAll(d, l) == IF l = 0 THEN Cardinality(Vertices(d)) ELSE CountAll(d, l - 1)
        \\dag == <<vs, es>>
        \\TypeOK == vs \in SUBSET {0, 1} /\ es \in SUBSET {<<1, 0>>} /\ out \in 0..4
        \\Init == vs = {0, 1} /\ es = {<<1, 0>>} /\ out = 0
        \\Next == /\ vs' \in {{0, 1}, {0}}
        \\        /\ es' = es
        \\        /\ out' = CountAll(dag, 1)
        \\====
    ;
    var lp2: LoadedProg = .{};
    try lp2.init(gpa, io, non_localized_tla, cfg);
    defer lp2.deinit(gpa);
    var rt2 = try HostRuntime.init(gpa, &lp2.loaded.env, &lp2.prog, 1);
    defer rt2.deinit();
    for (rt2.region_pruners) |p| try testing.expect(p == null);
}
