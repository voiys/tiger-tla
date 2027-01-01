//! Independent small closures and the explicit-list overflow boundary.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const gpa = testing.allocator;
const chain = @import("general_bfs_sym_bsgs.zig");
const search = @import("general_bfs_sym_search.zig");
const Map = @import("general_bfs_sym_util.zig").PermMap;
const th = @import("general_bfs_test_helpers.zig");
const disk = @import("disk_store.zig");
const types = @import("types.zig");
const val = @import("value.zig");

fn sparse(images: []const u32) !Map {
    var map: Map = .empty;
    errdefer map.deinit(gpa);
    for (images, 0..) |y, i| {
        if (i != y) try map.put(gpa, @intCast(i), y);
    }
    return map;
}

fn small_group(a: []const u32, b: []const u32, order: usize, full: bool) !void {
    var gens = [_]Map{ try sparse(a), try sparse(b), .empty };
    defer for (&gens) |*gen| gen.deinit(gpa);
    // Enumerate the monoid by direct action on the last row, independently
    // of the triangular sifter, its chosen base and its composition helper.
    var expected: [36][6]u32 = undefined;
    for (0..a.len) |i| expected[0][i] = @intCast(i);
    var n: usize = 1;
    var cur: usize = 0;
    while (cur < n) : (cur += 1) {
        outer: for ([_][]const u32{ a, b }) |gen| {
            var next: [6]u32 = undefined;
            for (0..a.len) |i| next[i] = gen[expected[cur][i]];
            for (expected[0..n]) |v| {
                if (std.mem.eql(u32, v[0..a.len], next[0..a.len])) continue :outer;
            }
            expected[n] = next;
            n += 1;
        }
    }
    try testing.expectEqual(order, n);
    for ([_]bool{ false, true }) |reverse| {
        if (reverse) std.mem.swap(Map, &gens[0], &gens[1]);
        var group = try chain.BsgsGroup.build(gpa, &.{ gens[0], gens[1], gens[0], gens[2] });
        defer group.deinit();
        try testing.expectEqual(order, group.order_at_most(order).?);
        try testing.expect(group.order_at_most(order - 1) == null);
        try testing.expectEqual(full, group.full_product());
        var seen: [36]bool = @splat(false);
        for (0..n) |word| {
            var idx = word;
            var image = expected[0];
            for (0..group.base.len) |i| {
                const count = group.children(i);
                var out: [6]u32 = undefined;
                group.descend(i, idx % count, image[0..a.len], out[0..a.len]);
                image = out;
                idx /= count;
            }
            for (expected[0..n], 0..) |e, i| {
                if (!std.mem.eql(u32, image[0..a.len], e[0..a.len])) continue;
                try testing.expect(!seen[i]);
                seen[i] = true;
                break;
            } else return error.TestUnexpectedResult;
        }
    }
}

test "BSGS exhaustive C3, C4, D4, A4, independent and diagonal S3" {
    try small_group(&.{ 1, 2, 0 }, &.{ 0, 1, 2 }, 3, false);
    try small_group(&.{ 1, 2, 3, 0 }, &.{ 1, 2, 3, 0 }, 4, false);
    try small_group(&.{ 1, 2, 3, 0 }, &.{ 0, 3, 2, 1 }, 8, false);
    try small_group(&.{ 1, 2, 0, 3 }, &.{ 0, 2, 3, 1 }, 12, false);
    try small_group(&.{ 1, 2, 0, 4, 3, 5 }, &.{ 1, 0, 2, 4, 5, 3 }, 36, true);
    try small_group(&.{ 1, 2, 0, 4, 5, 3 }, &.{ 1, 0, 2, 4, 3, 5 }, 6, false);
    var out: [3]u32 = undefined;
    chain.compose(&.{ 1, 2, 0 }, &.{ 1, 0, 2 }, &out);
    try testing.expectEqualSlices(u32, &.{ 0, 2, 1 }, &out);
}

test "BSGS certifies Sym(9), rejects a non-bijection and permits 73 moved atoms" {
    var cycle = try sparse(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 0 });
    defer cycle.deinit(gpa);
    var swap = try sparse(&.{ 1, 0 });
    defer swap.deinit(gpa);
    var s9 = try chain.BsgsGroup.build(gpa, &.{ cycle, swap });
    defer s9.deinit();
    try testing.expect(s9.full_product());
    try testing.expectEqual(362880, s9.order_at_most(362880).?);
    try cycle.put(gpa, 8, 1);
    try testing.expectError(error.EvalFailed, chain.BsgsGroup.build(gpa, &.{cycle}));
    for (0..73) |i| try cycle.put(gpa, @intCast(i), @intCast((i + 1) % 73));
    var large = try chain.BsgsGroup.build(gpa, &.{cycle});
    defer large.deinit();
    try testing.expectEqual(73, large.names.len);
    try testing.expectEqual(73, large.order_at_most(73).?);
    try testing.expect(!large.full_product());
}

const cycle_lengths = [_]usize{ 3, 5, 7, 8, 11, 13 };

fn build_cycles_47(
    source: *std.ArrayList(u8),
    cfg: *std.ArrayList(u8),
    comptime padded: bool,
    with_view: bool,
) !void {
    assert(source.items.len == 0);
    assert(cfg.items.len == 0);
    const fmt_q = if (padded) "q{d:0>2}" else "q{d}";
    try source.appendSlice(gpa, "---- MODULE Cycles ----\nEXTENDS TLC\nCONSTANTS ");
    try cfg.appendSlice(gpa, "INIT Init\nNEXT Next\nSYMMETRY Sym\n");
    if (with_view) try cfg.appendSlice(gpa, "VIEW V\n");
    try cfg.appendSlice(gpa, "CONSTANTS ");
    for (0..47) |i| {
        if (i > 0) try source.appendSlice(gpa, ",");
        try source.print(gpa, fmt_q, .{i});
        try cfg.print(gpa, fmt_q ++ "=" ++ fmt_q ++ " ", .{ i, i });
    }
    try source.appendSlice(gpa, "\nVARIABLE x\ng == ");
    var start: usize = 0;
    for (cycle_lengths) |length| {
        for (0..length) |i| {
            if (start + i > 0) try source.appendSlice(gpa, " @@ ");
            try source.print(
                gpa,
                "(" ++ fmt_q ++ " :> " ++ fmt_q ++ ")",
                .{ start + i, start + (i + 1) % length },
            );
        }
        start += length;
    }
    try source.appendSlice(gpa, "\nSym == {g}\n");
    if (with_view) try source.appendSlice(gpa, "V == x\n");
    try source.appendSlice(gpa, "Init == x = <<");
    for (0..47) |i| {
        if (i > 0) try source.appendSlice(gpa, ",");
        try source.print(gpa, fmt_q, .{i});
    }
    const next_line = if (with_view)
        ">>\nNext == x' = [i \\in DOMAIN x |-> g[x[i]]]\n====\n"
    else
        ">>\nNext == UNCHANGED x\n====\n";
    try source.appendSlice(gpa, next_line);
}

test "BSGS 47 atoms need the inverse at power 120119, also through VIEW" {
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(gpa);
    var cfg: std.ArrayList(u8) = .empty;
    defer cfg.deinit(gpa);
    try build_cycles_47(&source, &cfg, false, true);
    var model: th.Model = undefined;
    try th.open_model(&model, source.items, cfg.items);
    defer model.deinit();
    for ([_]u32{ 1, 4 }) |workers| {
        var ck = try th.init_checker(&model, .{ .workers = workers, .exact_keys = true });
        defer ck.deinit();
        ck.parallel_min_frontier = 1;
        var r = try ck.result(try ck.run());
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, r.status);
        try testing.expect(!ck.packed_active and ck.has_symmetry());
        try testing.expectEqual(120120, ck.bsgs.?.order_at_most(120120).?);
        try testing.expectEqual(2, r.generated);
        try testing.expectEqual(1, r.distinct);
    }
}

test "BSGS never promotes the non-bijective transformation accepted by TLC" {
    const src =
        \\---- MODULE Bad ----
        \\EXTENDS TLC
        \\CONSTANTS a,b
        \\VARIABLE x
        \\Sym == {(a :> b) @@ (b :> b)}
        \\Init == x \in {a,b}
        \\Next == UNCHANGED x
        \\====
    ;
    var model: th.Model = undefined;
    try th.open_model(&model, src, "CONSTANTS a=a b=b\nINIT Init\nNEXT Next\nSYMMETRY Sym\n");
    defer model.deinit();
    var ck = try th.init_checker(&model, .{});
    defer ck.deinit();
    var r = try ck.result(try ck.run());
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(4, r.generated);
    try testing.expectEqual(2, r.distinct);
    try testing.expect(!ck.direct_sym.active() and ck.bsgs == null);
}

test "BSGS checkpoint C3 last winner resumes and one past the list is corrupt" {
    if (comptime disk.is_wasm) return;
    const src =
        \\---- MODULE Rotate ----
        \\EXTENDS Naturals, TLC
        \\CONSTANTS a,b,c
        \\VARIABLES x,y
        \\Sym == {(a :> b) @@ (b :> c) @@ (c :> a)}
        \\Init == x = b /\ y = 0
        \\Next == y < 3 /\ y' = y + 1 /\ UNCHANGED x
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nSYMMETRY Sym\nCONSTANTS a=a b=b c=c\n";
    var tio = @import("test_support.zig").TmpIo.init(gpa);
    defer tio.deinit();
    const dir = try tio.dir_path(gpa);
    defer gpa.free(dir);
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    m.env.ctx.io = tio.io();
    var ref = try m.check(.{});
    defer ref.deinit(gpa);
    {
        var ck = try th.init_checker(&m, .{
            .checkpoint_dir = dir,
            .checkpoint_levels = 1,
            .dfid_depth = 2,
        });
        defer ck.deinit();
        var part = try ck.result(try ck.run());
        defer part.deinit(gpa);
        try testing.expectEqual(2, ck.perms.items.len);
        try testing.expectEqual(2, ck.state_perm.items[0]);
        try testing.expectEqual(2, part.distinct);
    }
    var resumed = try m.check(.{ .recover_dir = dir });
    defer resumed.deinit(gpa);
    try th.expect_results_exact(&ref, &resumed);
    const bytes = try disk.read_verified_file(gpa, tio.io(), dir, "checkpoint.tgrd", .checkpoint);
    defer gpa.free(bytes);
    var cursor: disk.Cursor = .{ .data = bytes };
    var ck = try th.init_checker(&m, .{});
    defer ck.deinit();
    try ck.load_symmetry();
    const hdr = try @import("general_bfs.zig").Checker.read_ckpt_header(&cursor);
    var bad: disk.Cursor = .{ .data = &.{ 2, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0 } };
    try testing.expectError(error.CorruptData, ck.decode_ckpt_perm_outdeg(&bad, hdr));
}

test "BSGS explicit S9 from a cycle and transposition promotes after certification" {
    const src =
        \\---- MODULE Cycle ----
        \\EXTENDS TLC
        \\CONSTANTS a,b,c,d,e,f,g,h,i
        \\VARIABLE x
        \\Cycle9 == (a :> b) @@ (b :> c) @@ (c :> d) @@ (d :> e) @@ (e :> f) @@
        \\          (f :> g) @@ (g :> h) @@ (h :> i) @@ (i :> a)
        \\Sym == {Cycle9, (a :> b) @@ (b :> a)}
        \\Init == x = a
        \\Next == UNCHANGED x
        \\====
    ;
    const cfg = "CONSTANTS a=a b=b c=c d=d e=e f=f g=g h=h i=i\n" ++
        "INIT Init\nNEXT Next\nSYMMETRY Sym\n";
    var model: th.Model = undefined;
    try th.open_model(&model, src, cfg);
    defer model.deinit();
    var ck = try th.init_checker(&model, .{});
    defer ck.deinit();
    var r = try ck.result(try ck.run());
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(9, ck.direct_sym.elem_count);
    try testing.expectEqual(1, ck.direct_sym.block_count);
    try testing.expectEqual(0, ck.perms.items.len);
    try testing.expect(ck.bsgs == null);
}

test "BSGS order certificate separates diagonal S21 even beyond u64" {
    var cycle: Map = .empty;
    defer cycle.deinit(gpa);
    var swap: Map = .empty;
    defer swap.deinit(gpa);
    for ([_]u32{ 0, 21 }) |off| {
        for (0..21) |i| try cycle.put(gpa, off + @as(u32, @intCast(i)), off +
            @as(u32, @intCast((i + 1) % 21)));
        try swap.put(gpa, off, off + 1);
        try swap.put(gpa, off + 1, off);
        var group = try chain.BsgsGroup.build(gpa, &.{ cycle, swap });
        defer group.deinit();
        try testing.expect(group.order_at_most(std.math.maxInt(u64)) == null);
        try testing.expectEqual(off == 0, group.full_product());
    }
}

test "BSGS malformed evaluated generator has Java's diagnostic and exit code" {
    const src =
        \\---- MODULE Range ----
        \\EXTENDS TLC
        \\CONSTANTS a,b
        \\VARIABLE x
        \\All == {(a :> 1), (a :> a) @@ (b :> b), (a :> b) @@ (b :> a)}
        \\Sym == All
        \\Init == x \in {a,b}
        \\Next == UNCHANGED x
        \\====
    ;
    var model: th.Model = undefined;
    try th.open_model(&model, src, "CONSTANTS a=a b=b\nINIT Init\nNEXT Next\nSYMMETRY Sym\n");
    defer model.deinit();
    var r = try model.check(.{});
    defer r.deinit(gpa);
    try testing.expectEqual(255, r.exit_code());
    try testing.expectEqualStrings(
        "Symmetry function must have model values as domain and range.",
        r.message.?,
    );
}

fn brute_bsgs_canonical(
    ck: anytype,
    group: *const chain.BsgsGroup,
    base: []const val.ValueId,
    out: []val.ValueId,
) !void {
    const unpacked = @import("general_bfs_seval_unpacked.zig");
    assert(base.len == out.len);
    assert(group.base.len > 0);
    const n = group.names.len;
    const order = group.order_at_most(256).?;
    const pool = &ck.env.pool;
    @memcpy(out, base);
    const Ctx = struct {
        g: *const chain.BsgsGroup,
        img: []const u32,
        memo: *val.EpochMap(u64, val.ValueId),
        fn lookup(
            self: *const @This(),
            p: *val.ValuePool,
            id: val.ValueId,
            _: u32,
        ) val.Error!?val.ValueId {
            assert(id != val.none);
            assert(self.g.base.len > 0);
            const e = p.get(id);
            return switch (e.tag) {
                .bool_v, .int_v, .str_v, .interval => id,
                .model_v => if (self.g.index.get(e.a)) |idx|
                    try p.mk_model(self.g.names[self.img[idx]])
                else
                    id,
                else => self.memo.get(id),
            };
        }
    };
    var img: [16]u32 = undefined;
    var tmp: [16]u32 = undefined;
    var cand: [8]val.ValueId = undefined;
    for (0..order) |word| {
        var idx = word;
        for (0..n) |i| img[i] = @intCast(i);
        for (0..group.base.len) |d| {
            const cnt = group.children(d);
            group.descend(d, idx % cnt, img[0..n], tmp[0..n]);
            @memcpy(img[0..n], tmp[0..n]);
            idx /= cnt;
        }
        ck.perm_memo.clear();
        var ctx: Ctx = .{ .g = group, .img = img[0..n], .memo = &ck.perm_memo };
        for (base, 0..) |id, vi| {
            cand[vi] = try unpacked.permute_with(ck, id, 0, &ctx, Ctx.lookup);
        }
        for (0..base.len) |vi| {
            const ord = try pool.value_cmp(cand[vi], out[vi]);
            if (ord == .lt) {
                @memcpy(out, cand[0..base.len]);
                break;
            }
            if (ord == .gt) break;
        }
    }
    ck.perm_memo.clear();
}

test "BSGS prefix pruning matches brute-force on cyclic, diagonal, product, and nested schemas" {
    // Diagonal S3 x C2 on 6 atoms (order 12) + product C3 x C3 on 6 atoms (order 9).
    const src =
        \\---- MODULE BsgsPrune ----
        \\EXTENDS TLC
        \\CONSTANTS a0,a1,a2,b0,b1,b2
        \\VARIABLES x,y,z
        \\G1 == (a0 :> a1) @@ (a1 :> a2) @@ (a2 :> a0) @@ (b0 :> b1) @@ (b1 :> b2) @@ (b2 :> b0)
        \\G2 == (a0 :> a1) @@ (a1 :> a0) @@ (a2 :> a2) @@ (b0 :> b1) @@ (b1 :> b0) @@ (b2 :> b2)
        \\Sym == {G1, G2}
        \\Init == x = <<a0, b0>> /\ y = [k |-> a0, m |-> <<b0, a1>>] /\ z = {a0, b1}
        \\Next == UNCHANGED <<x,y,z>>
        \\====
    ;
    const cfg = "CONSTANTS a0=a0 a1=a1 a2=a2 b0=b0 b1=b1 b2=b2\n" ++
        "INIT Init\nNEXT Next\nSYMMETRY Sym\n";
    var m: th.Model = undefined;
    try th.open_model(&m, src, cfg);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{});
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expect(ck.perms.items.len > 0);
    ck.bsgs = try chain.BsgsGroup.build(gpa, ck.perms.items);
    const group = &ck.bsgs.?;
    const pool = &m.env.pool;
    const ka = m.env.strings.lookup("k").?;
    const km = m.env.strings.lookup("m").?;
    var mvs: [6]val.ValueId = undefined;
    for ([_][]const u8{ "a0", "a1", "a2", "b0", "b1", "b2" }, 0..) |nm, i| {
        mvs[i] = try pool.mk_model(m.env.strings.lookup(nm).?);
    }
    var prng = std.Random.DefaultPrng.init(0xB565_920E);
    const rnd = prng.random();
    var total_pruned: u64 = 0;
    for (0..40) |_| {
        const ax = mvs[rnd.uintLessThan(usize, 3)];
        const bx = mvs[3 + rnd.uintLessThan(usize, 3)];
        const ay = mvs[rnd.uintLessThan(usize, 3)];
        const by = mvs[3 + rnd.uintLessThan(usize, 3)];
        const az = mvs[rnd.uintLessThan(usize, 3)];
        const bz = mvs[3 + rnd.uintLessThan(usize, 3)];
        const st = [3]val.ValueId{
            try pool.mk_tuple(&.{ ax, bx }),
            try pool.mk_record(&.{ ka, km }, &.{ ay, try pool.mk_tuple(&.{ by, az }) }),
            try pool.mk_set(&.{ az, bz }),
        };
        var brute: [3]val.ValueId = undefined;
        try brute_bsgs_canonical(&ck, group, &st, &brute);
        var stats: search.SearchStats = .{};
        const got = try search.canonical_with_stats(&ck, &st, &stats);
        for (got, brute) |g, b| {
            try testing.expectEqual(std.math.Order.eq, try pool.value_cmp(g, b));
        }
        total_pruned += stats.prefix_pruned;
        m.env.reset_scratch();
    }
    try testing.expect(total_pruned > 0);
}

test "BSGS 47-atom Cycles prunes cosets inside ordered tuple prefix" {
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(gpa);
    var cfg: std.ArrayList(u8) = .empty;
    defer cfg.deinit(gpa);
    try build_cycles_47(&source, &cfg, true, false);
    var model: th.Model = undefined;
    try th.open_model(&model, source.items, cfg.items);
    defer model.deinit();
    var ck = try th.init_checker(&model, .{ .exact_keys = true });
    defer ck.deinit();
    try ck.load_symmetry();
    const pool = &model.env.pool;
    // Rotate every cycle by 1 step so the canonical form is far from the identity.
    var elems: [47]val.ValueId = undefined;
    var off: usize = 0;
    for (cycle_lengths) |length| {
        for (0..length) |i| {
            var nb: [8]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "q{d:0>2}", .{off + (i + 1) % length});
            elems[off + i] = try pool.mk_model(model.env.strings.lookup(nm).?);
        }
        off += length;
    }
    const tup = try pool.mk_tuple(&elems);
    var stats: search.SearchStats = .{};
    const got = try search.canonical_with_stats(&ck, &.{tup}, &stats);
    try testing.expect(stats.prefix_pruned > 0);
    try testing.expectEqual(@as(u64, 0), stats.compare_calls);
    try testing.expect(stats.nodes_visited < 200);
    // First element of each cycle must be canonicalized back to q00, q03, q08, q15, q23, q34.
    const kids = pool.kids_slice(got[0]);
    for ([_]struct { idx: usize, nm: []const u8 }{
        .{ .idx = 0, .nm = "q00" },
        .{ .idx = 3, .nm = "q03" },
        .{ .idx = 8, .nm = "q08" },
        .{ .idx = 15, .nm = "q15" },
        .{ .idx = 23, .nm = "q23" },
        .{ .idx = 34, .nm = "q34" },
    }) |chk| {
        const want = try pool.mk_model(model.env.strings.lookup(chk.nm).?);
        try testing.expectEqual(std.math.Order.eq, try pool.value_cmp(want, kids[chk.idx]));
    }
}
