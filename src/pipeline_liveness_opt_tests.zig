//! Differential controls for raw fairness witnesses, projection keys and ordered refinement.
const std = @import("std");
const testing = std.testing;
const Model = @import("pipeline_base.zig").Model;
const Pool = @import("value.zig").ValuePool;
const ir = @import("general_ir.zig");
const row = @import("packed_row.zig");
const core = @import("pipeline_core_tests.zig");
const opt = @import("pipeline_live_enabled_opt.zig");
const cache = @import("general_bfs_refinement_cache.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const types = @import("types.zig");

const cut =
    \\---- MODULE Cut ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\Init == x = 0
    \\Next == x' = 1 \/ x' = 0
    \\Keep == x = 0
    \\Stay == x' = 0
    \\Spec == Init /\ [][Next]_x
    \\Weak == WF_x(Next)
    \\Strong == SF_x(Next)
    \\Other == WF_x(x' = 1)
    \\StrongOther == SF_x(x' = 1)
    \\Quotient == WF_(x \div 2)(Next)
    \\====
;

test "P3D: both constraints cut the only changing WF and SF witnesses" {
    for ([_][]const u8{ "CONSTRAINT Keep", "ACTION_CONSTRAINT Stay" }) |constraint| {
        for ([_][]const u8{ "Weak", "Strong", "Other", "StrongOther" }) |prop| {
            var buf: [128]u8 = undefined;
            const cfg = try std.fmt.bufPrint(
                &buf,
                "SPECIFICATION Spec\n{s}\nPROPERTY {s}\n",
                .{ constraint, prop },
            );
            for ([_]u32{ 1, 4, 8 }) |workers| {
                var r = core.check_text(cut, cfg, .{ .workers = workers });
                defer r.deinit(testing.allocator);
                try testing.expectEqual(types.CheckStatus.property, r.status);
                try core.expect_counts(&r, 3, 1, 1);
            }
        }
    }
    try core.expect_text(cut, "SPECIFICATION Spec\nPROPERTY Quotient\n", .{}, .{ .status = .ok });
}

test "P3D: extra fair action and failing body on a mapped stutter" {
    const tla =
        \\---- MODULE Extra ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Next == x' = 0
        \\Spec == x = 0 /\ [][Next]_x
        \\Fair == SF_x(x' = 1)
        \\Bad == [][x' = 1 \div x]_x
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY ";
    try core.expect_text(tla, cfg ++ "Fair\n", .{}, .{ .status = .property });
    try core.expect_text_exit(tla, cfg ++ "Bad\n", .{}, .runtime_error, 75);
}

test "P3D: Lamport p38 aliasing leaves independent abstract primed bindings" {
    const gpa = testing.allocator;
    var io = @import("test_support.zig").TmpIo.init(gpa);
    defer io.deinit();
    try io.write_file("AbsAlias.tla",
        \\---- MODULE AbsAlias ----
        \\VARIABLES x,y
        \\M == x' = x /\ y' # y
        \\Raw == ENABLED M
        \\En == ENABLED (y' \in {0,1} /\ M)
        \\====
    );
    try io.write_file("AliasWitness.tla",
        \\---- MODULE AliasWitness ----
        \\EXTENDS Naturals
        \\VARIABLE z
        \\A == INSTANCE AbsAlias WITH x <- z, y <- z
        \\Next == z' = 1 - z
        \\Spec == z = 0 /\ [][Next]_z
        \\Never == [][~A!M]_z
        \\Inv == A!En
        \\Raw == A!Raw
        \\====
    );
    const path = try io.join(gpa, "AliasWitness.tla");
    defer gpa.free(path);
    for ([_][]const u8{ "Inv", "Raw" }, [_]u8{ 0, 75 }) |inv, exit| {
        var buf: [128]u8 = undefined;
        const cfg = try std.fmt.bufPrint(
            &buf,
            "SPECIFICATION Spec\nPROPERTY Never\nINVARIANT {s}\n",
            .{inv},
        );
        try io.write_file("AliasWitness.cfg", cfg);
        var r = core.check_path(path, .{});
        defer r.deinit(gpa);
        try testing.expectEqual(exit, r.exit_code());
    }
}

test "P3D: unpublished frontier and interrupted source cannot seed a negative" {
    var e: opt.Evidence = .{ .atom = 0, .variables = 1 };
    defer e.words.deinit(testing.allocator);
    try e.reserve(testing.allocator, 65);
    var pool: Pool = undefined;
    e.observe(&pool, 64, &.{Pool.mk_small_int(0)}, &.{Pool.mk_small_int(1)});
    try testing.expectEqual(@as(u64, 1), e.words.items[1]);
    var r: types.CheckResult = .{ .status = .ok, .completed_expands = 64 };
    try testing.expect(!e.publish(&r, 65));
    r.completed_expands = 65;
    r.cancelled = true;
    try testing.expect(!e.publish(&r, 65));
    r.cancelled = false;
    try testing.expect(e.publish(&r, 65));
}

test "P3D: ordered pair and endpoint collisions require exact keys" {
    const a: cache.Key = .{ .words = .{ 1, 2, 3, 4 } };
    var b = a;
    for (2..128) |x| {
        b.words[0] = @intCast(x);
        if (a.index(0, 2) == b.index(0, 2)) break;
    }
    try testing.expectEqual(a.index(0, 2), b.index(0, 2));
    try testing.expect(!a.raw().eql(b.raw()));
    var schema: row.PackedSchema = .{ .active = true, .total_slots = 1 };
    const leaves: row.PackedLeafPool = .empty;
    var pc: ir.PackedExecCtx = .{
        .schema = &schema,
        .leaves = &leaves,
        .cur_slots = &.{1},
        .nxt_slots = &.{2},
    };
    const items = [_]ir.ImpProjItem{.{ .is_raw = true, .slot = 0, .word_mask = 0xffffffff }};
    const ab = cache.Pair.init(&items, &pc).?;
    pc.cur_slots = &.{0};
    try testing.expect(!ab.eql(cache.Pair.init(&items, &pc).?));
    pc.cur_slots = &.{2};
    pc.nxt_slots = &.{1};
    try testing.expect(!ab.eql(cache.Pair.init(&items, &pc).?));
}

test "P3D: projected raw slots survive exact eviction and separate bound atoms" {
    const gpa = testing.allocator;
    var pg: @import("general_bfs.zig").PackedGraph = .empty;
    defer pg.deinit(gpa);
    pg.schema.active = true;
    pg.schema.n_vars = 2;
    pg.schema.total_slots = 2;
    pg.schema.var_slot_count[0] = 1;
    pg.store = @import("packed_row.zig").PackedRowStore.init(2, true);
    try pg.store.append_row(gpa, &.{ 1, 2 });
    try pg.store.append_row(gpa, &.{ 1, 9 });
    var memo: opt.Projection = .{};
    defer memo.deinit(gpa);
    var a = try memo.probe(gpa, &pg, 1, 1, 0);
    a.store(false);
    try testing.expectEqual(false, (try memo.probe(gpa, &pg, 1, 1, 1)).hit.?);
    try testing.expect((try memo.probe(gpa, &pg, 2, 1, 0)).hit == null);
    try testing.expect((try memo.probe(gpa, &pg, 1, 3, 0)).slot == null);
    try testing.expect((try memo.probe(gpa, &pg, 1, 0, 0)).slot == null);
    for (2..100000) |i| {
        pg.store.write_row(1, &.{ @intCast(i), 2 });
        var other = try memo.probe(gpa, &pg, 1, 1, 1);
        if (other.slot != a.slot) continue;
        try testing.expect(other.hit == null);
        other.store(true);
        try testing.expect((try memo.probe(gpa, &pg, 1, 1, 0)).hit == null);
        return;
    }
    return error.TestUnexpectedResult;
}

fn load_model(tla: []const u8, cfg: []const u8) !*Model {
    std.debug.assert(tla.len != 0);
    std.debug.assert(cfg.len != 0);
    const load = @import("pipeline_load.zig");
    const gpa = testing.allocator;
    const m = try Model.create(gpa);
    errdefer m.destroy(gpa);
    m.root = try @import("parser.zig").parse_module(gpa, &m.strings, &m.store, tla);
    if (try load.parse_cfg(gpa, m, cfg)) |fail| {
        var r = fail;
        defer r.deinit(gpa);
        return error.TestUnexpectedResult;
    }
    try load.synthesize_enabled(gpa, m);
    if (try load.init_env(gpa, testing.io, m, null, false)) |fail| {
        var r = fail;
        defer r.deinit(gpa);
        return error.TestUnexpectedResult;
    }
    return m;
}

fn enabled_reads(tla: []const u8) !u64 {
    const gpa = testing.allocator;
    const m = try load_model(tla, "SPECIFICATION Spec\nPROPERTY Fair\n");
    defer m.destroy(gpa);
    const run: pipe_lowered.Run = .{
        .gpa = gpa,
        .io = testing.io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = .{ .record_graph = true },
    };
    var r: types.CheckResult = .{ .status = .ok };
    defer r.deinit(gpa);
    var low: pipe_lowered.Lowered = undefined;
    try testing.expect(try low.init_in_place(run, &r, true));
    defer low.deinit(gpa);
    for (low.live_ir.atoms) |a| {
        if (!a.is_enabled) continue;
        // The resolver assigns indices in its own order. Return declaration order.
        var mask: u64 = 0;
        for (m.env.vars.items, 0..) |name, i| {
            if (a.read_cur_mask & (@as(u64, 1) << @intCast(i)) == 0) continue;
            const ix = std.mem.indexOfScalar(u8, "ifyz", m.env.name_text(name)[0]).?;
            mask |= @as(u64, 1) << @intCast(ix);
        }
        return mask;
    }
    return 0;
}

test "P3D: dynamic reads and LET retain hidden dependencies, effects decline projection" {
    const head =
        \\---- MODULE Reads ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES i, f, y, z
        \\v == <<i,f,y,z>>
        \\Init == i = 1 /\ f = <<0,1>> /\ y = 0 /\ z = 0
        \\Next == i' = 3 - i /\ UNCHANGED <<f,y,z>>
        \\Spec == Init /\ [][Next]_v
        \\Step ==
    ;
    const tail =
        \\ /\ y' = 1 /\ UNCHANGED <<f,i,z>>
        \\Fair == SF_v(Step)
        \\====
    ;
    try testing.expectEqual(7, try enabled_reads(head ++ " f[i] = 1" ++ tail));
    try testing.expectEqual(5, try enabled_reads(head ++ " (LET G == i = 2 IN G)" ++ tail));
    try testing.expectEqual(0, try enabled_reads(head ++ " PrintT(i)" ++ tail));
}

test "P3D: deterministic replay with bidirectional EA edges on a large graph" {
    const tla =
        \\---- MODULE BothWays ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x \in 0..16383
        \\Forward == x' = (x + 1) % 16384
        \\Back == x' = (x + 16383) % 16384
        \\Next == Forward \/ Back
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\Bad == []<><<Forward>>_x
        \\Good == []<><<Next>>_x
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY ";
    var serial = core.check_text(tla, cfg ++ "Bad\n", .{});
    defer serial.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.property, serial.status);
    for ([_]u32{ 4, 8 }) |w| {
        var r = core.check_text(tla, cfg ++ "Bad\n", .{ .workers = w });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(serial.status, r.status);
        try testing.expectEqualStrings(serial.trace_text.?, r.trace_text.?);
        try core.expect_text(tla, cfg ++ "Good\n", .{ .workers = w }, .{ .status = .ok });
    }
}

test "P3D: endpoint rewind: pure AST result cannot outlive the scratch pool" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Mapping ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Mapped == <<x, x + 1>>
        \\Box == [][Mapped' = Mapped]_x
        \\====
    ;
    const m = try load_model(tla, "INIT Init\nNEXT Next\nPROPERTY Box\n");
    defer m.destroy(gpa);
    var memo: cache.AstCache = .{};
    defer memo.deinit(gpa);
    const a = &[_]u32{Pool.mk_small_int(1)};
    const b = &[_]u32{Pool.mk_small_int(2)};
    try testing.expectEqual(1, m.env.implied_actions.items.len);
    const p = m.env.implied_actions.items[0];
    try testing.expect(try memo.eval_pair(&m.env, p, a, a));
    var count: usize = 0;
    for (memo.entries) |entry| {
        if (entry.result == @import("value.zig").none) continue;
        count += 1;
        try testing.expectEqual(m.env.pool.scratch_epoch, entry.epoch);
    }
    try testing.expect(count > 0);
    try testing.expect(!try memo.eval_pair(&m.env, p, a, b));
    m.env.reset_scratch();
    _ = try m.env.pool.mk_tuple(&.{Pool.mk_small_int(99)});
    try testing.expect(!try memo.eval_pair(&m.env, p, a, b));
    try testing.expect(try memo.eval_pair(&m.env, p, b, b));
}

test "P3D: wide projections encode shard IDs losslessly or decline" {
    const shard = row.make_shard_leaf;
    try testing.expectEqual(32767, cache.narrow(32767, false).?);
    try testing.expect(cache.narrow(32768, false) == null);
    try testing.expectEqual(65535, cache.narrow(shard(63, 511), false).?);
    try testing.expect(cache.narrow(shard(0, 512), false) == null);
    try testing.expect(cache.narrow(65536, true) == null);
    const schema: row.PackedSchema = .{ .active = true, .total_slots = 8 };
    const leaves: row.PackedLeafPool = .empty;
    var words = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const pc: ir.PackedExecCtx = .{
        .schema = &schema,
        .leaves = &leaves,
        .cur_slots = &.{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .nxt_slots = &words,
    };
    var items: [8]ir.ImpProjItem = undefined;
    for (&items, 0..) |*item, i| {
        item.* = .{ .is_raw = true, .slot = @intCast(i), .word_mask = 0xffffffff };
    }
    const before = cache.Pair.init(&items, &pc).?;
    for (&words) |*v| {
        v.* += 128;
        try testing.expect(!before.eql(cache.Pair.init(&items, &pc).?));
        v.* -= 128;
    }
    words[7] = 65536;
    try testing.expect(cache.Pair.init(&items, &pc) == null);
}

test "T1662: state-guarded temporal IF lowers to 2 groups and matches TLC semantics" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE TemporalIf ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x \in {0, 1} /\ y = 0
        \\Next == /\ x' = x
        \\        /\ IF x = 0 THEN y' = 1 ELSE y' = 2
        \\Spec == Init /\ [][Next]_<<x, y>> /\ WF_<<x, y>>(Next)
        \\OkProp == IF x = 0 THEN <>(y = 1) ELSE <>(y = 2)
        \\BadThen == IF x = 0 THEN <>(y = 2) ELSE <>(y = 2)
        \\BadElse == IF x = 0 THEN <>(y = 1) ELSE <>(y = 1)
        \\NonBoolGuard == IF x THEN <>(y = 1) ELSE <>(y = 2)
        \\TempGuardOk == IF <>(y = 1) THEN <>(x = 0) ELSE <>(y = 2)
        \\TempGuardBad == IF <>(y = 1) THEN <>(y = 2) ELSE <>(y = 2)
        \\====
    ;
    const m = try load_model(tla, "SPECIFICATION Spec\nPROPERTY OkProp\n");
    defer m.destroy(gpa);
    var res: types.CheckResult = .{};
    defer res.deinit(gpa);
    var low: pipe_lowered.Lowered = undefined;
    const ok_low = try low.init_in_place(
        .{ .gpa = gpa, .io = testing.io, .env = &m.env, .enabled = &m.enabled, .opts = .{} },
        &res,
        false,
    );
    try testing.expect(ok_low);
    defer low.deinit(gpa);
    try testing.expectEqual(@as(usize, 2), low.norm.groups.items.len);

    const base = "SPECIFICATION Spec\nCHECK_DEADLOCK FALSE\nPROPERTY ";
    try core.expect_text(tla, base ++ "OkProp\n", .{}, .{ .status = .ok });
    try core.expect_text(tla, base ++ "BadThen\n", .{}, .{ .status = .property });
    try core.expect_text(tla, base ++ "BadElse\n", .{}, .{ .status = .property });
    try core.expect_text(tla, base ++ "NonBoolGuard\n", .{}, .{ .status = .runtime_error });
    try core.expect_text(tla, base ++ "TempGuardOk\n", .{}, .{ .status = .ok });
    try core.expect_text(tla, base ++ "TempGuardBad\n", .{}, .{ .status = .property });
}
