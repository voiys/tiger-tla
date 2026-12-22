//! Core BFS, Store, constraint, symmetry, VIEW, frontier replay, and caching tests.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const general_bfs = @import("general_bfs.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const intern = @import("intern.zig");
const test_support = @import("test_support.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const FpSet128 = fpset_mod.FpSet128;
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;
const run_general_bfs = general_bfs.run_general_bfs;

test "FpSet128 stores, finds, grows and handles zero fingerprints without remapping" {
    var s = try FpSet128.init(testing.allocator, 16);
    defer s.deinit(testing.allocator);
    var k: u32 = 0;
    while (k < 1000) : (k += 1) {
        const fp: value.Fp128 = .{ .lo = mix64(k + 1), .hi = mix64_b(k + 1) };
        try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, fp, k));
    }
    const fp8: value.Fp128 = .{ .lo = mix64(8), .hi = mix64_b(8) };
    const fp1000: value.Fp128 = .{ .lo = mix64(1000), .hi = mix64_b(1000) };
    const fp5000: value.Fp128 = .{ .lo = mix64(5000), .hi = mix64_b(5000) };
    try testing.expectEqual(@as(?u32, 7), try s.put(testing.allocator, fp8, 99));
    try testing.expectEqual(@as(?u32, 999), s.get(fp1000));
    try testing.expectEqual(@as(?u32, null), s.get(fp5000));
    try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, .zero, 1));
    try testing.expectEqual(@as(?u32, 1), s.get(.zero));
    // Verify insert_new + ProbeIter returns all colliding entries.
    try s.insert_new(testing.allocator, .zero, 42);
    try s.insert_new(testing.allocator, .zero, 99);
    var seen_zero: u32 = 0;
    var it = s.probe(.zero);
    while (it.next()) |id| {
        if (id == 1 or id == 42 or id == 99) seen_zero += 1;
    }
    try testing.expectEqual(@as(u32, 3), seen_zero);
}

test "Store: lost update found with 13 generated, 12 distinct, depth 5" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try th.build_store(b, &m);
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try testing.expectEqual(@as(u64, 13), r.generated);
    try testing.expectEqual(@as(u64, 12), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 3), r.queue);
    try testing.expectEqual(@as(u64, 1), r.init_generated);
    const want =
        \\State 1: <Initial predicate>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "load", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 2: <Load("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 3: <Load("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "save"]
        \\/\ memory = 0
        \\
        \\State 4: <Save("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "save"]
        \\/\ memory = 1
        \\
        \\State 5: <Save("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "done"]
        \\/\ memory = 1
        \\
    ;
    try testing.expectEqualStrings(want, r.trace_text.?);
}

test "Store without the invariant: full state space, deadlock, outdegree, graph" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try th.build_store(b, &m);
    m.cfg.invariants.clearRetainingCapacity();
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // fasttlc: 15 generated, 13 distinct, depth 5, outdegree avg 1 (min 0, max 2, p95 2)
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 15), r.generated);
    try testing.expectEqual(@as(u64, 13), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 0), r.queue);
    try testing.expectEqual(
        types.OutdegreeStats{ .min = 0, .avg = 1, .p95 = 2, .max = 2 },
        r.outdegree,
    );
    m.env.check_deadlock = true;
    var g = types.CsrGraph.init_empty();
    defer g.deinit(testing.allocator);
    var r2 = try run_general_bfs(testing.allocator, &m.env, .{}, &g);
    defer r2.deinit(testing.allocator);
    // fasttlc: deadlock after Load("a"), Save("a"), Load("b"), Save("b"); 15 / 13, 2 on queue
    try testing.expectEqual(types.CheckStatus.deadlock, r2.status);
    try testing.expectEqual(@as(u64, 15), r2.generated);
    try testing.expectEqual(@as(u64, 13), r2.distinct);
    try testing.expectEqual(@as(u64, 2), r2.queue);
    try testing.expectEqual(r2.distinct, g.state_count);
    const tr = r2.trace_text.?;
    const order = [_][]const u8{ "<Load(\"a\")", "<Save(\"a\")", "<Load(\"b\")", "<Save(\"b\")" };
    var at: usize = 0;
    for (order) |needle| {
        const i = std.mem.indexOfPos(u8, tr, at, needle) orelse return error.TestUnexpectedResult;
        at = i + needle.len;
    }
}

test "CONSTRAINT bounds the search but invariants still see rejected states" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(.eq, &.{ b.primed("x"), b.op(.add, &.{ b.id("x"), b.int(1) }) }),
    );
    const cons = b.def("Small", &.{}, b.op(.lt, &.{ b.id("x"), b.int(3) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(4) }));
    const root = b.module("C", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next, cons, inv });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.constraints.append(testing.allocator, b.s("Small"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored; x = 3 is generated from 2 but outside the constraint
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    try testing.expectEqual(@as(u64, 4), r.generated);
    m.cfg.invariants.clearRetainingCapacity();
    m.env.invariants.items[0].node = b.op(.lt, &.{ b.id("x"), b.int(3) });
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.generated);
}

test "runtime errors and assertion failures carry a trace" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(1) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(
            .eq,
            &.{
                b.primed("x"),
                b.op(.div_floor, &.{ b.int(1), b.op(.sub, &.{ b.id("x"), b.int(1) }) }),
            },
        ),
    );
    const root = b.module("E", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    try testing.expect(
        std.mem.indexOf(u8, r.message.?, "The second argument of \\div is 0.") != null,
    );
    try testing.expect(
        std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\nx = 1\n"),
    );
}

test "SPECIFICATION, model-value constants, SYMMETRY and VIEW match fasttlc" {
    // fasttlc: 13 generated / 8 distinct / depth 4; with SYMMETRY or VIEW: 7 / 4 / 4
    try th.expect_sym(.plain, 13, 8);
    try th.expect_sym(.symmetry, 7, 4);
    try th.expect_sym(.view, 7, 4);
}

test "ACTION_CONSTRAINT prunes steps and ALIAS rewrites the trace" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const step = b.op(.add, &.{ b.id("x"), b.int(1) });
    const next = b.def("Next", &.{}, b.op(.eq, &.{ b.primed("x"), step }));
    const small = b.def("SmallStep", &.{}, b.op(.lt, &.{ b.primed("x"), b.int(4) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(2) }));
    const field_list = [_]ast.FieldNode{
        .{ .name = b.s("x"), .node = b.id("x") },
        .{ .name = b.s("nx"), .node = b.primed("x") },
    };
    const nodes = &m.store.field_nodes;
    const fields = try ast.AstStore.add_slice(ast.FieldNode, nodes, testing.allocator, &field_list);
    const alias = b.def("Alias", &.{}, b.n(.{ .record = fields }));
    const ds = &.{ init, next, small, inv, alias };
    const root = b.module("A", &.{"Naturals"}, &.{"x"}, &.{}, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.action_constraints.append(testing.allocator, b.s("SmallStep"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    m.cfg.alias = b.s("Alias");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored before Inv fails on x = 2 (generated 3)
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u64, 3), r.generated);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    const want_tail = "State 3: <Next line 0, col 0 to line 0, col 0 of module A>\n" ++
        "/\\ x = 2\n/\\ nx = 2\n";
    try testing.expect(std.mem.endsWith(u8, r.trace_text.?, want_tail));
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "/\\ x = 0\n/\\ nx = 1\n") != null);
    m.env.invariants.clearRetainingCapacity();
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    // 0 -> 1 -> 2 -> 3 stored; the step 3 -> 4 is generated but cut by the action constraint
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.distinct);
    try testing.expectEqual(@as(u64, 5), r2.generated);
}

test "SYMMETRY closes Permutations(N) \\cup Permutations(D) under composition" {
    var m: th.Model = undefined;
    const b = try m.init();
    defer m.deinit();
    try th.add_model_set(b, &m, "N", &.{ "n1", "n2" });
    try th.add_model_set(b, &m, "D", &.{ "d1", "d2" });
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.in_set, &.{ b.id("x"), b.id("N") }),
        b.op(.in_set, &.{ b.id("y"), b.id("D") }),
    }));
    const unch = b.op(.tuple, &.{ b.id("x"), b.id("y") });
    const next = b.def("Next", &.{}, b.op(.unchanged, &.{unch}));
    const sym = b.def("Sym", &.{}, b.op(.cup, &.{
        b.app("Permutations", &.{b.id("N")}),
        b.app("Permutations", &.{b.id("D")}),
    }));
    const ds = &.{ init, next, sym };
    const root = b.module("SymUnion", &.{"TLC"}, &.{ "x", "y" }, &.{ "N", "D" }, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    m.cfg.symmetry = b.s("Sym");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 1), r.distinct);
    try testing.expectEqual(@as(u64, 5), r.generated);
}

const replay_model =
    \\---- MODULE Replay ----
    \\EXTENDS Naturals
    \\CONSTANT Limit
    \\VARIABLES x, payload
    \\vars == <<x, payload>>
    \\Init == x = 0 /\ payload = <<"root">>
    \\Step == /\ x < Limit
    \\        /\ x' = x + 1
    \\        /\ payload' = [value |-> x', previous |-> payload]
    \\Next == Step
    \\Inv == x < Limit
    \\SafeStep == [][x' # Limit]_vars
    \\====
;

test "frontier traces match retained traces at depths zero, one, five, and twenty" {
    for ([_]u32{ 0, 1, 5, 20 }) |steps| {
        var model: th.Model = undefined;
        _ = try model.init();
        defer model.deinit();
        var cfg_buffer: [128]u8 = undefined;
        const cfg = try std.fmt.bufPrint(
            &cfg_buffer,
            "INIT Init\nNEXT Next\nCONSTANT Limit = {d}\nINVARIANT Inv\n",
            .{steps},
        );
        try th.parse_test_model(&model, replay_model, cfg);
        try th.expect_replayed_trace(&model, .invariant, steps);
    }
}

test "frontier traces replay deadlocks and failing action properties" {
    const options = [_]struct { suffix: []const u8, status: types.CheckStatus }{
        .{ .suffix = "", .status = .deadlock },
        .{ .suffix = "PROPERTY SafeStep\n", .status = .action_property },
    };
    for (options) |option| {
        var model: th.Model = undefined;
        _ = try model.init();
        defer model.deinit();
        const cfg = try std.fmt.allocPrint(
            testing.allocator,
            "INIT Init\nNEXT Next\nCONSTANT Limit = 5\n{s}",
            .{option.suffix},
        );
        defer testing.allocator.free(cfg);
        try th.parse_test_model(&model, replay_model, cfg);
        try th.expect_replayed_trace(&model, option.status, 5);
    }
}

test "VIEW replay follows the first concrete state and includes a rejected state" {
    var model: th.Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nCONSTRAINT Keep\nINVARIANT Inv\nALIAS Alias\n";
    try th.parse_test_model(&model, th.view_model, cfg);
    try th.expect_replayed_trace(&model, .invariant, 3);

    var r = try model.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 6), r.distinct);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "choice = 2") == null);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "nextX = 6") != null);
}

test "frontier releases expanded values without promoting them" {
    var model: th.Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 40\nCHECK_DEADLOCK FALSE\n";
    try th.parse_test_model(&model, replay_model, cfg);

    const permanent_count = model.env.pool.perm_count();
    var checker = try th.init_checker(&model, .{});
    defer checker.deinit();
    const result = try checker.run();
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u32, 41), checker.count());
    try testing.expectEqual(@as(usize, 2), checker.states.items.len);
    try testing.expectEqual(@as(u32, 0), model.env.pool.scratch_count());
    // The string atom and the single initial tuple are permanent.
    try testing.expectEqual(permanent_count + 2, model.env.pool.perm_count());
    const frontier = checker.frontier.?;
    try testing.expectEqual(checker.count(), frontier.first);
    try testing.expectEqual(@as(usize, 0), frontier.curr_rows.capacity);
    try testing.expectEqual(@as(usize, 0), frontier.next_level_arena.entries.capacity);
}

fn replay_with_allocator(
    gpa: std.mem.Allocator,
    source: []const u8,
    config: []const u8,
    distinct: u64,
) !void {
    assert(config.len > 0);
    assert(distinct > 0);
    var model: th.Model = undefined;
    try th.open_model(&model, source, config);
    defer model.deinit();
    var result = try run_general_bfs(gpa, &model.env, .{}, null);
    defer result.deinit(gpa);
    assert(result.status == .invariant);
    try testing.expectEqual(distinct, result.distinct);
}

test "frontier and replay handle all checker allocation failures" {
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 5\nINVARIANT Inv\n";
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ replay_model, cfg, 6 },
    );
}

test "function set membership keeps singleton unions symbolic" {
    const source =
        \\---- MODULE Symbolic ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = [f |-> [i \in 1..10 |-> 0]]
        \\Next == UNCHANGED x
        \\TypeOk == x \in [f: UNION { [1..10 -> 0..10] }]
        \\====
    ;
    var model: th.Model = undefined;
    try th.open_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT TypeOk\n");
    defer model.deinit();
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 1), result.distinct);
}

test "SYMMETRY replay preserves the concrete first-discovered representative" {
    const source =
        \\---- MODULE ReplaySymmetry ----
        \\EXTENDS Naturals, FiniteSets, TLC
        \\CONSTANT Nodes
        \\VARIABLE picked
        \\Init == picked = {}
        \\Next == \E n \in Nodes \ picked : picked' = picked \cup {n}
        \\Sym == Permutations(Nodes)
        \\Inv == Cardinality(picked) < 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Nodes = {a, b, c}\nSYMMETRY Sym\nINVARIANT Inv\n";
    var model: th.Model = undefined;
    try th.open_model(&model, source, cfg);
    defer model.deinit();
    try th.expect_replayed_trace(&model, .invariant, 3);
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ source, cfg, 4 },
    );
}

test "effectful transitions retain states for tracing and execute once per expansion" {
    const source =
        \\---- MODULE ReplayEffects ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == PrintT(x) /\ x' = x + 1
        \\Inv == x < 3
        \\====
    ;
    var model: th.Model = undefined;
    try th.open_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer model.deinit();

    const gpa = testing.allocator;
    var checker = try th.init_checker(&model, .{});
    defer checker.deinit();
    try testing.expect(checker.frontier == null);
    var result = try checker.result(try checker.run());
    defer result.deinit(gpa);
    try testing.expectEqualStrings("0\n1\n2\n", model.env.ctx.print_log.items);
    try testing.expectEqual(types.CheckStatus.invariant, result.status);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u8, result.trace_text.?, "\nState "));
}

test "replay preserves lazy bindings of a failing successor for ALIAS" {
    const source =
        \\---- MODULE ReplayAliasFailure ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x = 0 /\ s = {0}
        \\Next == /\ x' = x + 1
        \\        /\ s' = IF x' = 3 THEN {n \in Nat : n < x} ELSE {x'}
        \\Alias == [x |-> x, includesZero |-> 0 \in s]
        \\====
    ;
    var model: th.Model = undefined;
    try th.open_model(&model, source, "INIT Init\nNEXT Next\nALIAS Alias\n");
    defer model.deinit();
    try th.expect_replayed_trace(&model, .runtime_error, 3);

    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    const trace = result.trace_text.?;
    try testing.expect(std.mem.endsWith(u8, trace, "/\\ x = 3\n/\\ includesZero = TRUE\n"));
}

test "action-position lazy function applications enumerate branches and primed assignments" {
    const source =
        \\---- MODULE ActionFcnApply ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Safe(b) == LET SA[bb \in 0..2] ==
        \\               \/ bb = 0
        \\               \/ bb > 0 /\ \E q \in {1, 2} : SA[bb - 1]
        \\           IN SA[b]
        \\Next == /\ Safe(2)
        \\        /\ ([k \in {0, 1} |-> k = 1 /\ x' = (x + 1) % 2])[1]
        \\====
    ;
    var model: th.Model = undefined;
    try th.open_model(&model, source, "INIT Init\nNEXT Next\n");
    defer model.deinit();
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 2), result.distinct);
    // TLC 1.8.0 (350f5ea6): state-level `SA[b]` evaluates as a single boolean value (no duplicate
    // disjunction successors), while action-level `[k |-> ... x' = ...][1]` assigns `x'`:
    // 1 init + 2*1 = 3 generated.
    try testing.expectEqual(@as(u64, 3), result.generated);
}

test "zero-arity constant def caching: TLCGet is not cached, RandomElement is cached" {
    const tlc_get_spec =
        \\---- MODULE NoCacheTlcGet ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\L == TLCGet("level")
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == L < 2
        \\====
    ;
    var m1: th.Model = undefined;
    try th.open_model(&m1, tlc_get_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer m1.deinit();
    var r1 = try m1.check(.{});
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r1.status);
    try testing.expectEqual(@as(u64, 2), r1.distinct);

    const rand_spec =
        \\---- MODULE CacheRandConst ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\R == RandomElement(1..10000)
        \\S == {R}
        \\Init == x = R
        \\Next == \E v \in S : x' = v
        \\Inv == x = R
        \\====
    ;
    var m2: th.Model = undefined;
    try th.open_model(&m2, rand_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer m2.deinit();
    var r2 = try m2.check(.{});
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 1), r2.distinct);
}

fn bfs_from_store(
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *ast.AstStore,
    root: ast.ModuleId,
    cfg_text: []const u8,
) !struct { status: types.CheckStatus, generated: u64, distinct: u64, depth: u32 } {
    var cfg: ast.CfgSpec = undefined;
    ast.CfgSpec.init_in_place(&cfg);
    defer cfg.deinit(gpa);
    try cfg_parser.parse(gpa, strings, cfg_text, &cfg);
    var env: eval.ModelEnv = undefined;
    try env.init_in_place(gpa, strings, store, root, &cfg);
    defer env.deinit();
    var res = try run_general_bfs(gpa, &env, .{}, null);
    defer res.deinit(gpa);
    return .{
        .status = res.status,
        .generated = res.generated,
        .distinct = res.distinct,
        .depth = res.depth,
    };
}

test "pcal elaborate matches parse(translate) BFS state counts and verdicts" {
    const gpa = testing.allocator;
    const Case = struct {
        name: []const u8,
        src: []const u8,
        cfg: []const u8,
        ext: []const []const u8,
    };
    const cases = [_]Case{
        .{
            .name = "PcalCount",
            .src = "---- MODULE PcalCount ----\nEXTENDS Naturals\n" ++
                "(* --algorithm PcalCount {\n" ++
                "  variables x = 0;\n" ++
                "  {\n" ++
                "    Loop: while (x < 4) { x := x + 1; }\n" ++
                "  }\n" ++
                "} *)\n====\n",
            .cfg = "INIT Init\nNEXT Next\n",
            .ext = &.{"Naturals"},
        },
        .{
            .name = "PcalBranch",
            .src = "---- MODULE PcalBranch ----\nEXTENDS Naturals, Sequences\n" ++
                "(* --fair algorithm PcalBranch {\n" ++
                "  variables lock = \"free\", ver = 0, commits = 0;\n" ++
                "  define { Procs == {1, 2} MaxCommits == 2 }\n" ++
                "  process (p \\in Procs)\n" ++
                "    variables localVer = 0;\n" ++
                "  {\n" ++
                "    idle: while (commits < MaxCommits) {\n" ++
                "      claim: localVer := ver;\n" ++
                "      acquire: await lock = \"free\"; lock := self;\n" ++
                "      work: if (localVer = ver) {\n" ++
                "        commit: ver := ver + 1 || commits := commits + 1 || lock := \"free\";\n" ++
                "      } else {\n" ++
                "        abort: lock := \"free\";\n" ++
                "      }\n" ++
                "    }\n" ++
                "  }\n" ++
                "} *)\n====\n",
            .cfg = "INIT Init\nNEXT Next\n",
            .ext = &.{ "Naturals", "Sequences" },
        },
        .{
            .name = "Collide",
            .src = "---- MODULE Collide ----\n" ++
                "(* --algorithm Collide {\n" ++
                "  variable pcalInternal0_x = 0;\n" ++
                "  { L: pcalInternal0_x := 1; }\n" ++
                "} *)\n====\n",
            .cfg = "INIT Init\nNEXT Next\n",
            .ext = &.{},
        },
        .{
            .name = "Capture",
            .src = "---- MODULE Capture ----\nEXTENDS Naturals\n" ++
                "(* --algorithm Capture {\n" ++
                "  variable x = 0;\n" ++
                "  define { pcalInternal0_1 == 99 Ok == x \\in {0, 100, 101} }\n" ++
                "  { L: with (v \\in {1, 2}) { x := v + pcalInternal0_1; } }\n" ++
                "} *)\n====\n",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Ok\n",
            .ext = &.{"Naturals"},
        },
    };
    for (cases) |c| {
        var p1: intern.StringPool = undefined;
        var s1: ast.AstStore = undefined;
        const m1 = try test_support.parse_translated_pcal(gpa, c.src, &p1, &s1);
        defer s1.deinit(gpa);
        defer p1.deinit(gpa);
        const r1 = try bfs_from_store(gpa, &p1, &s1, m1, c.cfg);

        var p2: intern.StringPool = undefined;
        var s2: ast.AstStore = undefined;
        var el = (try test_support.elaborate_pcal_into_store(
            gpa,
            c.src,
            c.name,
            c.ext,
            &p2,
            &s2,
        )) orelse return error.TestUnexpectedResult;
        defer el.deinit(gpa);
        defer s2.deinit(gpa);
        defer p2.deinit(gpa);
        const r2 = try bfs_from_store(gpa, &p2, &s2, el.module_id, c.cfg);
        try testing.expectEqual(r1.status, r2.status);
        try testing.expectEqual(r1.generated, r2.generated);
        try testing.expectEqual(r1.distinct, r2.distinct);
        try testing.expectEqual(r1.depth, r2.depth);
    }
}
