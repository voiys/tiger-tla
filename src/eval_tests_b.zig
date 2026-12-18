//! Unit tests for `eval.zig` (part B: overrides, scratch persistence, assumptions, cursors).
const std = @import("std");
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const test_support = @import("test_support.zig");
const tests_a = @import("eval_tests_a.zig");

const testing = std.testing;
const ValueId = value.ValueId;
const StrId = intern.StrId;
const DefId = ast.DefId;
const TestModel = tests_a.TestModel;
const invalid = intern.invalid_id;

test ".cfg overrides of builtin operators: Nat <- MCNat, Seq <- BoundedSeq" {
    var t: TestModel = undefined;
    const b = try t.init();
    const mc_nat = b.def("MCNat", &.{}, b.op(.dot_dot, &.{ b.int(0), b.int(3) }));
    const singles = b.n(.{ .set_map = .{
        .elem = b.op(.tuple, &.{b.id("e")}),
        .bounds = b.bounds(&.{b.bound(&.{"e"}, b.id("S"))}),
    } });
    const empty_seq = b.op(.set_enum, &.{b.op(.tuple, &.{})});
    const bseq = b.def("BoundedSeq", &.{"S"}, b.op(.cup, &.{ empty_seq, singles }));
    const m = b.module_with("M", .{
        .extends = &.{ "Naturals", "Sequences", "FiniteSets" },
        .defs = &.{ mc_nat, bseq },
    });
    try t.cfg_override(b, "Nat", "MCNat");
    try t.cfg_override(b, "Seq", "BoundedSeq");
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.app("Cardinality", &.{b.id("Nat")}), "4");
    try t.expect(b.op(.in_set, &.{ b.int(5), b.id("Nat") }), "FALSE");
    try t.expect(b.quant(true, "n", b.id("Nat"), b.op(.lt, &.{ b.id("n"), b.int(4) })), "TRUE");
    const pair = b.op(.set_enum, &.{ b.int(1), b.int(2) });
    try t.expect(b.app("Cardinality", &.{b.app("Seq", &.{pair})}), "3");
    try t.expect(b.app("Len", &.{b.op(.tuple, &.{ b.int(1), b.int(2) })}), "2");
}

test "a .cfg override of an unknown operator is a configuration error" {
    var t: TestModel = undefined;
    const b = try t.init();
    const m = b.module_with("M", .{ .extends = &.{"Naturals"} });
    try t.cfg_override(b, "NoSuchOp", "Nat");
    try testing.expectError(error.ConfigFailed, t.env.init_in_place(
        testing.allocator,
        &t.strings,
        &t.store,
        m,
        &t.cfg,
    ));
    t.deinit(false);
}

test "ModelEnv persistent helpers survive reset_scratch" {
    var t: TestModel = undefined;
    const b = try t.init();
    const val = b.def("Val", &.{}, b.id("N"));
    const scaled = b.def("Scaled", &.{"x"}, b.op(.mul, &.{ b.id("N"), b.id("x") }));
    const p_defs: []const DefId = &.{ val, scaled };
    _ = b.module_with("P", .{ .extends = &.{"Naturals"}, .consts = &.{"N"}, .defs = p_defs });
    const j = b.inst("J", "P", &.{}, &.{b.subst("N", b.int(4))}, false);
    _ = b.module_with("Mid", .{ .defs = &.{b.inst_def(j)}, .insts = &.{j} });
    const double = b.def("Double", &.{"n"}, b.op(.mul, &.{ b.id("n"), b.int(2) }));
    const set = b.def("S", &.{}, b.op(.set_enum, &.{ b.int(3), b.int(1), b.int(2) }));
    const live = b.def("Live", &.{}, b.op(.always, &.{b.op(.gt, &.{ b.id("x"), b.int(0) })}));
    const step = b.def("Inc", &.{}, b.op(.eq, &.{ b.primed("x"), b.int(1) }));
    const i = b.inst("I", "P", &.{}, &.{b.subst("N", b.int(3))}, false);
    const ix = b.inst("IX", "P", &.{}, &.{b.subst("N", b.id("x"))}, false);
    const a = b.inst("A", "Mid", &.{}, &.{}, false);
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .vars = &.{"x"},
        .defs = &.{ double, set, live, step, b.inst_def(i), b.inst_def(ix), b.inst_def(a) },
        .insts = &.{ i, ix, a },
    });
    const k_plus = b.op(.add, &.{ b.id("k"), b.int(1) });
    const pair = b.op(.set_enum, &.{ b.id("k"), b.int(10) });
    const y_def = b.def("y", &.{}, b.int(6));
    const y_times = b.op(.mul, &.{ b.id("y"), b.int(7) });
    try t.start(m);
    defer t.deinit(true);
    const env = &t.env;
    const root = env.root_env();
    const rd = (try env.resolve_def_in_env(root, invalid, b.s("Double"))).?;
    try testing.expectEqual(double, rd.def);
    try testing.expectEqual(@as(u8, 0), rd.level);
    const call = try env.bind_call_args(rd.env, rd.def, root, &.{b.int(21)});
    env.reset_scratch();
    try t.expect_int_in(t.store.defs.items[double].body, call, 42);
    const rs = (try env.resolve_def_in_env(root, b.s("I"), b.s("Scaled"))).?;
    const call2 = try env.bind_call_args(rs.env, rs.def, root, &.{b.int(5)});
    env.reset_scratch();
    try t.expect_int_in(t.store.defs.items[scaled].body, call2, 15);
    const rv = (try env.resolve_def_in_env(root, b.s("A!J"), b.s("Val"))).?;
    env.reset_scratch();
    try t.expect_int_in(t.store.defs.items[val].body, rv.env, 4);
    const levels = [_]struct { alias: StrId, name: []const u8, level: u8 }{
        .{ .alias = invalid, .name = "Live", .level = 3 },
        .{ .alias = invalid, .name = "Inc", .level = 2 },
        .{ .alias = b.s("IX"), .name = "Val", .level = 1 },
        .{ .alias = b.s("I"), .name = "Val", .level = 0 },
    };
    for (levels) |l| {
        const r = (try env.resolve_def_in_env(root, l.alias, b.s(l.name))).?;
        try testing.expectEqual(l.level, r.level);
    }
    try testing.expect(try env.resolve_def_in_env(root, invalid, b.s("x")) == null);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(testing.allocator);
    try env.eval_set_elements(b.id("S"), root, &out);
    try testing.expectEqual(@as(usize, 3), out.items.len);
    try testing.expectEqual(@as(i64, 1), env.pool.int_of(out.items[0]));
    try testing.expectEqual(@as(i64, 3), env.pool.int_of(out.items[2]));
    const kenv = try env.bind_const(root, b.s("k"), out.items[1]);
    env.reset_scratch();
    try t.expect_int_in(k_plus, kenv, 3);
    out.clearRetainingCapacity();
    try env.eval_set_elements(pair, kenv, &out);
    try testing.expectEqual(@as(usize, 2), out.items.len);
    const lenv = try env.bind_let_defs(root, b.defs(&.{y_def}), .{});
    env.reset_scratch();
    try t.expect_int_in(y_times, lenv, 42);
    const ry = (try env.resolve_def_in_env(lenv, invalid, b.s("y"))).?;
    try testing.expectEqual(y_def, ry.def);
    try testing.expect(ry.env < env.cells_frozen);
}

test "check_assumptions covers extended modules and reports FALSE" {
    var t: TestModel = undefined;
    const b = try t.init();
    const helper = b.local_def("Two", &.{}, b.int(2));
    const base_ok: ast.AssumeDecl = .{
        .name = invalid,
        .body = b.op(.eq, &.{ b.op(.add, &.{ b.id("Two"), b.int(1) }), b.int(3) }),
        .is_axiom = false,
        .loc = .{},
    };
    const axiom: ast.AssumeDecl = .{
        .name = invalid,
        .body = b.boolean(false),
        .is_axiom = true,
        .loc = .{},
    };
    _ = b.module_with("Base", .{
        .extends = &.{"Naturals"},
        .defs = &.{helper},
        .assumes = &.{ base_ok, axiom },
    });
    const bad_body = b.op(.lt, &.{ b.id("C"), b.int(0) });
    const bad: ast.AssumeDecl = .{
        .name = invalid,
        .body = bad_body,
        .is_axiom = false,
        .loc = .{},
    };
    const good: ast.AssumeDecl = .{
        .name = invalid,
        .body = b.boolean(true),
        .is_axiom = false,
        .loc = .{},
    };
    const m = b.module_with("M", .{
        .extends = &.{"Base"},
        .consts = &.{"C"},
        .assumes = &.{ good, bad },
    });
    try t.cfg.constants.append(testing.allocator, .{
        .name = b.s("C"),
        .module_name = invalid,
        .kind = .int_val,
        .int_val = 5,
    });
    try t.start(m);
    defer t.deinit(true);
    const fa = (try t.env.check_assumptions()).?;
    try testing.expectEqual(bad_body, fa.node);
    try testing.expect(!fa.errored);
    try testing.expectEqual(@as(u32, 2), fa.index);
}

test "EXTENDS: a LOCAL member of one module does not shadow another module's export" {
    var t: TestModel = undefined;
    const b = try t.init();
    const w1_x = b.local_def("X", &.{}, b.int(1));
    const w1_use = b.def("UseX1", &.{}, b.op(.add, &.{ b.id("X"), b.int(100) }));
    _ = b.module_with("W1", .{ .extends = &.{"Naturals"}, .defs = &.{ w1_x, w1_use } });
    const w2_x = b.def("X", &.{}, b.int(2));
    _ = b.module_with("W2", .{ .defs = &.{w2_x} });
    const m = b.module_with("M", .{ .extends = &.{ "W1", "W2", "Naturals" } });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.id("X"), "2");
    try t.expect(b.id("UseX1"), "101");
    const sym = t.env.lookup_sym_with_parent(m, b.s("X")).?;
    try testing.expect(!sym.hidden and sym.id == w2_x);
}

test "streaming ProductCursor and certified PrefixPruner on large function sets" {
    var t: TestModel = undefined;
    const b = try t.init();
    const nodes = b.def("Nodes", &.{}, b.op(.dot_dot, &.{ b.int(1), b.int(4) }));
    const fset = b.op(.fcn_set, &.{ b.id("Nodes"), b.op(.powerset, &.{b.id("Nodes")}) });
    const succ_n = b.n(.{ .fcn_apply = .{ .fcn = b.id("succ"), .args = b.nodes(&.{b.id("n")}) } });
    const card2 = b.op(.eq, &.{ b.app("Cardinality", &.{succ_n}), b.int(2) });
    const pick = b.def("Pick", &.{}, b.n(.{ .choose = .{
        .bound = b.bound(&.{"succ"}, fset),
        .body = b.quant(true, "n", b.id("Nodes"), card2),
    } }));
    const f_x = b.n(.{ .fcn_apply = .{ .fcn = b.id("f"), .args = b.nodes(&.{b.id("x")}) } });
    const ch_x = b.n(.{ .choose = .{
        .bound = b.bound(&.{"y"}, b.id("S")),
        .body = b.boolean(true),
    } });
    const sum_else = b.let_in(
        &.{b.def("x", &.{}, ch_x)},
        b.op(.add, &.{
            f_x,
            b.app("Sum", &.{
                b.id("f"),
                b.op(.set_diff, &.{ b.id("S"), b.op(.set_enum, &.{b.id("x")}) }),
            }),
        }),
    );
    const sum_body = b.n(.{ .if_expr = .{
        .cond = b.op(.eq, &.{ b.id("S"), b.op(.set_enum, &.{}) }),
        .then_br = b.int(0),
        .else_br = sum_else,
    } });
    const sum_def = b.store.add_def(b.gpa, .{
        .name = b.s("Sum"),
        .params = b.params(&.{ "f", "S" }),
        .body = sum_body,
        .is_local = false,
        .is_recursive = true,
        .inst_id = invalid,
        .loc = .{},
    }) catch unreachable;
    const d14 = b.op(.dot_dot, &.{ b.int(1), b.int(4) });
    const r140 = b.op(.dot_dot, &.{ b.int(1), b.int(40) });
    const j_dom = b.op(.dot_dot, &.{ b.op(.add, &.{ b.id("i"), b.int(1) }), b.int(4) });
    const b_i = b.n(.{ .fcn_apply = .{ .fcn = b.id("B"), .args = b.nodes(&.{b.id("i")}) } });
    const b_j = b.n(.{ .fcn_apply = .{ .fcn = b.id("B"), .args = b.nodes(&.{b.id("j")}) } });
    const mono = b.quant(true, "i", d14, b.quant(true, "j", j_dom, b.op(.le, &.{ b_i, b_j })));
    const brk = b.def("Break", &.{}, b.n(.{ .set_filter = .{
        .bound = b.bound(&.{"B"}, b.op(.fcn_set, &.{ d14, r140 })),
        .pred = b.op(.and_op, &.{
            b.op(.eq, &.{ b.app("Sum", &.{ b.id("B"), d14 }), b.int(40) }),
            mono,
        }),
    } }));
    const big_ex = b.def("BigEx", &.{}, b.quant(
        false,
        "k",
        b.op(.dot_dot, &.{ b.int(1), b.int(1_000_000) }),
        b.op(.eq, &.{ b.id("k"), b.int(7) }),
    ));
    const m = b.module_with("M", .{
        .extends = &.{ "Integers", "FiniteSets" },
        .defs = &.{ nodes, pick, sum_def, brk, big_ex },
    });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.id("Pick"), "<<{1, 2}, {1, 2}, {1, 2}, {1, 2}>>");
    try t.expect(b.app("Cardinality", &.{b.id("Break")}), "478");
    try t.expect(b.id("BigEx"), "TRUE");
}

test "wave30: constant-op memoization and quantifier scratch rewind bound scratch growth" {
    const gpa = testing.allocator;
    const src =
        \\---- MODULE MemBound ----
        \\EXTENDS Naturals, FiniteSets
        \\Pow(S) == SUBSET S
        \\CountPow(n) == Cardinality(Pow(1..n))
        \\ASSUME \A i \in 1..500 : CountPow(4) = 16 /\ Cardinality({x \in 1..50 : x > i % 5}) > 0
        \\====
    ;
    var tm: test_support.TestModel = undefined;
    try tm.init_in_place(gpa, src, "");
    defer tm.deinit(gpa);
    const env = &tm.env;
    env.assume_vm = false;
    try testing.expect((try env.check_assumptions()) == null);
    try testing.expect(env.perm_op_memo.count() >= 1);
    try testing.expect(env.pool.arenas[1].entries.items.len < 65536);
}

test "a recursive LET set referenced twice per level is evaluated once per level" {
    // TC4 of tlaplus/Examples TransitiveClosure: the filter over `S \X S` rewinds its scratch
    // after every element, and each rewind used to drop all LET caches, so `RR` (and with it
    // the whole recursion below) was evaluated again for every element of every level.
    const gpa = testing.allocator;
    const src =
        \\---- MODULE TcFour ----
        \\EXTENDS Naturals, FiniteSets
        \\Support(R) == {r[1] : r \in R} \cup {r[2] : r \in R}
        \\TC4(R) ==
        \\  LET S == Support(R)
        \\      RECURSIVE TCR(_)
        \\      TCR(T) == IF T = {} THEN R
        \\                ELSE LET r == CHOOSE s \in T : TRUE
        \\                         RR == TCR(T \ {r})
        \\                     IN  RR \cup {<<s, t>> \in S \X S :
        \\                                   <<s, r>> \in RR /\ <<r, t>> \in RR}
        \\  IN TCR(S)
        \\ASSUME TC4({<<1, 2>>, <<2, 3>>}) = {<<1, 2>>, <<2, 3>>, <<1, 3>>}
        \\ASSUME \A N \in 0..3 : \A R \in SUBSET ((1..N) \X (1..N)) : R \subseteq TC4(R)
        \\====
    ;
    var tm: test_support.TestModel = undefined;
    try tm.init_in_place(gpa, src, "");
    defer tm.deinit(gpa);
    const env = &tm.env;
    const budget: u64 = 2_000_000;
    env.step_budget = budget;
    const failed = try env.check_assumptions();
    const used = budget - env.step_budget.?;
    if (failed != null or used >= budget) std.debug.print("TC4 steps: {d}\n", .{used});
    try testing.expect(failed == null);
    try testing.expect(used < budget);
}
