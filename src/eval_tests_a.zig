//! Unit tests and shared model harness for `eval.zig` (part A: core eval, INSTANCE, actions).
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const testing = std.testing;
const ValueId = value.ValueId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;
const Pred = eval.Pred;
const ModelEnv = eval.ModelEnv;
const TestBuilder = eval.TestBuilder;
const invalid = intern.invalid_id;

pub const TestModel = struct {
    strings: intern.StringPool,
    store: AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,

    pub fn init(self: *TestModel) !TestBuilder {
        try self.strings.init_in_place(testing.allocator);
        AstStore.init_in_place(&self.store);
        ast.CfgSpec.init_in_place(&self.cfg);
        assert(!self.strings.read_only);
        assert(self.store.nodes.items.len == 0);
        return .{ .gpa = testing.allocator, .strings = &self.strings, .store = &self.store };
    }

    pub fn start(self: *TestModel, root: ModuleId) !void {
        assert(root < self.store.modules.items.len);
        assert(!self.strings.read_only);
        self.env.init_in_place(
            testing.allocator,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
        ) catch |err| {
            std.debug.print("setup failed: {s}\n", .{self.env.pool.error_text()});
            self.cfg.deinit(testing.allocator);
            self.store.deinit(testing.allocator);
            self.strings.deinit(testing.allocator);
            return err;
        };
    }

    pub fn deinit(self: *TestModel, started: bool) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (started) {
            assert(self.env.frozen);
            self.env.deinit();
        }
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }

    pub fn eval_text(self: *TestModel, n: NodeId) ![]u8 {
        assert(self.env.frozen);
        assert(n != invalid);
        const v = try self.env.eval_value(
            .{ .name = invalid, .node = n, .env = self.env.root_env() },
            null,
            null,
        );
        var out: std.ArrayList(u8) = .empty;
        try self.env.pool.format_value(v, &out);
        return out.toOwnedSlice(testing.allocator);
    }

    pub fn expect(self: *TestModel, n: NodeId, want: []const u8) !void {
        assert(n != invalid);
        assert(want.len <= std.math.maxInt(u32));
        const got = self.eval_text(n) catch |err| {
            std.debug.print("eval failed: {s}\n", .{self.env.error_text()});
            return err;
        };
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(want, got);
    }

    pub fn expect_error(self: *TestModel, n: NodeId, needle: []const u8) !void {
        assert(n != invalid);
        assert(needle.len <= std.math.maxInt(u32));
        try testing.expectError(error.EvalFailed, self.eval_text(n));
        if (std.mem.indexOf(u8, self.env.error_text(), needle) == null) {
            std.debug.print("unexpected error text: {s}\n", .{self.env.error_text()});
            return error.TestUnexpectedResult;
        }
    }

    pub fn eval_in(self: *TestModel, n: NodeId, env: u32) !ValueId {
        assert(self.env.frozen);
        assert(n != invalid);
        const pred: Pred = .{ .name = invalid, .node = n, .env = env };
        return self.env.eval_value(pred, null, null) catch |err| {
            std.debug.print("eval failed: {s}\n", .{self.env.error_text()});
            return err;
        };
    }

    pub fn expect_int_in(self: *TestModel, n: NodeId, env: u32, want: i64) !void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const v = try self.eval_in(n, env);
        try testing.expectEqual(want, self.env.pool.int_of(v));
    }

    pub fn cfg_override(
        self: *TestModel,
        b: TestBuilder,
        name: []const u8,
        target: []const u8,
    ) !void {
        assert(name.len > 0);
        assert(target.len > 0);
        try self.cfg.constants.append(testing.allocator, .{
            .name = b.s(name),
            .module_name = invalid,
            .kind = .override_op,
            .override_name = b.s(target),
        });
    }
};

test "expressions: arithmetic, sets, short-circuit, IF, CHOOSE, LET, quantifiers" {
    var t: TestModel = undefined;
    const b = try t.init();
    const m = b.module("M", &.{ "Naturals", "FiniteSets" }, &.{}, &.{}, &.{});
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.op(.add, &.{ b.int(2), b.op(.mul, &.{ b.int(3), b.int(4) }) }), "14");
    try t.expect(b.op(.div_floor, &.{ b.int(-7), b.int(2) }), "-4");
    try t.expect(b.op(.mod_op, &.{ b.int(-7), b.int(2) }), "1");
    const boom = b.op(.eq, &.{ b.op(.div_floor, &.{ b.int(1), b.int(0) }), b.int(1) });
    try t.expect(b.op(.and_op, &.{ b.boolean(false), boom }), "FALSE");
    try t.expect(b.op(.or_op, &.{ b.boolean(true), boom }), "TRUE");
    try t.expect(b.op(.imp, &.{ b.boolean(false), boom }), "TRUE");
    try t.expect(
        b.n(.{ .if_expr = .{ .cond = b.boolean(true), .then_br = b.int(1), .else_br = boom } }),
        "1",
    );
    try t.expect_error(boom, "The second argument of \\div is 0.");
    const s = b.op(.dot_dot, &.{ b.int(1), b.int(5) });
    const gt2 = b.op(.gt, &.{ b.id("x"), b.int(2) });
    const ch = b.n(.{ .choose = .{ .bound = b.bound(&.{"x"}, s), .body = gt2 } });
    try t.expect(ch, "3");
    try t.expect(b.quant(true, "x", s, b.op(.ge, &.{ b.id("x"), b.int(1) })), "TRUE");
    try t.expect(b.quant(false, "x", s, b.op(.gt, &.{ b.id("x"), b.int(9) })), "FALSE");
    const d = b.def("y", &.{}, b.op(.mul, &.{ b.int(6), b.int(7) }));
    try t.expect(b.let_in(&.{d}, b.op(.add, &.{ b.id("y"), b.int(0) })), "42");
    const sm = b.n(
        .{
            .set_map = .{
                .elem = b.op(.mod_op, &.{ b.id("x"), b.int(2) }),
                .bounds = b.bounds(&.{b.bound(&.{"x"}, s)}),
            },
        },
    );
    try t.expect(sm, "{0, 1}");
    const sf = b.n(.{ .set_filter = .{ .bound = b.bound(&.{"x"}, s), .pred = gt2 } });
    try t.expect(sf, "{3, 4, 5}");
    try t.expect(b.op(.in_set, &.{ b.int(7), b.id("Nat") }), "TRUE");
    try t.expect(b.app("Cardinality", &.{b.op(.powerset, &.{s})}), "32");
}

test "EXCEPT with nested paths and @, records, functions" {
    var t: TestModel = undefined;
    const b = try t.init();
    const m = b.module("M", &.{ "Naturals", "FiniteSets" }, &.{}, &.{}, &.{});
    try t.start(m);
    defer t.deinit(true);
    const inner = b.fcn("j", b.op(.dot_dot, &.{ b.int(1), b.int(2) }), b.int(0));
    const f = b.fcn("i", b.op(.set_enum, &.{ b.str("a"), b.str("b") }), inner);
    try t.expect(f, "[a |-> <<0, 0>>, b |-> <<0, 0>>]");
    const upd = b.except1(f, &.{ b.str("b"), b.int(2) }, b.op(.add, &.{ b.n(.at_val), b.int(5) }));
    try t.expect(upd, "[a |-> <<0, 0>>, b |-> <<0, 5>>]");
    const miss = b.except1(f, &.{b.str("zz")}, b.op(.div_floor, &.{ b.int(1), b.int(0) }));
    try t.expect(miss, "[a |-> <<0, 0>>, b |-> <<0, 0>>]");
    const fa = b.n(.{ .fcn_apply = .{ .fcn = upd, .args = b.nodes(&.{b.str("b")}) } });
    try t.expect(fa, "<<0, 5>>");
    try t.expect(b.op(.domain, &.{f}), "{\"a\", \"b\"}");
}

test "recursive operators, recursive functions, higher-order builtins" {
    var t: TestModel = undefined;
    const b = try t.init();
    const n_le_0 = b.op(.le, &.{ b.id("n"), b.int(0) });
    const fact_body = b.n(.{ .if_expr = .{
        .cond = n_le_0,
        .then_br = b.int(1),
        .else_br = b.op(
            .mul,
            &.{ b.id("n"), b.app("Fact", &.{b.op(.sub, &.{ b.id("n"), b.int(1) })}) },
        ),
    } });
    const fact = b.def("Fact", &.{"n"}, fact_body);
    const fib_rec = b.n(.{ .if_expr = .{
        .cond = b.op(.le, &.{ b.id("n"), b.int(1) }),
        .then_br = b.id("n"),
        .else_br = b.op(.add, &.{
            b.n(
                .{
                    .fcn_apply = .{
                        .fcn = b.id("fib"),
                        .args = b.nodes(&.{b.op(.sub, &.{ b.id("n"), b.int(1) })}),
                    },
                },
            ),
            b.n(
                .{
                    .fcn_apply = .{
                        .fcn = b.id("fib"),
                        .args = b.nodes(&.{b.op(.sub, &.{ b.id("n"), b.int(2) })}),
                    },
                },
            ),
        }),
    } });
    const fib_bounds = b.bounds(&.{b.bound(&.{"n"}, b.id("Nat"))});
    const fib = b.def(
        "fib",
        &.{},
        b.n(.{ .fcn_def = .{ .bounds = fib_bounds, .body = fib_rec, .rec_name = b.s("fib") } }),
    );
    const plus = b.def("Plus", &.{ "a", "c" }, b.op(.add, &.{ b.id("a"), b.id("c") }));
    _ = b.module(
        "FiniteSetsExt",
        &.{},
        &.{},
        &.{},
        &.{b.def("FoldSet", &.{ "op", "base", "set" }, b.int(0))},
    );
    const m = b.module("M", &.{ "Naturals", "FiniteSetsExt" }, &.{}, &.{}, &.{ fact, fib, plus });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.app("Fact", &.{b.int(10)}), "3628800");
    try t.expect(
        b.n(.{ .fcn_apply = .{ .fcn = b.id("fib"), .args = b.nodes(&.{b.int(40)}) } }),
        "102334155",
    );
    const set = b.op(.dot_dot, &.{ b.int(1), b.int(4) });
    try t.expect(b.app("FoldSet", &.{ b.id("Plus"), b.int(0), set }), "10");
    const deep = b.app("Fact", &.{b.int(5000)});
    try t.expect_error(deep, "Overflow");
}

test "INSTANCE WITH substitution and named instances" {
    var t: TestModel = undefined;
    const b = try t.init();
    const inner_def = b.def("Twice", &.{}, b.op(.mul, &.{ b.id("K"), b.int(2) }));
    _ = b.module("Inner", &.{"Naturals"}, &.{}, &.{"K"}, &.{inner_def});
    const subst = AstStore.add_slice(
        ast.Subst,
        &t.store.substs,
        testing.allocator,
        &.{.{ .target = b.s("K"), .expr = b.int(21) }},
    ) catch unreachable;
    const inst = t.store.add_inst(
        testing.allocator,
        .{
            .alias = b.s("I"),
            .module_name = b.s("Inner"),
            .params = .{},
            .substs = subst,
            .is_local = false,
            .loc = .{},
        },
    ) catch unreachable;
    const idef = t.store.add_def(
        testing.allocator,
        .{
            .name = b.s("I"),
            .params = .{},
            .body = invalid,
            .is_local = false,
            .is_recursive = false,
            .inst_id = inst,
            .loc = .{},
        },
    ) catch unreachable;
    const m = b.module("M", &.{"Naturals"}, &.{}, &.{}, &.{idef});
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.qid("I", "Twice"), "42");
}

test "init and next enumeration, UNCHANGED, ENABLED, incomplete successors" {
    var t: TestModel = undefined;
    const b = try t.init();
    const init = b.def(
        "Init",
        &.{},
        b.op(.in_set, &.{ b.id("x"), b.op(.dot_dot, &.{ b.int(1), b.int(3) }) }),
    );
    const inc = b.op(
        .and_op,
        &.{
            b.op(.lt, &.{ b.id("x"), b.int(3) }),
            b.op(.eq, &.{ b.primed("x"), b.op(.add, &.{ b.id("x"), b.int(1) }) }),
        },
    );
    const next = b.def("Next", &.{}, b.op(.or_op, &.{ inc, b.op(.unchanged, &.{b.id("x")}) }));
    const en = b.def("CanInc", &.{}, b.op(.enabled, &.{inc}));
    const m = b.module("M", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next, en });
    t.cfg.init_name = b.s("Init");
    t.cfg.next_name = b.s("Next");
    try t.start(m);
    defer t.deinit(true);
    const env = &t.env;
    try testing.expectEqual(@as(usize, 2), env.actions.items.len);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(testing.allocator);
    try env.eval_init(&rows);
    try testing.expectEqual(@as(usize, 3), rows.items.len);
    var succ: std.ArrayList(ValueId) = .empty;
    defer succ.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try env.eval_next(rows.items[0..1], &succ, &acts);
    try testing.expectEqual(@as(usize, 2), succ.items.len);
    try testing.expectEqual(@as(i64, 2), env.pool.int_of(succ.items[0]));
    try testing.expectEqual(@as(i64, 1), env.pool.int_of(succ.items[1]));
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, acts.items);
    const can_body = t.store.defs.items[en].body;
    const can = Pred{ .name = b.s("CanInc"), .node = can_body, .env = env.root_env() };
    try testing.expect(try env.eval_pred(can, rows.items[0..1], null));
    try testing.expect(!try env.eval_pred(can, rows.items[2..3], null));
}

test "nested choice points exhaust back-to-back during drv_backtrack" {
    var t: TestModel = undefined;
    const b = try t.init();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const pair = b.op(.set_enum, &.{ b.int(1), b.int(2) });
    const bad = b.op(.eq, &.{ b.op(.add, &.{ b.id("a"), b.id("c") }), b.int(99) });
    const good = b.op(.conj_list, &.{
        b.op(.eq, &.{ b.id("a"), b.int(2) }),
        b.op(.eq, &.{ b.id("c"), b.int(2) }),
        b.op(.eq, &.{ b.primed("x"), b.int(1) }),
    });
    const inner = b.quant(false, "c", pair, b.op(.or_op, &.{ bad, good }));
    const next = b.def("Next", &.{}, b.quant(false, "a", pair, inner));
    const m = b.module("M", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    t.cfg.init_name = b.s("Init");
    t.cfg.next_name = b.s("Next");
    try t.start(m);
    defer t.deinit(true);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(testing.allocator);
    try t.env.eval_init(&rows);
    var succ: std.ArrayList(ValueId) = .empty;
    defer succ.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try t.env.eval_next(rows.items[0..1], &succ, &acts);
    try testing.expectEqual(@as(usize, 1), succ.items.len);
    try testing.expectEqual(@as(i64, 1), t.env.pool.int_of(succ.items[0]));
}

test "INSTANCE: LOCAL hiding, unnamed imports, named chains, no unqualified leaks" {
    var t: TestModel = undefined;
    const b = try t.init();
    const hidden = b.local_def("Hidden", &.{}, b.op(.mul, &.{ b.id("K"), b.int(10) }));
    const leaf_op = b.def("LeafOp", &.{}, b.op(.add, &.{ b.id("Hidden"), b.int(1) }));
    _ = b.module_with("Leaf", .{
        .extends = &.{"Naturals"},
        .consts = &.{"K"},
        .defs = &.{ hidden, leaf_op },
    });
    const mid_open = b.inst("", "Leaf", &.{}, &.{b.subst("K", b.id("C"))}, false);
    const mid_l = b.inst("L", "Leaf", &.{}, &.{
        b.subst("K", b.op(.add, &.{ b.id("C"), b.int(1) })),
    }, false);
    const mid_op = b.def("MidOp", &.{}, b.op(.add, &.{ b.id("LeafOp"), b.qid("L", "LeafOp") }));
    _ = b.module_with("Mid", .{
        .extends = &.{"Naturals"},
        .consts = &.{"C"},
        .defs = &.{ b.inst_def(mid_l), mid_op },
        .insts = &.{ mid_open, mid_l },
    });
    const secret = b.local_def("Secret", &.{}, b.int(7));
    const pub_def = b.def("Pub", &.{}, b.op(.mul, &.{ b.id("Secret"), b.int(2) }));
    const base_leaf = b.def("BaseLeaf", &.{}, b.id("LeafOp"));
    const base_open = b.inst("", "Leaf", &.{}, &.{b.subst("K", b.int(5))}, true);
    _ = b.module_with("Base", .{
        .extends = &.{"Naturals"},
        .defs = &.{ secret, pub_def, base_leaf },
        .insts = &.{base_open},
    });
    const a = b.inst("A", "Mid", &.{}, &.{b.subst("C", b.int(2))}, false);
    // B is only an InstNode (no definition node), as older parsers emit it.
    const bi = b.inst("B", "Mid", &.{}, &.{b.subst("C", b.int(3))}, false);
    const own_hidden = b.def("Hidden", &.{}, b.int(99));
    const m = b.module_with("M", .{
        .extends = &.{ "Base", "Naturals" },
        .defs = &.{ b.inst_def(a), own_hidden },
        .insts = &.{ a, bi },
    });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.id("Pub"), "14");
    try t.expect(b.id("BaseLeaf"), "51");
    try t.expect(b.id("Hidden"), "99");
    try t.expect(b.qid("A", "MidOp"), "52");
    try t.expect(b.qid("B", "MidOp"), "72");
    try t.expect(b.qid("A!L", "LeafOp"), "31");
    try t.expect(b.qid("A", "LeafOp"), "21");
    try t.expect_error(b.id("Secret"), "Secret");
    try t.expect_error(b.id("LeafOp"), "LeafOp");
    try t.expect_error(b.id("MidOp"), "MidOp");
    try t.expect_error(b.qid("A", "Hidden"), "Hidden");
    try t.expect_error(b.id("A"), "instance A is not a value");
}

test "INSTANCE: parameterized instances, LET instances (named and unnamed)" {
    var t: TestModel = undefined;
    const b = try t.init();
    const scaled = b.def("Scaled", &.{"x"}, b.op(.mul, &.{ b.id("N"), b.id("x") }));
    const val = b.def("Val", &.{}, b.id("N"));
    const p_defs: []const DefId = &.{ scaled, val };
    _ = b.module_with("P", .{ .extends = &.{"Naturals"}, .consts = &.{"N"}, .defs = p_defs });
    const i = b.inst("I", "P", &.{"a"}, &.{
        b.subst("N", b.op(.add, &.{ b.id("a"), b.int(1) })),
    }, false);
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .defs = &.{b.inst_def(i)},
        .insts = &.{i},
    });
    const j = b.inst("J", "P", &.{}, &.{b.subst("N", b.int(7))}, false);
    const jdef = b.inst_def(j);
    const let_named = b.n(.{ .let_in = .{
        .defs = b.defs(&.{jdef}),
        .insts = AstStore.add_slice(InstId, &t.store.inst_ids, testing.allocator, &.{j}) catch
            unreachable,
        .body = b.op(.add, &.{ b.qid("J", "Val"), b.int(0) }),
    } });
    const open = b.inst("", "P", &.{}, &.{b.subst("N", b.int(9))}, false);
    const let_open = b.n(.{ .let_in = .{
        .defs = .{},
        .insts = AstStore.add_slice(InstId, &t.store.inst_ids, testing.allocator, &.{open}) catch
            unreachable,
        .body = b.app("Scaled", &.{b.int(2)}),
    } });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.qapp("I", "Val", &.{b.int(4)}), "5");
    try t.expect(b.qapp("I", "Scaled", &.{ b.int(4), b.int(3) }), "15");
    const two = b.op(.add, &.{ b.int(1), b.int(1) });
    try t.expect(b.qapp("I", "Scaled", &.{ two, b.int(10) }), "30");
    try t.expect_error(b.qid("I", "Val"), "requires 1 arguments");
    try t.expect(let_named, "7");
    try t.expect(let_open, "18");
}

test "operator CONSTANTS and INSTANCE substitutions applied to arguments" {
    var t: TestModel = undefined;
    const b = try t.init();
    const p_plus = b.op(.add, &.{ b.id("p"), b.int(1) });
    const use = b.def("Use", &.{"p"}, b.app("Send", &.{ b.id("p"), p_plus }));
    const imp = b.def("Imp", &.{}, b.app("Send", &.{ b.int(1), b.int(2) }));
    _ = b.module_with("Q", .{
        .extends = &.{"Naturals"},
        .consts = &.{"Send"},
        .arities = &.{2},
        .defs = &.{ use, imp },
    });
    const add = b.def("Add", &.{ "x", "y" }, b.op(.add, &.{ b.id("x"), b.id("y") }));
    const mul = b.def("Mul", &.{ "x", "y" }, b.op(.mul, &.{ b.id("x"), b.id("y") }));
    const apply2 = b.def("Apply2", &.{ "F", "z" }, b.app("F", &.{ b.id("z"), b.id("z") }));
    t.store.params.items[t.store.defs.items[apply2].params.start].arity = 2;
    const si = b.inst("S", "Q", &.{}, &.{b.subst("Send", b.id("Mul"))}, false);
    const ti = b.inst("T", "Q", &.{}, &.{}, false);
    const lam = b.lambda(&.{ "a", "c" }, b.op(.sub, &.{ b.id("a"), b.id("c") }));
    const ui = b.inst("U", "Q", &.{}, &.{b.subst("Send", lam)}, false);
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .consts = &.{"Send"},
        .arities = &.{2},
        .defs = &.{ add, mul, apply2, b.inst_def(si), b.inst_def(ti), b.inst_def(ui) },
        .insts = &.{ si, ti, ui },
    });
    try t.cfg_override(b, "Send", "Add");
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.app("Send", &.{ b.int(2), b.int(5) }), "7");
    try t.expect(b.qapp("S", "Use", &.{b.int(3)}), "12");
    try t.expect(b.qapp("T", "Use", &.{b.int(3)}), "7");
    try t.expect(b.qid("T", "Imp"), "3");
    try t.expect(b.qapp("U", "Use", &.{b.int(5)}), "-1");
    try t.expect(b.app("Apply2", &.{ b.id("Send"), b.int(4) }), "8");
    try t.expect(b.app("Apply2", &.{ b.id("Mul"), b.int(4) }), "16");
}

test "INSTANCE substitutions drive action enumeration (variables and operator constants)" {
    var t: TestModel = undefined;
    const b = try t.init();
    const r_init = b.def("RInit", &.{}, b.op(.eq, &.{ b.id("v"), b.int(0) }));
    const step = b.def("Step", &.{}, b.op(.eq, &.{ b.primed("v"), b.app("Bump", &.{b.id("v")}) }));
    _ = b.module_with("R", .{
        .vars = &.{"v"},
        .consts = &.{"Bump"},
        .arities = &.{1},
        .defs = &.{ r_init, step },
    });
    const inc = b.def("Inc1", &.{"z"}, b.op(.add, &.{ b.id("z"), b.int(1) }));
    const ri_substs: []const ast.Subst = &.{
        b.subst("v", b.id("y")),
        b.subst("Bump", b.id("Inc1")),
    };
    const ri = b.inst("RI", "R", &.{}, ri_substs, false);
    const init = b.def("Init", &.{}, b.qid("RI", "RInit"));
    const next = b.def("Next", &.{}, b.qid("RI", "Step"));
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .vars = &.{"y"},
        .defs = &.{ inc, b.inst_def(ri), init, next },
        .insts = &.{ri},
    });
    t.cfg.init_name = b.s("Init");
    t.cfg.next_name = b.s("Next");
    try t.start(m);
    defer t.deinit(true);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(testing.allocator);
    try t.env.eval_init(&rows);
    try testing.expectEqual(@as(usize, 1), rows.items.len);
    try testing.expectEqual(@as(i64, 0), t.env.pool.int_of(rows.items[0]));
    var succ: std.ArrayList(ValueId) = .empty;
    defer succ.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try t.env.eval_next(rows.items[0..1], &succ, &acts);
    try testing.expectEqual(@as(usize, 1), succ.items.len);
    try testing.expectEqual(@as(i64, 1), t.env.pool.int_of(succ.items[0]));
    const lvl = try t.env.level_of(b.qid("RI", "Step"), t.env.root_env());
    try testing.expectEqual(@as(u8, 2), lvl);
}

test "eval_init_limit aborts cleanly and leaves env reusable" {
    var t: TestModel = undefined;
    const b = try t.init();
    const dom = b.op(.dot_dot, &.{ b.int(1), b.int(5) });
    const init = b.def("Init", &.{}, b.op(.in_set, &.{ b.id("x"), dom }));
    const next = b.def("Next", &.{}, b.op(.unchanged, &.{b.id("x")}));
    const m = b.module("M", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    t.cfg.init_name = b.s("Init");
    t.cfg.next_name = b.s("Next");
    try t.start(m);
    defer t.deinit(true);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(testing.allocator);
    try testing.expect(try t.env.eval_init_limit(&rows, 3));
    try testing.expectEqual(@as(usize, 3), rows.items.len);
    rows.clearRetainingCapacity();
    try testing.expect(!try t.env.eval_init_limit(&rows, 5));
    try testing.expectEqual(@as(usize, 5), rows.items.len);
    rows.clearRetainingCapacity();
    try t.env.eval_init(&rows);
    try testing.expectEqual(@as(usize, 5), rows.items.len);
}
