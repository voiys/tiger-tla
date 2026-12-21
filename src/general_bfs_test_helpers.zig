//! Shared test scaffolding for `general_bfs_tests_*.zig`.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const intern = @import("intern.zig");
const parser = @import("parser.zig");
const types = @import("types.zig");

const ModelEnv = eval.ModelEnv;
const TestBuilder = eval.TestBuilder;
const invalid = intern.invalid_id;
const Checker = general_bfs.Checker;
const run_general_bfs = general_bfs.run_general_bfs;
const no_parent = fpset_mod.no_parent;

pub const Model = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    started: bool,

    pub fn init(self: *Model) !TestBuilder {
        try self.strings.init_in_place(testing.allocator);
        ast.AstStore.init_in_place(&self.store);
        ast.CfgSpec.init_in_place(&self.cfg);
        self.started = false;
        assert(!self.strings.read_only);
        assert(self.store.nodes.items.len == 0);
        return .{ .gpa = testing.allocator, .strings = &self.strings, .store = &self.store };
    }

    pub fn start(self: *Model, root: ast.ModuleId) !void {
        assert(root < self.store.modules.items.len);
        assert(!self.started);
        self.env.init_in_place(
            testing.allocator,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
        ) catch |err| {
            std.debug.print("setup failed: {s}\n", .{self.env.pool.error_text()});
            return err;
        };
        self.started = true;
    }

    pub fn deinit(self: *Model) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.started) {
            assert(self.env.frozen);
            self.env.deinit();
        }
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }

    pub fn check(self: *Model, opts: types.CheckOptions) !types.CheckResult {
        assert(self.started);
        assert(self.env.frozen);
        return run_general_bfs(testing.allocator, &self.env, opts, null);
    }
};

pub fn fcn_apply(b: TestBuilder, f: ast.NodeId, arg: ast.NodeId) ast.NodeId {
    assert(f != invalid);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    return b.n(.{ .fcn_apply = .{ .fcn = f, .args = b.nodes(&.{arg}) } });
}

/// Load(c) and Save(c) of the Store model.
pub fn store_actions(b: TestBuilder) [2]ast.DefId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(b.store.defs.items.len < invalid);
    const load = b.def("Load", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("load") }),
        b.op(.eq, &.{ b.primed("read"), b.except1(b.id("read"), &.{b.id("c")}, b.id("memory")) }),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("save")) }),
            b.op(.unchanged, &.{b.id("memory")}),
        }),
    }));
    const save = b.def("Save", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("save") }),
        b.op(
            .eq,
            &.{
                b.primed("memory"),
                b.op(.add, &.{ fcn_apply(b, b.id("read"), b.id("c")), b.int(1) }),
            },
        ),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("done")) }),
            b.op(.unchanged, &.{b.id("read")}),
        }),
    }));
    return .{ load, save };
}

/// fasttlc's examples/Store.tla: two concurrent load/save calls lose an update.
pub fn build_store(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(m.cfg.invariants.items.len == 0);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    const calls = b.def("Calls", &.{}, b.op(.set_enum, &.{ b.str("a"), b.str("b") }));
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.eq, &.{ b.id("memory"), b.int(0) }),
        b.op(.eq, &.{ b.id("read"), b.fcn("c", b.id("Calls"), b.int(0)) }),
        b.op(.eq, &.{ b.id("pc"), b.fcn("c", b.id("Calls"), b.str("load")) }),
    }));
    const load, const save = store_actions(b);
    const next = b.def("Next", &.{}, b.quant(false, "c", b.id("Calls"), b.op(.or_op, &.{
        b.app("Load", &.{b.id("c")}),
        b.app("Save", &.{b.id("c")}),
    })));
    const all_done = b.quant(
        true,
        "c",
        b.id("Calls"),
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("done") }),
    );
    const inv = b.def(
        "NoLostUpdates",
        &.{},
        b.op(.imp, &.{ all_done, b.op(.eq, &.{ b.id("memory"), b.int(2) }) }),
    );
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.invariants.append(testing.allocator, b.s("NoLostUpdates"));
    m.cfg.check_deadlock = false;
    return b.module(
        "Store",
        &.{"Naturals"},
        &.{ "memory", "read", "pc" },
        &.{},
        &.{ calls, init, load, save, next, inv },
    );
}

/// s grows by one model value of P per step (SPECIFICATION, CONSTANT P = {p1, p2, p3}).
pub fn build_sym(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(m.cfg.constants.items.len == 0);
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("s"), b.op(.set_enum, &.{}) }));
    const grow = b.op(.and_op, &.{
        b.op(.not_in_set, &.{ b.id("p"), b.id("s") }),
        b.op(.eq, &.{ b.primed("s"), b.op(.cup, &.{ b.id("s"), b.op(.set_enum, &.{b.id("p")}) }) }),
    });
    const next = b.def("Next", &.{}, b.quant(false, "p", b.id("P"), grow));
    const spec = b.def("Spec", &.{}, b.op(.and_op, &.{
        b.id("Init"),
        b.op(.always, &.{b.op(.box_act, &.{ b.id("Next"), b.id("s") })}),
    }));
    const perms = b.def("Perms", &.{}, b.app("Permutations", &.{b.id("P")}));
    const view = b.def("View", &.{}, b.app("Cardinality", &.{b.id("s")}));
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for ([_][]const u8{ "p1", "p2", "p3" }) |name| {
        try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(name) });
    }
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s("P"),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = 3 },
    });
    m.cfg.spec_name = b.s("Spec");
    m.cfg.check_deadlock = false;
    const ds = &.{ init, next, spec, perms, view };
    return b.module("Sym", &.{ "Naturals", "FiniteSets", "TLC" }, &.{"s"}, &.{"P"}, ds);
}

pub const SymVariant = enum { plain, symmetry, view };

pub fn expect_sym(variant: SymVariant, generated: u64, distinct: u64) !void {
    assert(generated >= distinct);
    assert(distinct > 0);
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_sym(b, &m);
    if (variant == .symmetry) m.cfg.symmetry = b.s("Perms");
    if (variant == .view) m.cfg.view = b.s("View");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(generated, r.generated);
    try testing.expectEqual(distinct, r.distinct);
    try testing.expectEqual(@as(u32, 4), r.depth);
    try testing.expectEqual(@as(u64, 1), r.init_distinct);
}

pub fn add_model_set(b: TestBuilder, m: *Model, cname: []const u8, vals: []const []const u8) !void {
    assert(cname.len > 0);
    assert(vals.len > 0);
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for (vals) |v| try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(v) });
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s(cname),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = @intCast(vals.len) },
    });
}

pub fn parse_test_model(model: *Model, source: []const u8, cfg: []const u8) !void {
    assert(!model.started);
    assert(model.store.nodes.items.len == 0);
    const gpa = testing.allocator;
    const root = try parser.parse_module(gpa, &model.strings, &model.store, source);
    try cfg_parser.parse(gpa, &model.strings, cfg, &model.cfg);
    try model.start(root);
}

pub fn open_model(model: *Model, source: []const u8, cfg: []const u8) !void {
    assert(source.len > 0);
    _ = try model.init();
    errdefer model.deinit();
    try parse_test_model(model, source, cfg);
    assert(model.started);
    assert(model.store.nodes.items.len > 0);
}

/// A fresh `Checker` over `m` with the test allocator, no graph recording and no hooks.
pub fn init_checker(m: *Model, opts: types.CheckOptions) !Checker {
    assert(m.started);
    assert(opts.workers >= 1);
    return Checker.init(testing.allocator, &m.env, opts, false, false, null);
}

/// One fresh `Checker` run over `m`; `min_frontier` overrides the parallel frontier threshold.
pub fn run_checker(m: *Model, opts: types.CheckOptions, min_frontier: ?u32) !types.CheckResult {
    assert(m.started);
    assert(opts.workers >= 1);
    var ck = try Checker.init(testing.allocator, &m.env, opts, false, false, null);
    defer ck.deinit();
    if (min_frontier) |f| ck.parallel_min_frontier = f;
    return ck.result(try ck.run());
}

pub fn expect_replayed_trace(
    model: *Model,
    status: types.CheckStatus,
    steps: u32,
) !void {
    assert(model.started);
    assert(steps < no_parent);
    var replayed = try model.check(.{});
    defer replayed.deinit(testing.allocator);
    var retained = try model.check(.{ .record_graph = true });
    defer retained.deinit(testing.allocator);
    try testing.expectEqual(status, replayed.status);
    try testing.expectEqual(steps, std.mem.count(u8, replayed.trace_text.?, "\nState "));
    try testing.expectEqualStrings(retained.trace_text.?, replayed.trace_text.?);
    try testing.expectEqualStrings(retained.message.?, replayed.message.?);
    try testing.expectEqual(retained.generated, replayed.generated);
    try testing.expectEqual(retained.distinct, replayed.distinct);
    try testing.expectEqual(retained.depth, replayed.depth);
    try testing.expectEqual(retained.queue, replayed.queue);
    try testing.expectEqual(retained.outdegree, replayed.outdegree);
}

pub fn expect_results_exact(a: *const types.CheckResult, b: *const types.CheckResult) !void {
    assert(a.distinct <= a.generated or a.status != .ok);
    assert(b.distinct <= b.generated or b.status != .ok);
    try testing.expectEqual(a.status, b.status);
    try testing.expectEqual(a.generated, b.generated);
    try testing.expectEqual(a.distinct, b.distinct);
    try testing.expectEqual(a.depth, b.depth);
    try testing.expectEqual(a.queue, b.queue);
    try testing.expectEqual(a.outdegree, b.outdegree);
    if (a.trace_text) |ta| {
        try testing.expectEqualStrings(ta, b.trace_text.?);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.trace_text);
    }
    if (a.message) |ma| {
        try testing.expectEqualStrings(ma, b.message.?);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.message);
    }
}

/// FastFpSet128 parallel BFS has non-deterministic CAS winner order within a level:
/// status, depth, message, and trace length match always; counts, queue, and avg outdegree
/// match exactly on `.ok` (on violations, `sid' > fail_sid` may have already inserted siblings
/// because FastFpSet128 has no `owner_sids` rollback).
pub fn expect_results_fast_fp(a: *const types.CheckResult, b: *const types.CheckResult) !void {
    assert(a.distinct <= a.generated or a.status != .ok);
    assert(b.distinct <= b.generated or b.status != .ok);
    try testing.expectEqual(a.status, b.status);
    try testing.expectEqual(a.depth, b.depth);
    if (a.status == .ok) {
        try testing.expectEqual(a.generated, b.generated);
        try testing.expectEqual(a.distinct, b.distinct);
        try testing.expectEqual(a.queue, b.queue);
        try testing.expectEqual(a.outdegree.avg, b.outdegree.avg);
    }
    if (a.trace_text) |ta| {
        const na = std.mem.count(u8, ta, "\nState ");
        const nb = std.mem.count(u8, b.trace_text.?, "\nState ");
        try testing.expectEqual(na, nb);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.trace_text);
    }
    if (a.message) |ma| {
        try testing.expectEqualStrings(ma, b.message.?);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.message);
    }
}

pub fn run_packed_check(
    m: *Model,
    workers: u32,
    exact_keys: bool,
    expect_packed: bool,
    expect_masks: bool,
) !types.CheckResult {
    assert(workers >= 1);
    assert(m.started);
    var ck = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .workers = workers, .exact_keys = exact_keys },
        false,
        false,
        null,
    );
    defer ck.deinit();
    ck.parallel_min_frontier = 4;
    const f = try ck.run();
    var r = try ck.result(f);
    errdefer r.deinit(testing.allocator);
    if (expect_packed) {
        try testing.expect(ck.packed_active);
        try testing.expect(ck.packed_code.code.len > 0);
    }
    if (expect_masks) try testing.expect(ck.packed_dispatch.use_masks);
    return r;
}

/// Packed w=1 and w=4 runs must match the unpacked exact-key reference; returns the w=4 result.
pub fn expect_packed_parity(m: *Model, expect_masks: bool) !types.CheckResult {
    assert(m.started);
    assert(m.env.frozen);
    assert(m.env.compiled.actions.len == m.env.actions.items.len);
    var ref = try run_packed_check(m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    var p1 = try run_packed_check(m, 1, false, true, expect_masks);
    defer p1.deinit(testing.allocator);
    var p4 = try run_packed_check(m, 4, false, true, expect_masks);
    errdefer p4.deinit(testing.allocator);
    try expect_results_exact(&ref, &p1);
    try expect_results_fast_fp(&ref, &p4);
    return p4;
}

/// Exact-key w=1, fingerprint w=1 and fingerprint w=4 agree on an ok run; returns `distinct`.
pub fn expect_fp_parity(m: *Model, min_distinct: u64) !u64 {
    assert(m.started);
    assert(min_distinct > 0);
    var r_ex = try m.check(.{ .check_deadlock = false, .workers = 1, .exact_keys = true });
    defer r_ex.deinit(testing.allocator);
    var r_fp1 = try m.check(.{ .check_deadlock = false, .workers = 1, .exact_keys = false });
    defer r_fp1.deinit(testing.allocator);
    var r_fp4 = try m.check(.{ .check_deadlock = false, .workers = 4, .exact_keys = false });
    defer r_fp4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_ex.status);
    try testing.expectEqual(r_ex.distinct, r_fp1.distinct);
    try testing.expectEqual(r_ex.distinct, r_fp4.distinct);
    try testing.expect(r_ex.distinct >= min_distinct);
    return r_ex.distinct;
}

pub const view_model =
    \\---- MODULE ReplayView ----
    \\EXTENDS Naturals, FiniteSets
    \\VARIABLES x, choice, hidden
    \\Init == x = 0 /\ choice = 0 /\ hidden = SUBSET (1..3)
    \\Next == /\ \E y \in hidden : y = {1, 2}
    \\        /\ x' \in {x + 1, x + 2}
    \\        /\ choice' \in {1, 2}
    \\        /\ hidden' = SUBSET (1..3)
    \\View == x
    \\Keep == x < 6
    \\Inv == x < 6
    \\Alias == [x |-> x, nextX |-> x', choice |-> choice]
    \\====
;

pub const parallel_wide_spec =
    \\---- MODULE ParallelWide ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, c, d, e, f
    \\Init == a \in 0..2 /\ b \in 0..2 /\ c \in 0..2 /\ d = 0 /\ e = 0 /\ f = 0
    \\StepA == a < 4 /\ a' = a + 1 /\ UNCHANGED <<b, c, d, e, f>>
    \\StepB == b < 4 /\ b' = b + 1 /\ UNCHANGED <<a, c, d, e, f>>
    \\StepC == c < 4 /\ c' = c + 1 /\ UNCHANGED <<a, b, d, e, f>>
    \\StepD == d < 2 /\ d' = d + 1 /\ UNCHANGED <<a, b, c, e, f>>
    \\Next == StepA \/ StepB \/ StepC \/ StepD
    \\InvOk == a + b + c + d < 20
    \\InvBad == a + b + c + d < 7
    \\ActBad == [][a' + b' + c' + d' < 6]_<<a, b, c, d, e, f>>
    \\====
;

pub fn expect_setup_parse_failed(tla: []const u8, cfg_src: []const u8) !void {
    assert(tla.len > 0);
    assert(cfg_src.len > 0);
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    ast.CfgSpec.init_in_place(&cfg);
    defer cfg.deinit(gpa);
    const root = try parser.parse_module(gpa, &strings, &store, tla);
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    var env: eval.ModelEnv = undefined;
    const res = eval.ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    if (res) |_| {
        env.deinit();
        return error.TestUnexpectedResult;
    } else |err| {
        try testing.expectEqual(error.ParseFailed, err);
    }
}
