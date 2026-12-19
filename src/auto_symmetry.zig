//! Opt-in automatic symmetry detection (`--auto-symmetry`) and unreduced trace replay.
//!
//! Statically certifies disjoint `MODEL VALUE` constant sets that the specification treats
//! purely symmetrically (no ordering, arithmetic, sequence indexing, `CHOOSE`, explicit pinned
//! model values, or non-equivariant operators/VIEW), wires them into the existing `SYMMETRY`
//! canonicalizer via synthetic `Permutations(...)` AST nodes, and independently replays every
//! reported counterexample trace against unreduced semantics before reporting.
//!
//! Zero runtime recursion: all value walks, AST walks, and trace parsing use explicit bounded
//! worklists and stacks.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const cand_mod = @import("auto_symmetry_cand.zig");
const checker_mod = @import("auto_symmetry_checker.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const parse_mod = @import("auto_symmetry_parse.zig");
const replay_mod = @import("auto_symmetry_replay.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;

pub const OomError = cand_mod.OomError;
pub const max_blocks = cand_mod.max_blocks;
pub const max_elems = cand_mod.max_elems;
pub const Block = cand_mod.Block;
pub const ParsedTrace = parse_mod.ParsedTrace;
pub const parse_trace_states = parse_mod.parse_trace_states;
pub const verify_counterexample_trace = replay_mod.verify_counterexample_trace;
pub const refine_invariant_eval_nested = replay_mod.refine_invariant_eval_nested;

const CandidateSet = cand_mod.CandidateSet;
const AstChecker = checker_mod.AstChecker;
const max_val_work = cand_mod.max_val_work;
const rows_equal = replay_mod.rows_equal;

pub const SymmetrySetup = struct {
    blocks: [max_blocks]Block = undefined,
    block_count: u8 = 0,
    total_elems: u16 = 0,
    group_order: u64 = 1,
    active: bool = false,
    fallback_reason: ?[]const u8 = null,
    pred: ?eval.Pred = null,
};

/// Analyzes `env` for provably symmetric `MODEL VALUE` constant sets and, when sound, installs
/// a synthetic `Permutations(...)` predicate on `env.symmetry` without touching BFS internals.
pub fn analyze_and_install(
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *AstStore,
    env: *ModelEnv,
    opts: types.CheckOptions,
) OomError!SymmetrySetup {
    assert(env.frozen);
    assert(opts.auto_symmetry);
    var setup = try analyze(gpa, env, opts);
    if (!setup.active) return setup;
    try install_synthetic_symmetry(gpa, strings, store, env, &setup);
    assert(env.symmetry != null);
    return setup;
}

/// Pure static analysis phase (does not mutate `env` or `store`).
pub fn analyze(
    gpa: Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
) OomError!SymmetrySetup {
    assert(env.frozen);
    assert(env.cells.items.len >= env.cells_frozen);
    if (check_preconditions(env, opts)) |reason| {
        return .{ .fallback_reason = reason };
    }
    var cand = try CandidateSet.discover(gpa, env);
    defer cand.deinit(gpa);
    if (cand.budget_exceeded) {
        return .{ .fallback_reason = "pinned-value traversal budget exceeded" };
    }
    if (cand.count == 0) {
        return .{ .fallback_reason = "no symmetric model-value constant set" };
    }
    var checker: AstChecker = .{ .gpa = gpa, .env = env, .cand = &cand };
    defer checker.deinit();
    if (try checker.check_model()) |reason| {
        return .{ .fallback_reason = reason };
    }
    return build_setup(&cand);
}

fn check_preconditions(env: *const ModelEnv, opts: types.CheckOptions) ?[]const u8 {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (env.symmetry != null) return "SYMMETRY already active";
    if (env.live_props.items.len > 0 or env.fairness.items.len > 0) {
        return "liveness/fairness active";
    }
    if (env.possible.items.len > 0 or env.rl_reward != null) return "POSSIBLE/RL active";
    if (env.postconditions.items.len > 0) return "POSTCONDITION active";
    if (env.alias != null or env.cfg.alias != invalid) return "ALIAS active";
    if (env.var_count() == 0) return "no state variables";
    if (opts.por) return "POR active";
    if (opts.continue_on_error) return "continue-on-error active";
    if (opts.recover_dir != null or opts.checkpoint_dir != null) {
        return "checkpoint/recover active";
    }
    return null;
}

fn sat_factorial(n: usize) u64 {
    assert(n <= max_elems);
    assert(n >= 1);
    var acc: u64 = 1;
    var k: u64 = 2;
    while (k <= n) : (k += 1) acc = acc *| k;
    return acc;
}

fn build_setup(cand: *const CandidateSet) SymmetrySetup {
    assert(cand.count <= max_blocks);
    var out: SymmetrySetup = .{};
    var total: u16 = 0;
    var order: u64 = 1;
    var i: u8 = 0;
    while (i < cand.count) : (i += 1) {
        if (!cand.ok[i]) continue;
        const blk = cand.blocks[i];
        if (total + blk.len > max_elems) continue;
        out.blocks[out.block_count] = blk;
        out.block_count += 1;
        total += blk.len;
        order = order *| sat_factorial(blk.len);
    }
    if (out.block_count == 0) {
        return .{ .fallback_reason = cand.first_reject orelse "asymmetry detected in spec" };
    }
    out.total_elems = total;
    out.group_order = order;
    out.active = true;
    assert(out.total_elems >= 2);
    return out;
}

fn install_synthetic_symmetry(
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *AstStore,
    env: *ModelEnv,
    setup: *SymmetrySetup,
) OomError!void {
    assert(setup.active);
    assert(setup.block_count > 0);
    assert(!strings.read_only);
    env.reset_scratch();
    const alias_sid = try strings.intern(gpa, "__tiger_auto_sym__");
    const perm_sid = try strings.intern(gpa, "Permutations");
    const pred_sid = try strings.intern(gpa, "__AutoSymmetry");
    env.auto_sym_alias = alias_sid;
    var cur_env = env.scopes.items[env.root_scope].root;
    var apply_nodes: [max_blocks]NodeId = undefined;
    var i: u8 = 0;
    while (i < setup.block_count) : (i += 1) {
        var name_buf: [32]u8 = undefined;
        const set_name = std.fmt.bufPrint(&name_buf, "__auto_sym_set_{d}", .{i}) catch unreachable;
        const set_sid = try strings.intern(gpa, set_name);
        const promoted = env.pool.promote(setup.blocks[i].set_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        cur_env = try env.bind_frozen_val(cur_env, set_sid, promoted);
        const id_node = try store.add_node(gpa, .{ .ident = .{
            .name = set_sid,
            .module_alias = invalid,
        } }, .{});
        const arg_slice = try AstStore.add_slice(NodeId, &store.node_ids, gpa, &.{id_node});
        apply_nodes[i] = try store.add_node(gpa, .{ .apply = .{
            .op_name = perm_sid,
            .module_alias = alias_sid,
            .args = arg_slice,
        } }, .{});
    }
    var root_node = apply_nodes[0];
    var j: u8 = 1;
    while (j < setup.block_count) : (j += 1) {
        const pair = [2]NodeId{ root_node, apply_nodes[j] };
        const args = try AstStore.add_slice(NodeId, &store.node_ids, gpa, &pair);
        root_node = try store.add_node(gpa, .{ .op = .{ .kind = .cup, .args = args } }, .{});
    }
    try env.sync_node_cache();
    const pred: eval.Pred = .{ .name = pred_sid, .node = root_node, .env = cur_env };
    setup.pred = pred;
    env.symmetry = pred;
    assert(env.node_cache.items.len == store.nodes.items.len);
}

const testing = std.testing;
const cfg_parser = @import("cfg_parser.zig");
const parser = @import("parser.zig");

const TestHarness = struct {
    strings: intern.StringPool,
    store: AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    env_ready: bool = false,

    fn init_in_place(h: *TestHarness, tla_src: []const u8, cfg_src: []const u8) !void {
        assert(tla_src.len > 0);
        assert(cfg_src.len > 0);
        try intern.StringPool.init_in_place(&h.strings, testing.allocator);
        errdefer h.strings.deinit(testing.allocator);
        AstStore.init_in_place(&h.store);
        errdefer h.store.deinit(testing.allocator);
        ast.CfgSpec.init_in_place(&h.cfg);
        errdefer h.cfg.deinit(testing.allocator);
        h.env_ready = false;
        const root = try parser.parse_module(
            testing.allocator,
            &h.strings,
            &h.store,
            tla_src,
        );
        try cfg_parser.parse(testing.allocator, &h.strings, cfg_src, &h.cfg);
        try ModelEnv.init_in_place(&h.env, testing.allocator, &h.strings, &h.store, root, &h.cfg);
        h.env_ready = true;
        assert(h.env.frozen);
    }

    fn deinit(self: *TestHarness) void {
        assert(!self.env_ready or self.env.frozen);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
        self.env_ready = false;
        assert(!self.env_ready);
    }
};

test "auto_symmetry detects clean model-value constant set without EXTENDS TLC" {
    const tla =
        \\---- MODULE CleanSym ----
        \\CONSTANT P
        \\VARIABLE f
        \\Init == f = [p \in P |-> "a"]
        \\Next == \E p \in P : f' = [f EXCEPT ![p] = "b"]
        \\Inv == \A p \in P : f[p] \in {"a", "b"}
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    var h: TestHarness = undefined;
    try h.init_in_place(tla, cfg);
    defer h.deinit();
    const setup = try analyze_and_install(
        testing.allocator,
        &h.strings,
        &h.store,
        &h.env,
        .{ .auto_symmetry = true },
    );
    try testing.expect(setup.active);
    try testing.expectEqual(@as(u8, 1), setup.block_count);
    try testing.expectEqual(@as(u16, 3), setup.total_elems);
    try testing.expectEqual(@as(u64, 6), setup.group_order);
    try testing.expect(h.env.symmetry != null);
}

test "auto_symmetry rejects pinned model value, CHOOSE, ToString, TLCGet" {
    const pinned_tla =
        \\---- MODULE Pinned ----
        \\CONSTANTS P, Leader
        \\VARIABLE x
        \\Init == x = Leader
        \\Next == x' \in P
        \\====
    ;
    const pinned_cfg = "CONSTANTS P = {p1, p2, p3}\nLeader = p1\nINIT Init\nNEXT Next\n";
    {
        var h: TestHarness = undefined;
        try h.init_in_place(pinned_tla, pinned_cfg);
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
    const choose_tla =
        \\---- MODULE ChooseSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x = CHOOSE p \in P : TRUE
        \\Next == x' \in P
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(choose_tla, "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n");
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
        try testing.expectEqualStrings("CHOOSE expression present", s.fallback_reason.?);
    }
    const tostr_tla =
        \\---- MODULE ToStrSym ----
        \\EXTENDS TLC
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' \in P
        \\Inv == ToString(x) # "p1"
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(
            tostr_tla,
            "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
    const tlcget_tla =
        \\---- MODULE TlcGetSym ----
        \\EXTENDS TLC, Naturals
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == TLCGet("level") < 2 /\ x' \in P
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(tlcget_tla, "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n");
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
}

test "auto_symmetry rejects asymmetric VIEW and liveness" {
    const view_tla =
        \\---- MODULE AsymView ----
        \\EXTENDS TLC
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' \in P
        \\V == ToString(x)
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(
            view_tla,
            "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nVIEW V\n",
        );
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
    const live_tla =
        \\---- MODULE LiveSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' \in P
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>(x \in P)
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(
            live_tla,
            "CONSTANT P = {p1, p2}\nSPECIFICATION Spec\nPROPERTY Prop\n",
        );
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
        try testing.expectEqualStrings("liveness/fairness active", s.fallback_reason.?);
    }
}

test "parse_trace_states roundtrips multi-var, diff-trace, functions, records, sets, tuples" {
    const tla =
        \\---- MODULE ParseT ----
        \\CONSTANT P
        \\VARIABLES f, s, r
        \\Init == f = [p \in P |-> 0] /\ s = {} /\ r = [k |-> <<>>]
        \\Next == UNCHANGED <<f, s, r>>
        \\====
    ;
    var h: TestHarness = undefined;
    try h.init_in_place(tla, "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n");
    defer h.deinit();
    const trace_txt =
        \\State 1: <Initial predicate>
        \\/\ f = (p1 :> 0 @@ p2 :> 0)
        \\/\ s = {}
        \\/\ r = [k |-> <<>>]
        \\
        \\State 2: <Next line 5>
        \\/\ f = (p1 :> 1 @@ p2 :> 0)
        \\/\ s = {p1}
        \\
        \\State 3: <Next line 5>
        \\(unchanged)
        \\
    ;
    var parsed = (try parse_trace_states(testing.allocator, &h.env, trace_txt)).?;
    defer parsed.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 3), parsed.state_count);
    try testing.expect(try rows_equal(&h.env, parsed.row(1), parsed.row(2)));
    const bad_txt = "State 1: <Initial predicate>\n/\\ f = <lazy function>\n";
    const bad_parsed = try parse_trace_states(testing.allocator, &h.env, bad_txt);
    try testing.expectEqual(@as(?ParsedTrace, null), bad_parsed);
}

test "auto_symmetry fails closed when pinned-value traversal exceeds budget" {
    const tla =
        \\---- MODULE TruncSym ----
        \\CONSTANTS P, Big
        \\VARIABLE x
        \\Init == x \in P /\ Big # {}
        \\Next == x' \in P
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2}\nCONSTANT Big = 0\nINIT Init\nNEXT Next\n";
    var h: TestHarness = undefined;
    try h.init_in_place(tla, cfg);
    defer h.deinit();

    const zero_v = try h.env.pool.promote(try h.env.pool.mk_int(0));
    const p1_id = h.strings.lookup("p1").?;
    const p1_v = try h.env.pool.mk_model(p1_id);
    const pin_set = try h.env.pool.promote(try h.env.pool.mk_set(&.{p1_v}));
    const pin_holder = try h.env.pool.mk_tuple(&.{ zero_v, pin_set });

    const fillers = try testing.allocator.alloc(ValueId, 500);
    defer testing.allocator.free(fillers);
    @memset(fillers, zero_v);
    const fill_tuple = try h.env.pool.mk_tuple(fillers);

    // Push pin_holder at index 0 so LIFO traversal burns > 4,096 steps on fill_tuple first.
    const big_nested = try h.env.pool.mk_tuple(&.{
        pin_holder, fill_tuple, fill_tuple, fill_tuple, fill_tuple,
        fill_tuple, fill_tuple, fill_tuple, fill_tuple, fill_tuple,
    });
    const big_id = h.strings.lookup("Big").?;
    h.env.const_vals.getPtr(big_id).?.val = try h.env.pool.promote(big_nested);

    const s1 = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(!s1.active);
    try testing.expectEqualStrings("pinned-value traversal budget exceeded", s1.fallback_reason.?);

    // Also verify single-node fanout > 4,096 children with {p1} at the end fails closed.
    const wide = try testing.allocator.alloc(ValueId, max_val_work + 16);
    defer testing.allocator.free(wide);
    @memset(wide, zero_v);
    wide[wide.len - 1] = pin_set;
    const big_wide = try h.env.pool.mk_tuple(wide);
    h.env.const_vals.getPtr(big_id).?.val = try h.env.pool.promote(big_wide);

    const s2 = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(!s2.active);
    try testing.expectEqualStrings("pinned-value traversal budget exceeded", s2.fallback_reason.?);
}

test "auto_symmetry pins model values inside const_op_entries" {
    const tla =
        \\---- MODULE ConstOpPinSym ----
        \\CONSTANTS P, F(_)
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' = F(0)
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2}\nCONSTANT F(0) = p1\nINIT Init\nNEXT Next\n";
    var h: TestHarness = undefined;
    try h.init_in_place(tla, cfg);
    defer h.deinit();

    const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(!s.active);
}
