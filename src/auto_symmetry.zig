//! Opt-in automatic symmetry detection (`--auto-symmetry`) and unreduced trace replay.
//!
//! Statically certifies disjoint `MODEL VALUE` constant sets that the specification treats
//! purely symmetrically (no ordering, arithmetic, sequence indexing, `CHOOSE`, explicit pinned
//! model values, or non-equivariant operators/VIEW), wires them into the existing `SYMMETRY`
//! canonicalizer via `ModelEnv.install_auto_symmetry`, and independently replays every
//! reported counterexample trace against unreduced semantics before reporting.
//!
//! Analyzes `core_ir.CoreModel` produced by read-only `core_desugar.desugar_model_opts`.
//! Zero imports of `ast.zig`. Zero runtime recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_desugar = @import("core_desugar.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const cand_mod = @import("auto_symmetry_cand.zig");
const checker_mod = @import("auto_symmetry_checker.zig");
const parse_mod = @import("auto_symmetry_parse.zig");
const replay_mod = @import("auto_symmetry_replay.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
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
const CoreChecker = checker_mod.CoreChecker;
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
    store: anytype,
    env: *ModelEnv,
    opts: types.CheckOptions,
) OomError!SymmetrySetup {
    assert(env.frozen);
    assert(opts.auto_symmetry);
    var setup = try analyze(gpa, env, opts);
    if (!setup.active) return setup;
    try install_synthetic_symmetry(strings, store, env, &setup);
    assert(env.symmetry != null);
    return setup;
}

/// Pure static analysis phase (does not mutate `env` or `env.store`).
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
    var model = core_desugar.desugar_model_opts(
        gpa,
        env,
        .{ .use_next_root = true },
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .fallback_reason = "CoreIR desugar unsupported" },
    };
    defer model.deinit(gpa);
    const const_pool = model.ir.const_pool orelse {
        return .{ .fallback_reason = "CoreIR constant pool missing" };
    };
    var checker: CoreChecker = .{
        .gpa = gpa,
        .model = &model,
        .const_pool = const_pool,
        .cand = &cand,
    };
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
    strings: *intern.StringPool,
    store: anytype,
    env: *ModelEnv,
    setup: *SymmetrySetup,
) OomError!void {
    assert(setup.active);
    assert(setup.block_count > 0);
    var sets: [max_blocks]ValueId = undefined;
    var i: u8 = 0;
    while (i < setup.block_count) : (i += 1) sets[i] = setup.blocks[i].set_val;
    setup.pred = try env.install_auto_symmetry(strings, store, sets[0..setup.block_count]);
    assert(env.symmetry != null);
}

const testing = std.testing;
const test_support = @import("test_support.zig");
const TestModel = test_support.TestModel;

fn expect_analyze(
    tla: []const u8,
    cfg: []const u8,
    loaded: bool,
    want_active: bool,
    want_reason: ?[]const u8,
) !void {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var h: TestModel = undefined;
    if (loaded) {
        try h.init_loaded_in_place(testing.allocator, tla, cfg);
    } else {
        try h.init_in_place(testing.allocator, tla, cfg);
    }
    defer h.deinit(testing.allocator);
    const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expectEqual(want_active, s.active);
    if (want_reason) |r| try testing.expectEqualStrings(r, s.fallback_reason.?);
}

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
    var h: TestModel = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);
    const setup = try analyze_and_install(
        testing.allocator,
        &h.spec.strings,
        &h.spec.store,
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
    try expect_analyze(
        pinned_tla,
        "CONSTANTS P = {p1, p2, p3}\nLeader = p1\nINIT Init\nNEXT Next\n",
        false,
        false,
        null,
    );
    const choose_tla =
        \\---- MODULE ChooseSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x = CHOOSE p \in P : TRUE
        \\Next == x' \in P
        \\====
    ;
    try expect_analyze(
        choose_tla,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n",
        false,
        false,
        "CHOOSE expression present",
    );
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
    try expect_analyze(
        tostr_tla,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
        true,
        false,
        null,
    );
    const tlcget_tla =
        \\---- MODULE TlcGetSym ----
        \\EXTENDS TLC, Naturals
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == TLCGet("level") < 2 /\ x' \in P
        \\====
    ;
    try expect_analyze(
        tlcget_tla,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n",
        true,
        false,
        null,
    );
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
    try expect_analyze(
        view_tla,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nVIEW V\n",
        true,
        false,
        null,
    );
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
    try expect_analyze(
        live_tla,
        "CONSTANT P = {p1, p2}\nSPECIFICATION Spec\nPROPERTY Prop\n",
        false,
        false,
        "liveness/fairness active",
    );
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
    var h: TestModel = undefined;
    try h.init_in_place(testing.allocator, tla, "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n");
    defer h.deinit(testing.allocator);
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
    var h: TestModel = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);

    const zero_v = try h.env.pool.promote(try h.env.pool.mk_int(0));
    const p1_id = h.spec.strings.lookup("p1").?;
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
    const big_id = h.spec.strings.lookup("Big").?;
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
    var h: TestModel = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);

    const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(!s.active);
}

test "auto_symmetry rejects order/arith via LET and helper op calls and primed params" {
    const let_tla =
        \\---- MODULE LetOrderSym ----
        \\EXTENDS Naturals
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == \E p \in P : LET q == p IN q < 1 /\ x' = q
        \\====
    ;
    try expect_analyze(
        let_tla,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n",
        true,
        false,
        null,
    );
    const op_tla =
        \\---- MODULE HelperOrderSym ----
        \\EXTENDS Naturals
        \\CONSTANT P
        \\VARIABLE x
        \\LessOne(a) == a < 1
        \\Init == x \in P
        \\Next == LessOne(0) /\ \E p \in P : LessOne(p) /\ x' = p
        \\====
    ;
    try expect_analyze(
        op_tla,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n",
        true,
        false,
        null,
    );
    const primed_tla =
        \\---- MODULE PrimedParamSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\SetTo(v, target) == v' = target
        \\Init == x \in P
        \\Next == \E p \in P : SetTo(x, p)
        \\====
    ;
    try expect_analyze(
        primed_tla,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n",
        false,
        false,
        "primed local/param reference unsupported",
    );
}

test "auto_symmetry accepts unsplit existential Next over model-value set" {
    const tla =
        \\---- MODULE UnsplitNextSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == \E p \in P : x' = p
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\n";
    var h: TestModel = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);
    const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(s.active);
    try testing.expectEqual(@as(u8, 1), s.block_count);
    try testing.expectEqual(@as(u16, 3), s.total_elems);
}

test "auto_symmetry seals A-T438-4c unbounded CHOOSE, builtins, and helper mask growth" {
    const cfg = "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    const cases = [_]struct { tla: []const u8, use_cfg: []const u8 }{
        .{
            .tla =
            \\---- MODULE UnbChoose ----
            \\CONSTANT P
            \\VARIABLE x
            \\Init == x \in P
            \\Next == x' \in P
            \\Inv == (FALSE => (CHOOSE y : TRUE) = 0)
            \\====
            ,
            .use_cfg = cfg,
        },
        .{
            .tla =
            \\---- MODULE AntiFcnSound ----
            \\EXTENDS Functions
            \\CONSTANT P
            \\VARIABLE x, step
            \\Picked == AntiFunction([p \in P |-> 0])[0]
            \\Init == x \in P /\ step = 0
            \\Next == (step = 0 /\ step' = 1 /\ x' = x) \/ UNCHANGED <<x, step>>
            \\Inv == ~(step = 1 /\ x # Picked)
            \\====
            ,
            .use_cfg = cfg,
        },
        .{
            .tla =
            \\---- MODULE FoldSeqSound ----
            \\EXTENDS SequencesExt
            \\CONSTANT P
            \\VARIABLE x, step
            \\First(a, b) == IF b = 0 THEN a ELSE b
            \\Picked == FoldSeq(First, 0, [p \in P |-> p])
            \\Init == x \in P /\ step = 0
            \\Next == (step = 0 /\ step' = 1 /\ x' = x) \/ UNCHANGED <<x, step>>
            \\Inv == ~(step = 1 /\ x # Picked)
            \\====
            ,
            .use_cfg = cfg,
        },
        .{
            .tla =
            \\---- MODULE HelperSeqOrderRev ----
            \\EXTENDS Naturals, Sequences
            \\CONSTANT P
            \\VARIABLE x
            \\Check(s, idx) == s[idx] \in P
            \\Init == x \in P
            \\Next == \E p \in P : (Check([q \in P |-> q], p) \/ Check(<<p>>, 1)) /\ x' = p
            \\====
            ,
            .use_cfg = "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\n",
        },
        .{
            .tla =
            \\---- MODULE HelperSetArg ----
            \\EXTENDS Naturals
            \\CONSTANT P
            \\VARIABLE x
            \\CheckSet(S) == \E a \in S : a < 1
            \\Init == x \in P
            \\Next == CheckSet(P \cup P) /\ x' \in P
            \\====
            ,
            .use_cfg = "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\n",
        },
    };
    for (cases) |c| {
        try expect_analyze(c.tla, c.use_cfg, false, false, null);
    }
}
