//! End-to-end pipeline tests for TLC 1.8.0 semantics, v0122 bailouts, track2, and v014.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const corpus_tests = @import("pipeline_corpus_tests.zig");
const types = @import("types.zig");

const check_text = core_tests.check_text;
const expect_counts = core_tests.expect_counts;
const expect_text = core_tests.expect_text;
const expect_fuzztla_status = corpus_tests.expect_fuzztla_status;

fn expect_assume_status(tla: []const u8, want: types.CheckStatus) !void {
    assert(tla.len > 0);
    assert(want == .ok or want == .assumption);
    var r = check_text(tla, "\n", .{});
    defer r.deinit(testing.allocator);
    if (r.status != want) std.debug.print("unexpected: {?s}\n", .{r.message});
    try testing.expectEqual(want, r.status);
    try expect_counts(&r, 0, 0, 0);
}

test "pipeline: TLC 1.8.0 skips other-length tuples in an enumerated tuple filter" {
    const head = "---- MODULE M ----\nEXTENDS Integers, FiniteSets\n";
    const holds = [_][]const u8{
        "ASSUME {<<a, b>> \\in {<<1, 2, 3>>} : a + b = 3} = {}\n",
        "ASSUME {<<a, b>> \\in {<<1, 2>>, <<1, 2, 3>>} : a + b = 3} = {<<1, 2>>}\n",
        "ASSUME {<<a, b>> \\in {<<>>, <<1>>, <<1, 2>>, <<1, 2, 3>>} : TRUE} = {<<1, 2>>}\n",
        "ASSUME {<<a, b, c>> \\in {<<1, 2>>} : TRUE} = {}\n",
        "ASSUME Cardinality({<<a, b>> \\in {<<1>>, <<1, 2>>} : TRUE}) = 1\n",
        // The predicate never runs on a skipped tuple (no division by zero).
        "ASSUME {<<a, b>> \\in {<<2, 1>>, <<1, 1, 3>>} : 1 \\div (a - b) = 1} = {<<2, 1>>}\n",
        // A tuple represented by a function on 1..n is a tuple (b6b70662).
        "ASSUME {<<a, b>> \\in {[i \\in 1..2 |-> i]} : a + b = 3} = {<<1, 2>>}\n",
        // Lazy membership in a filter over an enumerated set agrees with the eager filter.
        "ASSUME <<1, 2, 3>> \\notin {<<a, b>> \\in {<<1, 2, 3>>} : a + b = 3}\n",
        "ASSUME <<1>> \\notin {<<a, b>> \\in {<<1>>, <<1, 2>>} : TRUE}\n",
    };
    inline for (holds) |a| try expect_assume_status(head ++ a ++ "====\n", .ok);
    // Still refused, as by TLC 1.8.0: a non-tuple element, and a lazily represented domain
    // (TLC keeps `\X` as a SetPredValue, whose enumeration refuses a triple).
    const refused = [_][]const u8{
        "ASSUME {<<a, b>> \\in {1} : TRUE} = {}\n",
        "ASSUME {<<a, b>> \\in ({1} \\X {2} \\X {3}) : TRUE} = {}\n",
        "ASSUME {<<a, b>> \\in {[x |-> 1, y |-> 2]} : TRUE} = {}\n",
    };
    inline for (refused) |a| try expect_assume_status(head ++ a ++ "====\n", .assumption);
}

test "pipeline: TLC 1.8.0 binds a tuple-bound function parameter to a function on 1..n" {
    const head = "---- MODULE M ----\nEXTENDS Integers\n";
    const holds = [_][]const u8{
        "ASSUME [<<a, b>> \\in {[i \\in 1..2 |-> i]} |-> a + b] = [t \\in {<<1, 2>>} |-> 3]\n",
        "ASSUME [<<a, b>> \\in {[i \\in 1..2 |-> 10 * i]} |-> a + b][<<10, 20>>] = 30\n",
        "ASSUME LET f == [<<a, b>> \\in {[i \\in {1, 2} |-> i], <<3, 4>>} |-> a * b]\n" ++
            "       IN f[<<3, 4>>] = 12 /\\ f[<<1, 2>>] = 2\n",
    };
    inline for (holds) |a| try expect_assume_status(head ++ a ++ "====\n", .ok);
    // ed8c8f1c: a domain tuple of another length (or a non-tuple) is refused.
    const refused = [_][]const u8{
        "ASSUME DOMAIN [<<a, b>> \\in {<<1, 2, 3>>} |-> 42] = {<<1, 2, 3>>}\n",
        "ASSUME [<<a, b>> \\in {[x |-> 1, y |-> 2]} |-> 42] = [t \\in {<<1, 2>>} |-> 42]\n",
    };
    inline for (refused) |a| try expect_assume_status(head ++ a ++ "====\n", .assumption);
}

fn expect_inv_trace(tla: []const u8, cfg: []const u8, counts: [3]u32, last: []const u8) !void {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    assert(counts[0] >= counts[1]);
    var r = check_text(tla, cfg, .{});
    defer r.deinit(testing.allocator);
    if (r.status != .invariant) std.debug.print("unexpected: {?s}\n", .{r.message});
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try expect_counts(&r, counts[0], counts[1], counts[2]);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, last) != null);
}

test "pipeline: TLC 1.8.0 applies a state-level function body in its own state (#1532)" {
    // tlaplus test-model Github1532{,En}.tla: 4 generated / 3 distinct / depth 3 in TLC 1.8.0
    // (each successor counted once, though Next reaches it through two disjuncts).
    const head =
        \\---- MODULE G ----
        \\EXTENDS Naturals
        \\VARIABLES x, f, y
        \\Init == x = 0 /\ y = 0 /\ f = [i \in UNION {1..2} |-> x = 0]
        \\Inv == y = 0
        \\View == <<x, y>>
        \\
    ;
    const step2 = "\\/ x = 0 /\\ x' = 1 /\\ UNCHANGED <<f, y>>\n";
    const stutter = "\\/ UNCHANGED <<x, f, y>>\n====\n";
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\n";
    const last = "/\\ f = <<TRUE, TRUE>>\n/\\ x = 1\n/\\ y = 1";
    const plain = "Next ==\n" ++ step2 ++ "\\/ x = 1 /\\ f[1] /\\ y' = 1 /\\ UNCHANGED <<x, f>>\n";
    try expect_inv_trace(head ++ plain ++ stutter, cfg, .{ 4, 3, 3 }, last);
    const en = "Next ==\n" ++ step2 ++
        "\\/ x = 1 /\\ ENABLED (f[1] /\\ y' = 1) /\\ y' = 1 /\\ UNCHANGED <<x, f>>\n";
    try expect_inv_trace(head ++ en ++ stutter, cfg, .{ 4, 3, 3 }, last);
    const init_only =
        \\---- MODULE GI ----
        \\EXTENDS Naturals
        \\VARIABLES x, f, y
        \\Init == x = 1 /\ f = [i \in UNION {1..2} |-> i = x] /\ f[1] /\ y = 1
        \\Next == UNCHANGED <<x, f, y>>
        \\Inv == y = 0
        \\====
    ;
    const icfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const ilast = "/\\ f = <<TRUE, FALSE>>\n/\\ x = 1\n/\\ y = 1";
    try expect_inv_trace(init_only, icfg, .{ 1, 1, 1 }, ilast);
}

test "pipeline: TLC 1.8.0 evaluates F'[1] and an action-level argument in the successor" {
    // tlaplus test-model PrimedFcnApply{,En}.tla and Github1532ActionArg{,En}.cfg.
    const primed =
        \\---- MODULE P ----
        \\VARIABLE x, y
        \\Init == x = 0 /\ y = 0
        \\F == [i \in {1} |-> i = x]
        \\NextFN == (x' = 1 /\ F'[1] /\ y' = 1) \/ UNCHANGED <<x, y>>
        \\Inv == y = 0
        \\====
    ;
    const pcfg = "INIT Init\nNEXT NextFN\nINVARIANT Inv\n";
    try expect_inv_trace(primed, pcfg, .{ 2, 2, 2 }, "/\\ x = 1\n/\\ y = 1");
    const primed_en =
        \\---- MODULE PE ----
        \\VARIABLE x
        \\Init == x = 0
        \\F == [i \in {1} |-> i = x]
        \\Next == (ENABLED (x' = 1 /\ F'[1]) /\ x' = 1) \/ UNCHANGED x
        \\Inv == x = 0
        \\====
    ;
    const ecfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try expect_inv_trace(primed_en, ecfg, .{ 2, 2, 2 }, "x = 1");
    const action_arg =
        \\---- MODULE A ----
        \\VARIABLE x
        \\Init == x = 0
        \\Fcn(P) == [i \in {1} |-> P]
        \\Next == Fcn(x' = 1)[1]
        \\CanApply(P) == ENABLED Fcn(P)[1]
        \\NextEnabled == CanApply(x' = 1) /\ x' = 1
        \\Inv == x = 0
        \\====
    ;
    try expect_inv_trace(action_arg, ecfg, .{ 2, 2, 2 }, "x = 1");
    const acfg = "INIT Init\nNEXT NextEnabled\nINVARIANT Inv\n";
    try expect_inv_trace(action_arg, acfg, .{ 2, 2, 2 }, "x = 1");
    // Infinite-domain (truly lazy) primed F'[1] in Next and inside ENABLED (350f5ea6 + 691068b0).
    const lazy_primed =
        \\---- MODULE LP ----
        \\EXTENDS Naturals
        \\VARIABLE x, y
        \\Init == x = 0 /\ y = 0
        \\F == [i \in Nat |-> i = x]
        \\NextFN == (x' = 1 /\ F'[1] /\ y' = 1) \/ UNCHANGED <<x, y>>
        \\NextEn == (ENABLED (x' = 1 /\ F'[1]) /\ x' = 1 /\ y' = 1) \/ UNCHANGED <<x, y>>
        \\Inv == y = 0
        \\====
    ;
    try expect_inv_trace(lazy_primed, pcfg, .{ 2, 2, 2 }, "/\\ x = 1\n/\\ y = 1");
    const lecfg = "INIT Init\nNEXT NextEn\nINVARIANT Inv\n";
    try expect_inv_trace(lazy_primed, lecfg, .{ 2, 2, 2 }, "/\\ x = 1\n/\\ y = 1");
    // State-level lazy function body with disjunction produces 1 successor, not 2 (350f5ea6).
    const lazy_disj =
        \\---- MODULE LD ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\F == [i \in Nat |-> x = 0 \/ x = 0]
        \\Next == (F[1] /\ x' = 1) \/ UNCHANGED x
        \\====
    ;
    try expect_text(lazy_disj, "INIT Init\nNEXT Next\n", .{}, .{
        .generated = 4,
        .distinct = 2,
        .depth = 2,
    });
}

test "tlc 1.8.0: infinite lazy function state variable closure" {
    const lazy_state_var =
        \\---- MODULE LSV ----
        \\EXTENDS Naturals
        \\VARIABLES x, f, y
        \\Init == x = 0 /\ y = 0 /\ f = [i \in Nat |-> x = 0]
        \\Next ==
        \\    \/ (x = 0 /\ x' = 1 /\ UNCHANGED <<f, y>>)
        \\    \/ (x = 1 /\ f[1] /\ y' = 1 /\ UNCHANGED <<x, f>>)
        \\    \/ UNCHANGED <<x, f, y>>
        \\NextEn ==
        \\    \/ (x = 0 /\ x' = 1 /\ UNCHANGED <<f, y>>)
        \\    \/ (x = 1 /\ ENABLED (f[1] /\ y' = 1) /\ y' = 1 /\ UNCHANGED <<x, f>>)
        \\    \/ UNCHANGED <<x, f, y>>
        \\Inv == y = 0
        \\View == <<x, y>>
        \\====
    ;
    const lsv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nVIEW View\n";
    var r_lsv = check_text(lazy_state_var, lsv_cfg, .{});
    defer r_lsv.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r_lsv.status);
    const lsv_en_cfg = "INIT Init\nNEXT NextEn\nINVARIANT Inv\nVIEW View\n";
    try expect_text(lazy_state_var, lsv_en_cfg, .{}, .{ .status = .invariant });
}

fn expect_inv_tiers(
    tla: []const u8,
    cfg: []const u8,
    generated: u64,
    distinct: u64,
    depth: u32,
) !void {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    assert(distinct > 0);
    assert(generated >= distinct);
    for ([_]types.TierMode{ .auto, .force_general }) |tier| {
        var r = check_text(tla, cfg, .{ .workers = 1, .tier_mode = tier });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, r.status);
        try expect_counts(&r, generated, distinct, depth);
    }
}

fn fcn_bailout_spec(comptime name: []const u8, comptime expr: []const u8) []const u8 {
    assert(name.len > 0);
    assert(expr.len > 0);
    return "---- MODULE " ++ name ++ " ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE f\n" ++
        "TypeOK == f \\in [1..2 -> {\"a\", \"b\"}]\n" ++
        "Init == f \\in [1..2 -> {\"a\", \"b\"}]\n" ++
        "Next == (\\E i \\in 1..2 : f' = [f EXCEPT ![i] = \"a\"])\n" ++
        "     \\/ (f[1] = \"b\" /\\ f[2] = \"b\" /\\ f' = " ++ expr ++ ")\n" ++
        "====\n";
}

test "v0122: function domain change and packed bailout soundness" {
    const fcn_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    // RedFableTypeGrow: growing domain 1..2 -> 1..3 must bail out of packed JIT.
    const fcn_grow =
        \\---- MODULE RedFableTypeGrow ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [1..2 -> {"a", "b"}]
        \\Init == f \in [1..2 -> {"a", "b"}]
        \\Flip == \E i \in 1..2 : f' = [f EXCEPT ![i] = IF @ = "a" THEN "b" ELSE "a"]
        \\Grow == f[1] = "b" /\ f[2] = "b" /\ f' = [i \in 1..3 |-> "b"]
        \\Next == Flip \/ Grow
        \\====
    ;
    try expect_inv_tiers(fcn_grow, fcn_cfg, 13, 5, 2);

    // Sibling domain shrink (1..2 -> 1..1), shift (1..2 -> 2..3), and range escape.
    const fcn_shrink = comptime fcn_bailout_spec("FcnShrink", "[i \\in 1..1 |-> \"b\"]");
    try expect_inv_tiers(fcn_shrink, fcn_cfg, 13, 5, 2);

    const fcn_shift = comptime fcn_bailout_spec("FcnShift", "[i \\in 2..3 |-> \"b\"]");
    try expect_inv_tiers(fcn_shift, fcn_cfg, 13, 5, 2);

    const fcn_escape = comptime fcn_bailout_spec("FcnEscape", "[i \\in 1..2 |-> \"c\"]");
    try expect_inv_tiers(fcn_escape, fcn_cfg, 13, 5, 2);
}

test "v0122: record extra field, sequence elem domain, tuple domain bailouts" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    // Record literal adding an extra field beyond inferred record schema.
    const rec_grow =
        \\---- MODULE RecGrow ----
        \\VARIABLE r
        \\TypeOK == r \in [a : {0, 1}, b : {0, 1}]
        \\Init == r = [a |-> 0, b |-> 0]
        \\Next == r' = [a |-> 1, b |-> 0, c |-> 1]
        \\====
    ;
    try expect_inv_tiers(rec_grow, cfg, 2, 2, 2);

    // Sequence assignment across mismatched element domains (Seq({1,2}) <- Seq({1,2,3})).
    const seq_mismatch =
        \\---- MODULE SeqMismatch ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES s, t
        \\TypeOK == s \in {<<>>, <<1>>, <<2>>} /\ t \in {<<1, 3>>, <<3>>}
        \\Init == s = <<1>> /\ t = <<1, 3>>
        \\Next == (s' = Tail(t) /\ UNCHANGED t) \/ UNCHANGED <<s, t>>
        \\====
    ;
    try expect_inv_tiers(seq_mismatch, cfg, 2, 2, 2);

    // Multi-name quantifier (\A p, q \in crit : p = q) must not alias p and q in GPU/JIT.
    const multi_quant =
        \\---- MODULE MultiQuant ----
        \\VARIABLE crit
        \\TypeOK == crit \subseteq {1, 2} /\ (\A p, q \in crit : p = q)
        \\Init == crit = {1}
        \\Next == crit' = crit \union {2}
        \\====
    ;
    try expect_inv_tiers(multi_quant, cfg, 2, 2, 2);

    // Tuple literal assigned onto non-1..n function domain {2, 3}.
    const tuple_dom =
        \\---- MODULE TupleDom ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [{2, 3} -> {"a", "b"}]
        \\Init == f = [i \in {2, 3} |-> "a"]
        \\Next == f' = <<"a", "b">>
        \\====
    ;
    try expect_inv_tiers(tuple_dom, cfg, 2, 2, 2);

    // Multi-variable function domain [i, j \in 1..2 |-> "a"] vs 1..2 domain.
    const fcn_multi =
        \\---- MODULE FcnMulti ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\TypeOK == f \in [1..2 -> {"a", "b"}]
        \\Init == f = [i \in 1..2 |-> "a"]
        \\Next == f' = [i, j \in 1..2 |-> "a"]
        \\====
    ;
    try expect_inv_tiers(fcn_multi, cfg, 2, 2, 2);
}

test "v0122: temporal init atom evaluation and tableau pruning parity" {
    const gpa = testing.allocator;
    const io = testing.io;
    const cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\n";
    // []ENABLED is an implied invariant (level < 2), checked after explicit Inv.
    const box_en =
        \\---- MODULE BoxEn ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Inv == x = 1
        \\Prop == [](ENABLED (x' = (CHOOSE y \in {1} : FALSE)))
        \\====
    ;
    try expect_fuzztla_status(gpa, io, box_en, cfg, .invariant);
    const box_en_alone =
        \\---- MODULE BoxEnAlone ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\Prop == [](ENABLED (x = 1 /\ x' = 1))
        \\====
    ;
    const prop_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    try expect_fuzztla_status(gpa, io, box_en_alone, prop_cfg, .invariant);

    // Short-circuiting tableau init predicates (50721bd0713d) and pure PEM ([]<>/<>[]).
    const short_tab =
        \\---- MODULE ShortTab ----
        \\EXTENDS Integers
        \\VARIABLE v
        \\Init == v = FALSE
        \\Next == UNCHANGED v
        \\Spec == Init /\ [][Next]_v
        \\Inv == v
        \\Bad == (CHOOSE y \in {1} : FALSE) = 0
        \\Prop == <>([](((v ~> <>([]Bad ~> v)) ~> FALSE) ~> v) ~> FALSE) ~> v
        \\====
    ;
    try expect_fuzztla_status(gpa, io, short_tab, cfg, .invariant);
    const pem_head =
        \\---- MODULE PemHead ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Spec == Init /\ [][Next]_x
        \\Inv == x = 1
        \\Bad == (CHOOSE y \in {1} : FALSE) = 0
        \\
    ;
    try expect_fuzztla_status(gpa, io, pem_head ++ "Prop == []<>Bad\n====\n", cfg, .invariant);
    try expect_fuzztla_status(gpa, io, pem_head ++ "Prop == <>[]Bad\n====\n", cfg, .invariant);
    try expect_fuzztla_status(gpa, io, pem_head ++ "Prop == [][]Bad\n====\n", cfg, .runtime_error);

    // Dead atom under <>FALSE ~> ... pruned by alpha-first tableau (08f77ca36c4a).
    const dead_atom =
        \\---- MODULE DeadAtom ----
        \\EXTENDS Integers
        \\VARIABLE step
        \\Init == step = 0
        \\Next == (step < 5 /\ step' = step + 1) \/ UNCHANGED step
        \\Inv == -step <= step
        \\Spec == Init /\ [][Next]_step
        \\Prop == <>((<>FALSE ~> (([](CASE step > 1 -> FALSE) => FALSE) => FALSE)) ~> FALSE)
        \\====
    ;
    try expect_text(dead_atom, cfg, .{ .workers = 1, .check_deadlock = false }, .{
        .status = .property,
        .generated = 12,
        .distinct = 6,
        .depth = 6,
    });
}

test "track2: single ASSUME/Lowered pass across a JIT decline" {
    const gpa = testing.allocator;
    // Verify ASSUME + Lowered reuse across the JIT decline on a temporal model.
    const tla =
        \\---- MODULE SingleAssume ----
        \\EXTENDS Integers, FiniteSets, TLC
        \\VARIABLE s
        \\ASSUME TLCSet(1, 7) /\ TLCGet(1) = 7
        \\Init == s = {} /\ TLCGet(1) = 7
        \\Next == s' = IF Cardinality(s) < 2 THEN s \cup {Cardinality(s)} ELSE s
        \\Spec == Init /\ [][Next]_s /\ WF_s(Next)
        \\Prop == <>(s = {0, 1})
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    var r = check_text(tla, cfg, .{ .workers = 1, .check_deadlock = false });
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    try testing.expect(r.jit_decline_reason != null);
}

test "v014: WF non-var subscript short-circuits false action and empty init liveness ok" {
    const gpa = testing.allocator;

    // 10k FuzzTLA dispute (480062066a1f): WF_(CASE FALSE -> 0)(var0) with var0 = FALSE must
    // short-circuit <<var0>>_v without evaluating the failing CASE subscript (rc=13, not rc=75).
    const wf_tla =
        \\---- MODULE MiniWfShortCircuit ----
        \\EXTENDS Integers
        \\VARIABLES var0, step
        \\Init == var0 = FALSE /\ step = 0
        \\Next == (step < 2 /\ var0' = FALSE /\ step' = step + 1) \/ UNCHANGED <<var0, step>>
        \\Fairness == WF_(CASE FALSE -> 0)(var0)
        \\Spec == Init /\ [][Next]_<<var0, step>> /\ Fairness
        \\Prop == <>(FALSE)
        \\Liveness == Fairness => Prop
        \\====
    ;
    const wf_cfg = "SPECIFICATION Spec\nPROPERTY Liveness\n";
    try expect_text(wf_tla, wf_cfg, .{ .workers = 1, .check_deadlock = false }, .{
        .status = .property,
    });

    // 10k FuzzTLA crash (aec3d3dd0bf6): 0 initial states + PROPERTY Liveness must return ok
    // (0 distinct states) rather than panicking in liveness.check_liveness. The packed-graph
    // liveness path is the general tier now; the forced JIT tier declines temporal properties.
    const empty_tla =
        \\---- MODULE EmptyInitBitpackLive ----
        \\EXTENDS Integers
        \\VARIABLES x, step
        \\Init == x \in { v \in BOOLEAN : FALSE } /\ step = 0
        \\Next == (step < 2 /\ x' = x /\ step' = step + 1) \/ UNCHANGED <<x, step>>
        \\Spec == Init /\ [][Next]_<<x, step>>
        \\Prop == <>(x)
        \\====
    ;
    const empty_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    var empty_res = check_text(empty_tla, empty_cfg, .{
        .workers = 1,
        .check_deadlock = false,
        .tier_mode = .force_general,
    });
    defer empty_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, empty_res.status);
    try testing.expectEqual(@as(u64, 0), empty_res.distinct);
    var forced = check_text(empty_tla, empty_cfg, .{
        .workers = 1,
        .check_deadlock = false,
        .tier_mode = .force_bitpack,
    });
    defer forced.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, forced.status);
    try testing.expect(std.mem.indexOf(u8, forced.message.?, "temporal properties") != null);
}
