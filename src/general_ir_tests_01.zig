//! Extracted `general_ir` unit tests (part 1 of 4).

const std = @import("std");
const testing = std.testing;
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");
const test_support = @import("test_support.zig");
const general_ir = @import("general_ir.zig");
const th = @import("general_ir_tests_common.zig");

const ValueId = value.ValueId;
const TestModel = test_support.TestModel;
const ClauseKind = general_ir.ClauseKind;
const PackedCode = general_ir.PackedCode;
const EvalBoolResult = general_ir.EvalBoolResult;
const VmExec = general_ir.VmExec;
const invalid_pc = general_ir.invalid_pc;
const run_vm_actions = th.run_vm_actions;
const load_init_rows = th.load_init_rows;
const check_oracle_model = th.check_oracle_model;

test "general_ir Ordered Emission Oracle: PlusCal pc index, EXCEPT @, LET, quantifiers, PINS" {
    const tla =
        \\---- MODULE OraclePlusCal ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES pc, x, y, bag
        \\vars == <<pc, x, y, bag>>
        \\Init == pc = [p \in 1..2 |-> "a"] /\ x = 0 /\ y = [k \in 1..2 |-> 0] /\ bag = {}
        \\StepA(p) ==
        \\  /\ pc[p] = "a"
        \\  /\ x < 3
        \\  /\ LET d == x + 1 IN
        \\     /\ x' = d
        \\     /\ pc' = [pc EXCEPT ![p] = "b"]
        \\     /\ y' = [y EXCEPT ![p] = @ + p]
        \\     /\ UNCHANGED bag
        \\StepB(p) ==
        \\  /\ pc[p] = "b"
        \\  /\ IF y[p] > 1 THEN bag' = bag \cup {p} ELSE UNCHANGED bag
        \\  /\ pc' = [pc EXCEPT ![p] = "a"]
        \\  /\ UNCHANGED <<x, y>>
        \\Nondet ==
        \\  /\ x = 3
        \\  /\ \E v \in 1..2 : x' = v /\ UNCHANGED <<pc, y, bag>>
        \\Next == (\E p \in 1..2 : StepA(p) \/ StepB(p)) \/ Nondet
        \\InvX == x >= 0 /\ x <= 3
        \\InvBag == \A e \in bag : e \in 1..2
        \\InvY == \A k \in 1..2 : y[k] >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS InvX InvBag InvY\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "general_ir Ordered Emission Oracle: short-circuiting call-by-name errors and EXCEPT miss" {
    const tla =
        \\---- MODULE OracleErrors ----
        \\EXTENDS Integers
        \\VARIABLES x, f
        \\SafeDiv(g, d) == g /\ (1 \div d = 1)
        \\Init == x \in 0..2 /\ f = [k \in 1..2 |-> k]
        \\Act1 ==
        \\  /\ SafeDiv(x > 0, x)
        \\  /\ x' = x - 1
        \\  /\ f' = [f EXCEPT ![99] = 1 \div 0, ![1] = @ + 1]
        \\Act2 ==
        \\  /\ x = 0
        \\  /\ x' = 2
        \\  /\ UNCHANGED f
        \\Next == Act1 \/ Act2
        \\Inv == (x = 0) \/ (1 \div x >= 0)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "general_ir Ordered Emission Oracle: randomized multi-action state machines" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x11B_04AC1E);
    const rnd = prng.random();
    var case_idx: u32 = 0;
    while (case_idx < 25) : (case_idx += 1) {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        const bound_hi = rnd.intRangeAtMost(u32, 2, 4);
        const p1 = rnd.intRangeAtMost(u32, 0, bound_hi);
        const p2 = rnd.intRangeAtMost(u32, 0, bound_hi);
        try buf.print(gpa,
            \\---- MODULE Rnd{d} ----
            \\EXTENDS Integers, FiniteSets
            \\VARIABLES a, b, s
            \\Init == a \in 0..{d} /\ b \in 0..1 /\ s = {{}}
            \\A1 == /\ a = {d} /\ a' = (a + 1) % {d} /\ UNCHANGED <<b, s>>
            \\A2 == /\ a # {d}
            \\      /\ IF b = 0 THEN (b' = 1 /\ s' = s \cup {{a}})
            \\         ELSE (b' = 0 /\ s' = s \ {{a}})
            \\      /\ UNCHANGED a
            \\A3 == /\ a = {d} /\ \E k \in 0..1 : b' = k /\ UNCHANGED <<a, s>>
            \\Next == A1 \/ A2 \/ A3
            \\InvA == a >= 0 /\ a <= {d}
            \\InvB == b \in {{0, 1}}
            \\InvS == \A e \in s : e >= 0 /\ e <= {d}
            \\====
            \\
        , .{ case_idx, bound_hi, p1, bound_hi + 1, p2, p2, bound_hi, bound_hi });
        try check_oracle_model(
            gpa,
            buf.items,
            "INIT Init\nNEXT Next\nINVARIANTS InvA InvB InvS\n",
            true,
        );
    }
}

test "general_ir: primed LET marks action mask opaque and forward-ref LET matches AST" {
    const gpa = testing.allocator;
    const tla_let =
        \\---- MODULE ForwardLet ----
        \\EXTENDS Integers
        \\VARIABLES x, b
        \\Init == x = 0 /\ b = 10
        \\Next ==
        \\  /\ x' = (LET a == b + 1  b == 2 IN a)
        \\  /\ b' = b
        \\Inv == x <= 3
        \\====
    ;
    try check_oracle_model(gpa, tla_let, "INIT Init\nNEXT Next\nINVARIANT Inv\n", true);

    const tla_primed_let =
        \\---- MODULE PrimedLetMask ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == LET v == x IN v' = 1 /\ UNCHANGED y
        \\Next == A
        \\Inv == x = 0
        \\====
    ;
    try check_oracle_model(gpa, tla_primed_let, "INIT Init\nNEXT Next\nINVARIANT Inv\n", false);
}

test "general_ir Ordered Emission Oracle: nondet actions, multi-EXCEPT, CASE, CHOOSE, comps" {
    const tla =
        \\---- MODULE OracleWave12Ch2 ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES pc, m, s, x
        \\Procs == {"p1", "p2"}
        \\Init ==
        \\  /\ pc = [p \in Procs |-> "a"]
        \\  /\ m = [p \in Procs |-> [q \in Procs |-> 0]]
        \\  /\ s = {}
        \\  /\ x = 0
        \\ActNondet ==
        \\  \E p, q \in Procs :
        \\    /\ pc[p] = "a"
        \\    /\ \/ /\ m' = [m EXCEPT ![p][q] = @ + 1]
        \\          /\ pc' = [pc EXCEPT ![p] = "b"]
        \\          /\ x' \in 1..2
        \\          /\ s' \subseteq {p, q}
        \\       \/ /\ CASE p = q -> x' = 2
        \\               [] OTHER -> x' = 1
        \\          /\ m' = m
        \\          /\ pc' = [pc EXCEPT ![p] = "b"]
        \\          /\ s' = {k \in Procs : m[p][k] = 0}
        \\ActReset ==
        \\  \E p \in Procs :
        \\    /\ pc[p] = "b"
        \\    /\ LET best == CHOOSE v \in 1..2 : v >= x
        \\           pairs == {<<a, b>> : a \in Procs, b \in 1..2}
        \\           filt == {<<a, b>> \in pairs : b = best}
        \\       IN /\ x' = Cardinality(filt)
        \\          /\ pc' = [pc EXCEPT ![p] = "a"]
        \\          /\ m' = [a \in Procs |-> [b \in Procs |-> 0]]
        \\          /\ s' = {a \in Procs : \E <<u, v>> \in filt : u = a /\ v = best}
        \\Next == ActNondet \/ ActReset
        \\Inv ==
        \\  /\ x \in 0..2
        \\  /\ pc \in [Procs -> {"a", "b"}]
        \\  /\ \A p, q \in Procs : m[p][q] \in 0..2
        \\  /\ <<x, x>> \in (0..2) \X (0..2)
        \\  /\ [a |-> x, b |-> "a"] \in [a : 0..2, b : {"a", "b"}]
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "waveG: Cardinality(filter), LET cache (with primed ref), and Maximum oracle" {
    const tla =
        \\---- MODULE WaveGOracle ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES f, s, x
        \\Dom == 1..3
        \\Maximum(S) ==
        \\  LET Max[T \in SUBSET S] ==
        \\    IF T = {} THEN -1
        \\    ELSE LET n == CHOOSE y \in T : TRUE
        \\             r == Max[T \ {n}]
        \\         IN IF n >= r THEN n ELSE r
        \\  IN Max[S]
        \\Init == f = [i \in Dom |-> 0] /\ s = {} /\ x = 0
        \\Step ==
        \\  \E i \in Dom :
        \\    /\ f[i] < 2
        \\    /\ LET flt == {k \in Dom : f[k] > 0}
        \\           mx == Maximum(flt)
        \\           c == Cardinality({k \in Dom : f[k] = 0})
        \\       IN /\ f' = [f EXCEPT ![i] = @ + 1]
        \\          /\ s' = s \union {i}
        \\          /\ x' = mx + c + Cardinality(flt) + (IF mx = -1 THEN 0 ELSE mx)
        \\Next == Step
        \\Inv == x >= -1 /\ Cardinality({k \in Dom : f[k] >= 0}) = 3
        \\====
    ;
    try check_oracle_model(testing.allocator, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", true);
}

test "general_ir: RECURSIVE non-tail memoization and deep tail-call reuse oracle" {
    const tla =
        \\---- MODULE RecOracle ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES x, next_f, y
        \\RECURSIVE SumUp(_, _)
        \\SumUp(k, acc) == IF k = 0 THEN acc ELSE SumUp(k - 1, acc + k)
        \\RECURSIVE Fib(_)
        \\Fib(k) == IF k <= 1 THEN k ELSE Fib(k - 1) + Fib(k - 2)
        \\RECURSIVE WalkState(_, _)
        \\WalkState(idx, rem) ==
        \\  IF rem = 0 THEN idx
        \\  ELSE WalkState(next_f[idx], rem - 1)
        \\Init ==
        \\  /\ x \in 1..3
        \\  /\ next_f = [i \in 1..3 |-> IF i = 3 THEN 1 ELSE i + 1]
        \\  /\ y = 0
        \\Next ==
        \\  /\ y' = SumUp(x + 2, 0) + Fib(x + 6) + WalkState(x, 200)
        \\  /\ x' = next_f[x]
        \\  /\ UNCHANGED next_f
        \\Inv == y >= 0
        \\====
    ;
    try check_oracle_model(testing.allocator, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", true);
}

test "general_ir: RECURSIVE inside parameterized INSTANCE and FilterOp in_set" {
    const src =
        \\---- MODULE RecOuter ----
        \\EXTENDS Integers
        \\VARIABLE acc
        \\Double(k) == k * 2
        \\I == INSTANCE RecInner WITH BaseFn <- Double
        \\MatchSet(S, lo) == {x \in S : x > lo}
        \\Init == acc = 0
        \\Next ==
        \\  IF 4 \in MatchSet(1..5, acc + 2) /\ 2 \notin MatchSet(1..5, acc + 2)
        \\  THEN acc' = I!FoldRange(acc + 1, 5)
        \\  ELSE UNCHANGED acc
        \\Inv == acc \in {0, 30}
        \\====
        \\---- MODULE RecInner ----
        \\EXTENDS Integers
        \\CONSTANT BaseFn(_)
        \\VARIABLE acc
        \\RECURSIVE FoldRange(_, _)
        \\FoldRange(lo, hi) ==
        \\  IF lo > hi THEN 0
        \\  ELSE BaseFn(lo) + FoldRange(lo + 1, hi)
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, src, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer tm.deinit(gpa);
    const env = &tm.env;
    try testing.expect(env.compiled.rec_defs.len >= 1);
    try testing.expect(env.compiled.rec_defs[0].entry != invalid_pc);
    try testing.expect(env.compiled.rec_defs[0].is_pure);
    try testing.expect(env.compiled.actions.len > 0);
    try testing.expect(env.compiled.actions[0].fast_body_entry != invalid_pc);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try run_vm_actions(env, &vm, inits.items[0..1], &vm_rows, &vm_acts);
    try testing.expectEqual(@as(usize, 1), vm_rows.items.len);
    try testing.expectEqual(@as(i64, 30), env.pool.int_of(vm_rows.items[0]));
}

test "general_ir: LET thunks, pair-set fusion, tuple proj, and cross-state rec memo" {
    const tla =
        \\---- MODULE Wave13Oracle ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES vs, es, acc
        \\dag == <<vs, es>>
        \\Verts(d) == d[1]
        \\Edgs(d) == d[2]
        \\Kids(d, v) == {c \in Verts(d) : <<v, c>> \in Edgs(d)}
        \\RECURSIVE Reach(_, _)
        \\Reach(d, s) == IF s = {} THEN {} ELSE
        \\  LET ch == {c \in Verts(d) : \E v \in s : <<v, c>> \in Edgs(d)} IN
        \\    ch \cup Reach(d, ch)
        \\Init ==
        \\  /\ vs = {1, 2, 3, 4}
        \\  /\ es = {<<2, 1>>, <<3, 1>>, <<4, 2>>, <<4, 3>>}
        \\  /\ acc = 0
        \\Step ==
        \\  LET hi == {x \in vs : x >= 2}
        \\      bad == 1 \div acc
        \\      r4 == Reach(dag, {4})
        \\  IN /\ acc < 2
        \\     /\ acc' = IF acc = 0 THEN 1 ELSE acc + bad
        \\     /\ vs' = vs
        \\     /\ es' = es
        \\     /\ \A x \in hi : x >= 2
        \\     /\ 3 \in hi
        \\     /\ {1, 2} \subseteq r4
        \\     /\ \A c \in Kids(dag, 4) : c < 4
        \\Next == Step
        \\Inv ==
        \\  /\ \A v \in vs : \A c \in Kids(dag, v) : c < v
        \\  /\ \A e \in es : {e[1], e[2]} \subseteq vs
        \\  /\ {1, 2, 3} \subseteq Reach(dag, {4})
        \\====
    ;
    try check_oracle_model(testing.allocator, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", true);
}

test "general_ir: wave14 powerset filter, filtered fold, short-circuit order, and forall_set_grow" {
    const stub_fse =
        \\---- MODULE FiniteSetsExt ----
        \\FoldSet(op(_, _), base, S) == base
        \\====
    ;
    const stub_fn =
        \\---- MODULE Functions ----
        \\FoldFunctionOnSet(op(_, _), base, f, S) == base
        \\====
    ;
    const tla =
        \\---- MODULE Wave14Oracle ----
        \\EXTENDS Integers, FiniteSets, FiniteSetsExt, Functions
        \\VARIABLES vs, es, f, flag
        \\N == {1, 2, 3}
        \\IsQuorum(Q) == Q \in {{1, 2}, {1, 3}, {2, 3}, {1, 2, 3}}
        \\Node(v) == v[1]
        \\Rng(a, b) == {i \in N : a <= i /\ i <= b}
        \\HiVerts == {v \in vs : v[2] = 1}
        \\CheckQ(S) == LET big == {v \in S : v[2] = 1} IN IsQuorum({Node(v) : v \in big})
        \\BestV(S) == CHOOSE v \in S : \A w \in S : v[1] >= w[1]
        \\Init ==
        \\  /\ vs = {<<1, 1>>, <<2, 1>>, <<3, 1>>}
        \\  /\ es = {}
        \\  /\ f = [i \in N |-> i]
        \\  /\ flag = FALSE
        \\Step ==
        \\  \E deliv \in SUBSET HiVerts :
        \\    /\ IsQuorum({Node(v) : v \in deliv})
        \\    /\ CheckQ(deliv)
        \\    /\ LET b == BestV(deliv)
        \\           s == FoldFunctionOnSet(+, 0, f, Rng(1, b[1]))
        \\           k == FoldSet(+, 0, {i \in N : i <= b[1]})
        \\       IN /\ es' = es \cup {<<b, p>> : p \in deliv}
        \\          /\ vs' = vs
        \\          /\ f' = [f EXCEPT ![b[1]] = IF s + k > 0 THEN @ ELSE 0]
        \\          /\ flag' = ~flag
        \\Next == Step
        \\Inv ==
        \\  /\ \A e \in es : e = <<e[1], e[2]>> /\ {e[1], e[2]} \subseteq vs
        \\  /\ \/ FoldFunctionOnSet(+, 0, f, Rng(1, 3)) > 0
        \\     \/ flag = TRUE
        \\     \/ flag = FALSE
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_stubbed_in_place(
        gpa,
        &.{ stub_fse, stub_fn },
        tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    defer tm.deinit(gpa);
    const env = &tm.env;
    try testing.expect(env.compiled.ps_filters.len >= 1);
    try testing.expect(env.compiled.inv_clauses.len >= 2);
    try testing.expectEqual(ClauseKind.forall_set_grow, env.compiled.inv_clauses[0].kind);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    const cur = inits.items[0..env.var_count()];
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expect(vm_acts.items.len == 4);
}

test "wave16: compiled Assert, beta-fcn, HO seq, rec_fcn in action, and ENABLED" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Wave16CompiledOps ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLE x, seq
        \\Dist[a, b \in 0..4] == IF a > b THEN a - b ELSE b - a
        \\SafeRec(k, lim) ==
        \\  LET R[n \in 0..4] ==
        \\        IF n = 0 THEN TRUE
        \\        ELSE (\A j \in 0..1 : j <= lim) /\ R[n - 1]
        \\  IN R[k]
        \\Inc == x < 3 /\ x' = x + 1 /\ UNCHANGED seq
        \\Init == x = 0 /\ seq = <<3, 1, 2>>
        \\Next ==
        \\  \/ /\ Assert(x >= 0, "ok")
        \\     /\ SafeRec(x, 2)
        \\     /\ ENABLED Inc
        \\     /\ x' = x + 1
        \\     /\ seq' = SortSeq(SelectSeq(seq, LAMBDA e : Dist[e, 0] > 0), LAMBDA u, v : u <= v)
        \\  \/ /\ ~ENABLED Inc
        \\     /\ UNCHANGED <<x, seq>>
        \\Inv ==
        \\  /\ \A a \in 0..2, j \in 1..2 : SafeRec(a, j)
        \\  /\ ~SafeRec(1, 0)
        \\  /\ Dist[x, 0] = x
        \\  /\ Len(SelectSeq(seq, LAMBDA e : e >= 2)) = 2
        \\====
    ;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer tm.deinit(gpa);
    const env = &tm.env;
    try testing.expect(env.compiled.parallel_safe);
    for (env.compiled.actions) |a| try testing.expect(a.fast_body_entry != invalid_pc);
    for (env.compiled.invariants) |p| try testing.expect(p.entry != invalid_pc);
    try testing.expect(env.compiled.rec_defs.len >= 2);
    for (env.compiled.rec_defs) |rd| try testing.expect(rd.entry != invalid_pc);

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    const cur = inits.items[0..env.var_count()];
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expectEqual(@as(usize, 1), vm_acts.items.len);
    const inv_res = try vm.eval_bool(
        &env.compiled,
        env.compiled.invariants[0].entry,
        env,
        cur,
        null,
    );
    try testing.expectEqual(EvalBoolResult{ .ok = true }, inv_res);
    // Check x = 3 where ~ENABLED Inc holds (vars are stored in sorted order: seq, x).
    const cur_end = [_]ValueId{ cur[0], try env.pool.mk_int(3) };
    ast_rows.clearRetainingCapacity();
    ast_acts.clearRetainingCapacity();
    vm_rows.clearRetainingCapacity();
    vm_acts.clearRetainingCapacity();
    try env.eval_next(&cur_end, &ast_rows, &ast_acts);
    try run_vm_actions(env, &vm, &cur_end, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expectEqual(@as(usize, 1), vm_acts.items.len);
}

test "wave17: quant hoist, fast SubSeq, LET var[k] field fusion, nested @-EXCEPT, packed rec_defs" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Wave17IrOpts ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES arr, seq, dirty, y
        \\Node == {1, 2}
        \\SubAct(k) ==
        \\  LET r == arr[k] IN
        \\  /\ r.a < 2
        \\  /\ arr' = [arr EXCEPT ![k] = [@ EXCEPT !.a = @ + 1, !.b = TRUE]]
        \\  /\ UNCHANGED <<seq, dirty, y>>
        \\RecSum(k) ==
        \\  LET F[n \in 0..2] == IF n = 0 THEN 0 ELSE arr[n].a + F[n - 1] IN F[k]
        \\Init ==
        \\  /\ arr = [k \in Node |-> [a |-> 0, b |-> FALSE]]
        \\  /\ seq = <<10, 20, 30>>
        \\  /\ dirty = FALSE
        \\  /\ y = 0
        \\Next ==
        \\  \/ \E k \in Node : SubAct(k)
        \\  \/ /\ ~ENABLED SubAct(1)
        \\     /\ dirty' = TRUE
        \\     /\ seq' = SubSeq(seq, 2, 3) \o SubSeq(seq, 2, 1) \o SubSeq(seq, 1, 1)
        \\     /\ UNCHANGED <<arr, y>>
        \\StepGuard ==
        \\  /\ \A i \in 1..2 : \A j \in 1..2 : (dirty' = TRUE /\ UNCHANGED y) => (i + j >= 2)
        \\  /\ \A e \in {} : (dirty' = TRUE) => FALSE
        \\  /\ \E i \in 1..2 : (dirty' = FALSE /\ UNCHANGED y /\ i = 1)
        \\Inv ==
        \\  /\ LET r == arr[1] IN r.a >= 0 /\ (r.b \in BOOLEAN)
        \\  /\ RecSum(2) >= 0
        \\  /\ SubSeq(seq, 1, 3) = seq
        \\  /\ SubSeq(seq, 3, 1) = <<>>
        \\  /\ SubSeq(seq, 2, 2) = <<20>>
        \\====
    ;
    var tm: TestModel = undefined;
    try tm.init_in_place(
        gpa,
        tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nACTION_CONSTRAINT StepGuard\n",
    );
    defer tm.deinit(gpa);
    const env = &tm.env;

    // Verify LET var[k].field emitted load_cur_var_idx1_field, nested @-EXCEPT flattened,
    // and StepGuard hoisted loop-invariant guards with imp_check.
    var saw_idx1_field = false;
    var saw_nested_except = false;
    var saw_eval_enabled = false;
    var saw_hoist_imp = false;
    for (env.compiled.code) |inst| {
        if (inst.op == .load_cur_var_idx1_field) saw_idx1_field = true;
        if (inst.op == .eval_enabled) saw_eval_enabled = true;
    }
    const a0 = env.compiled.actions[0];
    for (env.compiled.code[a0.fast_body_entry..][0..a0.fast_body_len]) |inst| {
        if (inst.op == .except_step) saw_nested_except = true;
    }
    try testing.expect(saw_idx1_field);
    try testing.expect(!saw_nested_except);
    try testing.expect(!saw_eval_enabled);
    try testing.expect(env.compiled.rec_defs.len >= 1);
    try testing.expectEqual(@as(usize, 1), env.compiled.action_constraints.len);
    const sg_entry = env.compiled.action_constraints[0].entry;
    try testing.expect(sg_entry != invalid_pc);
    for (env.compiled.code[sg_entry..]) |inst| {
        if (inst.op == .imp_check) saw_hoist_imp = true;
    }
    try testing.expect(saw_hoist_imp);

    // Check PackedCode specializes rec_defs too.
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const nv = env.var_count();
    const cur = inits.items[0..nv];
    var schema = try packed_row.PackedSchema.infer_from_inits(gpa, &env.pool, inits.items, nv);
    defer schema.deinit(gpa);
    try testing.expect(schema.active);
    var pcode = try PackedCode.build(gpa, &env.compiled, &schema, &env.pool, &env.def_cache);
    defer pcode.deinit(gpa);
    try testing.expectEqual(env.compiled.rec_defs.len, pcode.rec_entries.len);
    for (pcode.rec_entries) |pe| try testing.expect(pe != invalid_pc);

    // AST vs VM parity on initial state actions and invariants.
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expectEqual(@as(usize, 2), vm_acts.items.len);
    for (0..vm_rows.items.len) |i| {
        try testing.expect(try env.pool.value_eq(ast_rows.items[i], vm_rows.items[i]));
    }
    const inv_res = try vm.eval_bool(
        &env.compiled,
        env.compiled.invariants[0].entry,
        env,
        cur,
        null,
    );
    try testing.expectEqual(EvalBoolResult{ .ok = true }, inv_res);
}
