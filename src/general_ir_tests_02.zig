//! Extracted `general_ir` unit tests (part 2 of 4).

const std = @import("std");
const testing = std.testing;
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");
const test_support = @import("test_support.zig");
const general_ir = @import("general_ir.zig");
const th = @import("general_ir_tests_common.zig");

const ValueId = value.ValueId;
const TestModel = test_support.TestModel;
const LiveAtomSpec = general_ir.LiveAtomSpec;
const LiveCompiled = general_ir.LiveCompiled;
const EvalBoolResult = general_ir.EvalBoolResult;
const PackedExecCtx = general_ir.PackedExecCtx;
const VmExec = general_ir.VmExec;
const run_vm_actions = th.run_vm_actions;
const load_init_rows = th.load_init_rows;
const check_oracle_model = th.check_oracle_model;
const check_jit_vs_interp_model = th.check_jit_vs_interp_model;
const check_jit_vs_interp_packed = th.check_jit_vs_interp_packed;
const TestLeafCtx = th.TestLeafCtx;
const pack_test_row = th.pack_test_row;

test "wave18: fused primed-var indexing, assign_rhs IF/LET, and lazy cup const fold oracle" {
    const tla =
        \\---- MODULE Wave18PrimedFused ----
        \\EXTENDS Integers
        \\VARIABLES node, msgs, flag
        \\Nodes == {"a", "b"}
        \\Msgs == [t : {"P"}, n : Nodes, v : 0..2] \cup [t : {"Q"}, v : 0..2]
        \\Init ==
        \\  /\ node = [n \in Nodes |-> [x |-> 0, y |-> 0]]
        \\  /\ msgs = {}
        \\  /\ flag = FALSE
        \\Score == node["a"].x + node["b"].x
        \\Step(n) ==
        \\  /\ node[n].x < 2
        \\  /\ node' = [node EXCEPT ![n].x = @ + 1, ![n].y = @ + 1]
        \\  /\ msgs' = IF node'[n].x = 1
        \\             THEN msgs \cup {[t |-> "P", n |-> n, v |-> node'[n].y]}
        \\             ELSE LET q == [t |-> "Q", v |-> Score'] IN msgs \cup {q}
        \\  /\ flag' = (node'[n].x = node'[n].y)
        \\Drop ==
        \\  /\ msgs # {}
        \\  /\ \E m \in msgs : msgs' = msgs \ {m}
        \\  /\ UNCHANGED <<node, flag>>
        \\Next == (\E n \in Nodes : Step(n)) \/ Drop
        \\TypeOK ==
        \\  /\ \A n \in Nodes : node[n] \in [x : 0..2, y : 0..2]
        \\  /\ \A m \in msgs : m \in Msgs
        \\  /\ flag \in BOOLEAN
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "wave19: fused in_domain, zero-alloc DOMAIN loops, pair lookup, and call0 cache parity" {
    const tla =
        \\---- MODULE Wave19DomainPair ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES seq, fcn, rec, grid
        \\Nodes == {"a", "b"}
        \\CallSet == [k : 1..2, d : {"Up", "Down"}]
        \\CheckCall[c \in CallSet] == c.k >= 1
        \\TotalSeq == IF Len(seq) = 0 THEN 0 ELSE seq[1] + Len(seq)
        \\Init ==
        \\  /\ seq = <<1>>
        \\  /\ fcn = [n \in Nodes |-> 0]
        \\  /\ rec = [a |-> 1, b |-> 2]
        \\  /\ grid = [x, y \in Nodes |-> TRUE]
        \\ActSeq ==
        \\  /\ Len(seq) < 3
        \\  /\ \E i \in DOMAIN seq :
        \\       /\ i \in DOMAIN seq
        \\       /\ 9 \notin DOMAIN seq
        \\       /\ seq' = Append(seq, seq[i] + 1)
        \\       /\ UNCHANGED <<fcn, rec, grid>>
        \\ActGrid ==
        \\  /\ \E x \in DOMAIN fcn : \E y \in DOMAIN rec :
        \\       /\ x \in DOMAIN fcn /\ "z" \notin DOMAIN fcn
        \\       /\ y \in DOMAIN rec /\ "z" \notin DOMAIN rec
        \\       /\ grid[x, x] = TRUE
        \\       /\ grid' = [grid EXCEPT ![x, x] = ~@]
        \\       /\ fcn' = [k \in DOMAIN fcn |-> IF k = x THEN fcn[k] + 1 ELSE fcn[k]]
        \\       /\ UNCHANGED <<seq, rec>>
        \\Next == ActSeq \/ ActGrid
        \\Inv ==
        \\  /\ CheckCall[[k |-> 1, d |-> "Up"]]
        \\  /\ (\A i \in DOMAIN seq : seq[i] >= 1)
        \\  /\ (\A x \in DOMAIN fcn, y \in DOMAIN rec : fcn[x] >= 0 /\ rec[y] >= 1)
        \\  /\ (\E k \in DOMAIN rec : rec[k] = 2)
        \\  /\ (CHOOSE k \in DOMAIN fcn : k = "a") = "a"
        \\  /\ {i \in DOMAIN seq : seq[i] > 0} = 1..Len(seq)
        \\  /\ TotalSeq = TotalSeq
        \\  /\ grid["a", "b"] = TRUE
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "wave19: in_domain preserves TLC EvalFailed on non-function and incomparable key" {
    const gpa = testing.allocator;
    const cases = [_][]const u8{
        "---- MODULE BadDom1 ----\nVARIABLE x\nInit == x = 1\nNext == x' = x\n" ++
            "Inv == 1 \\in DOMAIN [a |-> 1]\n====",
        "---- MODULE BadDom2 ----\nVARIABLE x\nInit == x = 1\nNext == x' = x\n" ++
            "Inv == 1 \\in DOMAIN x\n====",
        "---- MODULE BadDom3 ----\nVARIABLE x\nInit == x = 1\nNext == x' = x\n" ++
            "Inv == \\E k \\in DOMAIN x : TRUE\n====",
    };
    for (cases) |tla| {
        var tm: TestModel = undefined;
        try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
        defer tm.deinit(gpa);
        const env = &tm.env;
        var inits = try load_init_rows(gpa, env);
        defer inits.deinit(gpa);
        var vm: VmExec = .{};
        defer vm.deinit(gpa);
        const res = try vm.eval_bool(
            &env.compiled,
            env.compiled.invariants[0].entry,
            env,
            inits.items[0..env.var_count()],
            null,
        );
        try testing.expectEqual(EvalBoolResult.eval_failed, res);
    }
}

test "exp2: inline ENABLED, choose_extrema, field_proj, eq_record, fcn_self_update parity" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Exp2ZeroMat ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES ps, ts, done
        \\P == {"p1", "p2"}
        \\Max(S) == CHOOSE x \in S : \A y \in S : x >= y
        \\Min(S) == CHOOSE x \in S : \A y \in S : x <= y
        \\Wrap(s) == [elems |-> s]
        \\StepP(p) ==
        \\  LET st == ps[p] IN
        \\  /\ st.k < 2
        \\  /\ ps' = [q \in P |-> IF q = p THEN [ps[q] EXCEPT !.k = @ + 1] ELSE ps[q]]
        \\  /\ ts' = [ts EXCEPT ![p] = [v |-> st.k + 1, ok |-> TRUE]]
        \\  /\ UNCHANGED done
        \\Init ==
        \\  /\ ps = [p \in P |-> [k |-> 0]]
        \\  /\ ts = [p \in P |-> [v |-> 0, ok |-> FALSE]]
        \\  /\ done = FALSE
        \\Next ==
        \\  \/ \E p \in P : StepP(p)
        \\  \/ /\ ~ENABLED StepP("p1")
        \\     /\ done' = TRUE
        \\     /\ UNCHANGED <<ps, ts>>
        \\Inv ==
        \\  /\ Wrap(<<ts["p1"].v, 2>>).elems = <<ts["p1"].v, 2>>
        \\  /\ Wrap(<<ts["p1"].v, 2>>) = Wrap(<<0, 2>>)
        \\  /\ ts["p1"] = [v |-> ts["p1"].v, ok |-> ts["p1"].ok]
        \\  /\ Max({x \in 1..3 : x <= ts["p1"].v + 2}) = 2
        \\  /\ Min(DOMAIN <<ts["p1"].v, 20, 30>>) = 1
        \\  /\ Max(DOMAIN <<ts["p1"].v, 20, 30>>) = 3
        \\====
    ;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer tm.deinit(gpa);
    const env = &tm.env;
    var saw_ce = false;
    var saw_eqr = false;
    var saw_fsu = false;
    var saw_ev = false;
    for (env.compiled.code) |inst| {
        if (inst.op == .choose_init and (inst.flags & 0x40) != 0) saw_ce = true;
        if (inst.op == .eq and (inst.flags & 3) == 1) saw_eqr = true;
        if (inst.op == .except_var_begin and inst.flags == 1) saw_fsu = true;
        if (inst.op == .eval_enabled) saw_ev = true;
    }
    try testing.expect(saw_ce and saw_eqr and saw_fsu and !saw_ev);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const cur = inits.items[0..env.var_count()];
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

test "exp2 r3: zero-alloc set_filter empty cmp and singleton @@ parity" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Exp2R3 ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLES x, m
        \\F[k \in 1..3] == {i \in 1..3 : i = k /\ i <= x}
        \\Open == {i \in 1..3 : i > x}
        \\Init == x = 1 /\ m = (10 :> 1) @@ (20 :> 2)
        \\Next ==
        \\  \/ /\ x < 3
        \\     /\ Open /= {}
        \\     /\ F[x] /= {}
        \\     /\ {j \in DOMAIN m : j = 10} /= {}
        \\     /\ ({i \in 1..3 : i = x} \cup {i \in 1..3 : i > 10}) /= {}
        \\     /\ ({i \in 1..3 : i > 10} \cup {i \in 1..3 : i = x}) /= {}
        \\     /\ x' = x + 1
        \\     /\ m' = (m @@ ((10 + x) :> (x + 2))) @@ (20 :> (x + 5))
        \\  \/ /\ x = 3 /\ Open = {} /\ F[3] /= {}
        \\     /\ x' = x /\ m' = ((10 :> 9) @@ m)
        \\Inv ==
        \\  /\ (x < 3 => Open /= {})
        \\  /\ (x = 3 => Open = {})
        \\  /\ ({i \in 1..3 : i > 99} = {})
        \\  /\ (F[1] /= {})
        \\====
    ;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer tm.deinit(gpa);
    const env = &tm.env;
    var saw_build = false;
    var saw_quant = false;
    for (env.compiled.code) |inst| {
        if (inst.op == .build_begin) saw_build = true;
        if (inst.op == .quant_init) saw_quant = true;
    }
    try testing.expect(!saw_build and saw_quant);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const cur = inits.items[0..env.var_count()];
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

test "jit_x64 differential: arithmetic, eq/ne, quantifiers, EXCEPT, choice_disj, bitsets, rec_def" {
    const tla =
        \\---- MODULE JitDiff ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES pc, x, big, arr, rec, bag
        \\vars == <<pc, x, big, arr, rec, bag>>
        \\RECURSIVE Sum(_)
        \\Sum(n) == IF n <= 0 THEN 0 ELSE n + Sum(n - 1)
        \\Init ==
        \\  /\ pc = [p \in 1..2 |-> "a"]
        \\  /\ x = 0
        \\  /\ big = 1023
        \\  /\ arr = [p \in 1..2 |-> [v |-> 0, tag |-> "lo"]]
        \\  /\ rec = [a |-> 1, b |-> <<10, 20>>]
        \\  /\ bag = {1}
        \\ActA(p) ==
        \\  /\ pc[p] = "a"
        \\  /\ \/ /\ x < 3
        \\        /\ x' = x + 1
        \\        /\ big' = big + 3
        \\        /\ pc' = [pc EXCEPT ![p] = "b"]
        \\        /\ arr' = [arr EXCEPT ![p].v = @ + 1, ![p].tag = "hi"]
        \\        /\ bag' = bag \cup {p}
        \\        /\ UNCHANGED rec
        \\     \/ /\ x >= 1
        \\        /\ x' = x - 1
        \\        /\ big' = big - 2
        \\        /\ pc' = [pc EXCEPT ![p] = "a"]
        \\        /\ UNCHANGED <<arr, rec, bag>>
        \\ActB(p) ==
        \\  /\ pc[p] = "b"
        \\  /\ \E q \in 1..2 : arr[q].v >= 0 /\ (q \in bag \/ rec.b[1] = 10)
        \\  /\ pc' = [pc EXCEPT ![p] = "a"]
        \\  /\ rec' = [rec EXCEPT !.a = Sum(x) + 1]
        \\  /\ bag' = bag \ {p}
        \\  /\ UNCHANGED <<x, big, arr>>
        \\Next == \E p \in 1..2 : ActA(p) \/ ActB(p)
        \\Inv ==
        \\  /\ x >= 0 /\ x <= 4
        \\  /\ big >= 1000
        \\  /\ \A p \in 1..2 : arr[p].v >= 0 /\ (pc[p] \in {"a", "b"})
        \\  /\ \A k \in bag : k \in 1..2
        \\  /\ Cardinality(bag) <= 2 /\ Len(rec.b) = 2 /\ Head(rec.b) = 10
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "jit_x64 differential: type-mismatch EvalFailed parity and err_node" {
    const tla =
        \\---- MODULE JitErrDiff ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 1
        \\Next == x' = x
        \\BadEq == x = "oops"
        \\BadLt == "oops" < x
        \\BadBool == x /\ TRUE
        \\BadInStr == x \in {"a"}
        \\BadNotInStr == x \notin {"a"}
        \\BadBoolInInt == TRUE \in {1, 2}
        \\BadIntInTuple == x \in {<<1, 2>>}
        \\OkEmpty == x \notin {}
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\nINVARIANT BadEq\nINVARIANT BadLt\nINVARIANT BadBool\n" ++
        "INVARIANT BadInStr\nINVARIANT BadNotInStr\nINVARIANT BadBoolInInt\n" ++
        "INVARIANT BadIntInTuple\nINVARIANT OkEmpty\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
}

test "jit_x64 differential: packed multi-choice backtrack, except c=1 under cp>0, bitset choice" {
    const tla =
        \\---- MODULE JitR3Packed ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES pc, arr, bag, x
        \\Init ==
        \\  /\ pc = [p \in 1..3 |-> "init"]
        \\  /\ arr = [p \in 1..3 |-> [val |-> 0, mode |-> "idle"]]
        \\  /\ bag = {1, 2}
        \\  /\ x = 0
        \\Step1 ==
        \\  \E p \in 1..3 :
        \\    /\ pc[p] = "init"
        \\    /\ \E v \in 1..2 :
        \\        /\ arr' = [arr EXCEPT ![p].val = @ + v, ![p].mode = "busy"]
        \\        /\ pc' = [pc EXCEPT ![p] = "done"]
        \\        /\ x' = x + v
        \\        /\ UNCHANGED bag
        \\Step2 ==
        \\  \E p \in bag :
        \\    /\ pc' = [pc EXCEPT ![p] = "init"]
        \\    /\ bag' = bag \ {p}
        \\    /\ UNCHANGED <<arr, x>>
        \\Next == Step1 \/ Step2
        \\TypeOK ==
        \\  /\ \A p \in 1..3 : pc[p] \in {"init", "done"}
        \\  /\ \A p \in 1..3 : arr[p].val \in 0..5
        \\  /\ x \in 0..10
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "wave20 differential: jit_x64 vs interp on Exp2 flag-encoded ops and Exp3 guards" {
    const tla1 =
        \\---- MODULE Wave20ZeroMatJit ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES ps, ts, done
        \\P == {"p1", "p2"}
        \\Max(S) == CHOOSE x \in S : \A y \in S : x >= y
        \\Min(S) == CHOOSE x \in S : \A y \in S : x <= y
        \\Wrap(s) == [elems |-> s]
        \\StepP(p) ==
        \\  LET st == ps[p] IN
        \\  /\ st.k < 2
        \\  /\ ps' = [q \in P |-> IF q = p THEN [ps[q] EXCEPT !.k = @ + 1] ELSE ps[q]]
        \\  /\ ts' = [ts EXCEPT ![p] = [v |-> st.k + 1, ok |-> TRUE]]
        \\  /\ UNCHANGED done
        \\Init ==
        \\  /\ ps = [p \in P |-> [k |-> 0]]
        \\  /\ ts = [p \in P |-> [v |-> 0, ok |-> FALSE]]
        \\  /\ done = FALSE
        \\Next ==
        \\  \/ \E p \in P : StepP(p)
        \\  \/ /\ ~ENABLED StepP("p1")
        \\     /\ done' = TRUE
        \\     /\ UNCHANGED <<ps, ts>>
        \\Inv ==
        \\  /\ Wrap(<<ts["p1"].v, 2>>).elems = <<ts["p1"].v, 2>>
        \\  /\ Wrap(<<ts["p1"].v, 2>>) = Wrap(<<0, 2>>)
        \\  /\ ts["p1"] = [v |-> ts["p1"].v, ok |-> ts["p1"].ok]
        \\  /\ Max({x \in 1..3 : x <= ts["p1"].v + 2}) >= 2
        \\  /\ Min(DOMAIN <<ts["p1"].v, 20, 30>>) = 1
        \\  /\ Max(DOMAIN <<ts["p1"].v, 20, 30>>) = 3
        \\====
    ;
    const tla2 =
        \\---- MODULE Wave20EmptySetJit ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLES x, m
        \\F[k \in 1..3] == {i \in 1..3 : i = k /\ i <= x}
        \\Open == {i \in 1..3 : i > x}
        \\Init == x = 1 /\ m = (10 :> 1) @@ (20 :> 2)
        \\Next ==
        \\  \/ /\ x < 3
        \\     /\ Open /= {}
        \\     /\ F[x] /= {}
        \\     /\ {j \in DOMAIN m : j = 10} /= {}
        \\     /\ ({i \in 1..3 : i = x} \cup {i \in 1..3 : i > 10}) /= {}
        \\     /\ x' = x + 1
        \\     /\ m' = (m @@ ((10 + x) :> (x + 2))) @@ (20 :> (x + 5))
        \\  \/ /\ x = 3 /\ Open = {} /\ F[3] /= {}
        \\     /\ x' = x /\ m' = ((10 :> 9) @@ m)
        \\Inv ==
        \\  /\ (x < 3 => Open /= {})
        \\  /\ (x = 3 => Open = {})
        \\  /\ ({i \in 1..3 : i > 99} = {})
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla1, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla1, cfg);
    try check_jit_vs_interp_model(testing.allocator, tla2, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla2, cfg);
}

test "wave21 differential: jit_x64 vs interp on R1 inlined ops" {
    const tla =
        \\---- MODULE W21Diff ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES st, bag, log, bigrec, map2, dyn
        \\vars == <<st, bag, log, bigrec, map2, dyn>>
        \\S == {"a", "b", "c"}
        \\Init ==
        \\    /\ st = [s \in S |-> [x |-> 0, y |-> 1]]
        \\    /\ bag = {}
        \\    /\ log = [s \in S |-> <<[t |-> 1, v |-> 0]>>]
        \\    /\ bigrec = [f0 |-> 0, f1 |-> 1, f2 |-> 2, f3 |-> 3, f4 |-> 4,
        \\                 f5 |-> 5, f6 |-> 6, f7 |-> 7, f8 |-> 8, f9 |-> 9]
        \\    /\ map2 = [s \in S |-> [k \in 1..2 |-> [val |-> 0]]]
        \\    /\ dyn = <<1, 2>>
        \\Act1 ==
        \\    /\ \E s \in S :
        \\        /\ s \notin bag
        \\        /\ bag' = bag \cup {s}
        \\        /\ st' = [st EXCEPT ![s] = [x |-> st[s].x + 1, y |-> st[s].y]]
        \\        /\ log' = [log EXCEPT ![s] = Append(@, [t |-> 2, v |-> Len(@)])]
        \\        /\ bigrec' = [f0 |-> bigrec.f9, f1 |-> 1, f2 |-> 2, f3 |-> 3, f4 |-> 4,
        \\                      f5 |-> 5, f6 |-> 6, f7 |-> 7, f8 |-> 8, f9 |-> bigrec.f0 + 1]
        \\        /\ map2' = [map2 EXCEPT ![s][1].val = map2[s][1].val + 1]
        \\        /\ dyn' = [dyn EXCEPT ![1] = dyn[2] + 1]
        \\Act2 ==
        \\    /\ bag /= {}
        \\    /\ \E s \in bag :
        \\        /\ bag' = bag \ {s}
        \\        /\ UNCHANGED <<st, log, bigrec, map2, dyn>>
        \\Next == Act1 \/ Act2
        \\Inv ==
        \\    /\ \A s \in DOMAIN st : st[s].x >= 0
        \\    /\ \A s \in S : \A i \in DOMAIN log[s] : log[s][i].t >= 1
        \\    /\ (CHOOSE i \in 1..3 : i > 1) = 2
        \\    /\ (CHOOSE i \in DOMAIN dyn : dyn[i] >= 1) >= 1
        \\    /\ bigrec.f9 >= 0 /\ bigrec.f0 >= 0
        \\    /\ \A s \in S : map2[s][1].val >= 0
        \\    /\ ENABLED Act1 \/ ENABLED Act2
        \\    /\ \A s \in S : s \in bag => st[s].x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "wave21 differential: LiveCompiled JIT vs interp (packed, nxt_slots, enabled)" {
    const tla =
        \\---- MODULE W21Live ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES x, log
        \\Init == x = 0 /\ log = <<>>
        \\Step == x < 3 /\ x' = x + 1 /\ log' = Append(log, [v |-> x + 1])
        \\Next == Step
        \\StateP == x >= 0 /\ \A i \in DOMAIN log : log[i].v >= 0
        \\ActP == x' = x + 1 /\ Len(log') = Len(log) + 1 /\ log'[Len(log')].v = x'
        \\EnP == ENABLED <<Step>>_<<x, log>>
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\nINVARIANT StateP\nINVARIANT EnP\nACTION_CONSTRAINT ActP\n";
    var tm: TestModel = undefined;
    try tm.init_in_place(testing.allocator, tla, cfg);
    defer tm.deinit(testing.allocator);
    const env = &tm.env;
    var init_rows = try load_init_rows(testing.allocator, env);
    defer init_rows.deinit(testing.allocator);
    const n = env.var_count();
    const s0 = try testing.allocator.dupe(ValueId, init_rows.items[0..n]);
    defer testing.allocator.free(s0);
    for (s0) |*v| v.* = try env.pool.promote(v.*);
    var next_rows: std.ArrayList(ValueId) = .empty;
    defer next_rows.deinit(testing.allocator);
    var next_acts: std.ArrayList(u32) = .empty;
    defer next_acts.deinit(testing.allocator);
    try env.eval_next(s0, &next_rows, &next_acts);
    const s1 = try testing.allocator.dupe(ValueId, next_rows.items[0..n]);
    defer testing.allocator.free(s1);
    for (s1) |*v| v.* = try env.pool.promote(v.*);
    env.reset_scratch();

    const sp_p = env.invariants.items[0];
    const ep_p = env.invariants.items[1];
    const ap_p = env.action_constraints.items[0];
    const specs = [_]LiveAtomSpec{
        .{ .kind = .state_pred, .node = sp_p.node, .env = sp_p.env },
        .{ .kind = .action_pred, .node = ap_p.node, .env = ap_p.env },
        .{ .kind = .enabled, .node = ep_p.node, .env = ep_p.env },
    };
    var lc = try LiveCompiled.build(testing.allocator, env, &specs);
    defer lc.deinit(testing.allocator);
    var schema = try packed_row.PackedSchema.infer_from_inits_with_univs(
        testing.allocator,
        &env.pool,
        s0,
        n,
        &env.compiled.var_subset_univ,
    );
    defer schema.deinit(testing.allocator);
    try testing.expect(schema.active);
    try lc.ensure_jit(testing.allocator, &env.pool, &schema);
    var leaves: packed_row.PackedLeafPool = .empty;
    defer leaves.deinit(testing.allocator);
    var lctx: TestLeafCtx = .{ .leaves = &leaves, .gpa = testing.allocator };
    const interner = lctx.interner();
    const sl0 = try testing.allocator.alloc(packed_row.LeafId, schema.total_slots);
    defer testing.allocator.free(sl0);
    const sl1 = try testing.allocator.alloc(packed_row.LeafId, schema.total_slots);
    defer testing.allocator.free(sl1);
    try pack_test_row(&schema, interner, &env.pool, s0, sl0);
    try pack_test_row(&schema, interner, &env.pool, s1, sl1);
    var vm_jit: VmExec = .{ .disable_jit = false };
    defer vm_jit.deinit(testing.allocator);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(testing.allocator);
    var pctx: PackedExecCtx = .{
        .schema = &schema,
        .leaves = &leaves,
        .cur_slots = sl0,
        .nxt_slots = sl1,
        .live_jit = &lc.packed_jit,
    };
    for (0..2) |k| {
        const pj = try vm_jit.eval_bool_packed(&lc.model, lc.atoms[k].entry, env, &pctx);
        const pi = try vm_int.eval_bool_packed(&lc.model, lc.atoms[k].entry, env, &pctx);
        try testing.expectEqual(pi, pj);
        try testing.expectEqual(EvalBoolResult{ .ok = true }, pj);
    }
    const p2 = lc.atoms[2];
    const ej = try vm_jit.exec_enabled(
        &lc.model,
        p2.entry,
        env,
        s0,
        n,
        p2.changed_vars[0..p2.changed_len],
        p2.enabled_plain,
    );
    const ei = try vm_int.exec_enabled(
        &lc.model,
        p2.entry,
        env,
        s0,
        n,
        p2.changed_vars[0..p2.changed_len],
        p2.enabled_plain,
    );
    try testing.expectEqual(ei, ej);
    try testing.expectEqual(EvalBoolResult{ .ok = true }, ej);
}
