//! Extracted `general_ir` unit tests (part 3 of 4).

const std = @import("std");
const testing = std.testing;
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");
const test_support = @import("test_support.zig");
const general_ir = @import("general_ir.zig");
const th = @import("general_ir_tests_common.zig");

const ValueId = value.ValueId;
const TestModel = test_support.TestModel;
const PackedCode = general_ir.PackedCode;
const LiveAtomSpec = general_ir.LiveAtomSpec;
const LiveCompiled = general_ir.LiveCompiled;
const EvalBoolResult = general_ir.EvalBoolResult;
const PackedExecCtx = general_ir.PackedExecCtx;
const VmExec = general_ir.VmExec;
const invalid_pc = general_ir.invalid_pc;
const expect_bool = th.expect_bool;
const load_init_rows = th.load_init_rows;
const check_jit_vs_interp_model = th.check_jit_vs_interp_model;
const TestLeafCtx = th.TestLeafCtx;
const pack_test_row = th.pack_test_row;
const check_jit_vs_interp_packed = th.check_jit_vs_interp_packed;

test "wave21 differential: R2 2-reg TOS cache, peepholes P6/P7/P8, rec_memo fast path" {
    const tla =
        \\---- MODULE W21R2Diff ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES a, b, arr, rec, s, big
        \\S == {1, 2, 3}
        \\RECURSIVE Fib(_)
        \\Fib(n) == IF n <= 1 THEN n ELSE Fib(n - 1) + Fib(n - 2)
        \\SumPair(p, q) == Fib(p) + Fib(q)
        \\Init ==
        \\    /\ a = 0 /\ b = 1
        \\    /\ arr = [i \in S |-> i * 10]
        \\    /\ rec = [x |-> 0, y |-> 5, flag |-> FALSE]
        \\    /\ s = {}
        \\    /\ big = 1020
        \\Step ==
        \\    /\ ~(a >= 3)
        \\    /\ a < 4 /\ b <= 10
        \\    /\ a' = a + 1
        \\    /\ b' = (a + b) + (arr[1] - 9)
        \\    /\ arr' = [arr EXCEPT ![1] = @ + 1, ![2] = SumPair(2, 3)]
        \\    /\ rec' = [x |-> rec.x + 1, y |-> -rec.y, flag |-> ~rec.flag]
        \\    /\ s' = IF a \in s THEN s ELSE s \cup {a}
        \\    /\ big' = big + 10
        \\Next == Step
        \\Inv ==
        \\    /\ ~(a < 0)
        \\    /\ (a + b + 1) >= 1
        \\    /\ (99 \notin s) /\ (99 \notin {})
        \\    /\ (TRUE \notin {}) /\ (1 \in S) /\ ~(4 \in S)
        \\    /\ (big > 1000) /\ (big + 20 > 1025)
        \\    /\ (rec.flag \/ ~rec.flag)
        \\    /\ (rec.flag <=> rec.flag)
        \\    /\ SumPair(3, 4) = 5 /\ SumPair(3, 4) = Fib(3) + Fib(4)
        \\    /\ (IF rec.x = 0 THEN a + 1 ELSE a + 2) >= 1
        \\    /\ arr[1] >= 10 /\ Len(<<a, b>>) = 2 /\ Head(<<a, b>>) = a
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "wave21 r3 shared_curr rec_field/apply1/builtins and singleton op cache" {
    const tla =
        \\---- MODULE W21R3 ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES nodes, active
        \\Init ==
        \\  /\ nodes = [i \in {1, 2} |-> [term |-> 0, log |-> <<1>>]]
        \\  /\ active = {}
        \\Next ==
        \\  \E i \in {1, 2} :
        \\    \/ /\ Len(nodes[i].log) < 3
        \\       /\ nodes' = [nodes EXCEPT ![i].term = nodes[i].term + 1,
        \\                                 ![i].log = Append(nodes[i].log, Head(nodes[i].log) + 1)]
        \\       /\ active' = active \cup {i}
        \\    \/ /\ i \in active
        \\       /\ nodes' = [nodes EXCEPT ![i].term = nodes[i].term]
        \\       /\ active' = active \ {i}
        \\Inv == \A i \in {1, 2} :
        \\  /\ nodes[i].term <= 4
        \\  /\ Len(nodes[i].log) <= 3
        \\  /\ Cardinality(active) <= 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "wave22 differential: jit_x64 bitset, rec-bitset, depth-3 EXCEPT, scratch loops" {
    const tla =
        \\---- MODULE W22JitDiff ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES msgs, st, tok, vs, es
        \\Msgs == [t : {"a", "b"}, k : 1..20]
        \\Init ==
        \\  /\ msgs = {[t |-> "a", k |-> 1], [t |-> "b", k |-> 18]}
        \\  /\ st = [i \in {1, 2} |-> [j \in {1, 2} |-> [bal |-> 0, val |-> 0]]]
        \\  /\ tok = [pos |-> 1, q |-> 0]
        \\  /\ vs = {<<>>, <<1, 1>>, <<2, 1>>}
        \\  /\ es = {<<<<1, 1>>, <<>>>>, <<<<2, 1>>, <<>>>>}
        \\Send ==
        \\  \E m \in msgs :
        \\    \/ /\ m.t = "a"
        \\       /\ [t |-> "b", k |-> m.k] \notin msgs
        \\       /\ msgs' = msgs \cup {[t |-> "b", k |-> m.k]}
        \\       /\ st' = [st EXCEPT ![1][1].bal = m.k, ![1][1].val = m.k + 1]
        \\       /\ tok' = [pos |-> 2, q |-> 0]
        \\       /\ UNCHANGED <<vs, es>>
        \\    \/ /\ m.t = "b"
        \\       /\ LET filt == {v \in vs : v /= <<>> /\ v[2] = 1}
        \\          IN  \E v \in filt :
        \\                /\ <<v, <<>>>> \in es
        \\                /\ <<3, 2>> \notin vs
        \\                /\ vs' = vs \cup {<<3, 2>>}
        \\                /\ es' = es \cup {<<<<3, 2>>, v>>}
        \\                /\ UNCHANGED <<msgs, st, tok>>
        \\Next == Send
        \\Inv ==
        \\  /\ msgs \in SUBSET Msgs
        \\  /\ \E m \in msgs : m.k >= 18
        \\  /\ \A v \in vs \ {<<>>} :
        \\       \A c \in {c \in vs : <<v, c>> \in es} : (c = <<>> \/ c[2] = 1)
        \\  /\ tok.pos \in {1, 2}
        \\  /\ ({x \in vs : x /= <<>>} /= {})
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "wave22 differential: jit_x64 packed ENABLED matches interp" {
    const tla =
        \\---- MODULE W22PackedEnabled ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\vars == <<x, y>>
        \\Init == x = 0 /\ y = 0
        \\Inc == x < 1 /\ x' = x + 1 /\ y' = y
        \\Stut == x = 1 /\ x' = x /\ y' = y
        \\Next == Inc \/ Stut
        \\EnInc == ENABLED <<Inc>>_vars
        \\EnStutV == ENABLED <<Stut>>_vars
        \\EnStutP == ENABLED Stut
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT EnInc\nINVARIANT EnStutV\nINVARIANT EnStutP\n";
    var tm: TestModel = undefined;
    try tm.init_in_place(testing.allocator, tla, cfg);
    defer tm.deinit(testing.allocator);
    const env = &tm.env;
    const inv = env.invariants.items;
    const specs = [_]LiveAtomSpec{
        .{ .kind = .enabled, .node = inv[0].node, .env = inv[0].env },
        .{ .kind = .enabled, .node = inv[1].node, .env = inv[1].env },
        .{ .kind = .enabled, .node = inv[2].node, .env = inv[2].env },
    };
    var lc = try LiveCompiled.build(testing.allocator, env, &specs);
    defer lc.deinit(testing.allocator);
    const n0 = try env.pool.promote(try env.pool.mk_int(0));
    const n1 = try env.pool.promote(try env.pool.mk_int(1));
    const s0 = &[_]ValueId{ n0, n0 };
    const s1 = &[_]ValueId{ n1, n0 };
    var schema = try packed_row.PackedSchema.infer_from_inits(testing.allocator, &env.pool, s0, 2);
    defer schema.deinit(testing.allocator);
    try lc.ensure_jit(testing.allocator, &env.pool, &schema);
    var leaves: packed_row.PackedLeafPool = .empty;
    defer leaves.deinit(testing.allocator);
    var lctx: TestLeafCtx = .{ .leaves = &leaves, .gpa = testing.allocator };
    const interner = lctx.interner();
    var sl0: [2]packed_row.LeafId = undefined;
    var sl1: [2]packed_row.LeafId = undefined;
    try pack_test_row(&schema, interner, &env.pool, s0, &sl0);
    try pack_test_row(&schema, interner, &env.pool, s1, &sl1);
    var vm_jit: VmExec = .{ .disable_jit = false };
    defer vm_jit.deinit(testing.allocator);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(testing.allocator);
    const states = [_][]const packed_row.LeafId{ &sl0, &sl1 };
    const expected = [_][3]bool{ .{ true, false, false }, .{ false, false, true } };
    for (states, 0..) |sl, si| {
        var pctx: PackedExecCtx = .{
            .schema = &schema,
            .leaves = &leaves,
            .cur_slots = sl,
            .interner = interner,
            .live_jit = &lc.packed_jit,
        };
        for (0..3) |ai| {
            const p = lc.atoms[ai];
            const rj = try vm_jit.exec_enabled_packed(
                &lc.model,
                p.entry,
                env,
                &pctx,
                2,
                p.changed_vars[0..p.changed_len],
                p.enabled_plain,
            );
            const ri = try vm_int.exec_enabled_packed(
                &lc.model,
                p.entry,
                env,
                &pctx,
                2,
                p.changed_vars[0..p.changed_len],
                p.enabled_plain,
            );
            try testing.expectEqual(ri, rj);
            try testing.expectEqual(EvalBoolResult{ .ok = expected[si][ai] }, rj);
        }
    }
}

test "wave30: user-op and lambda FoldFunction/FoldFunctionOnSet/FoldSet match AST oracle" {
    const stub_fse =
        \\---- MODULE FiniteSetsExt ----
        \\FoldSet(op(_, _), base, S) == base
        \\====
    ;
    const stub_fn =
        \\---- MODULE Functions ----
        \\FoldFunction(op(_, _), base, f) == base
        \\FoldFunctionOnSet(op(_, _), base, f, S) == base
        \\====
    ;
    const tla =
        \\---- MODULE Wave30HoFold ----
        \\EXTENDS Integers, Sequences, Functions, FiniteSetsExt
        \\VARIABLES f, s
        \\Combine(x, acc) == [sum |-> acc.sum + x.v, cnt |-> acc.cnt + 1]
        \\NonComm(x, acc) == acc * 10 + x
        \\Zero == [sum |-> 0, cnt |-> 0]
        \\Init ==
        \\  /\ f = [k \in {1, 2} |-> [v |-> k]]
        \\  /\ s = {1, 2}
        \\Next ==
        \\  /\ f' = [f EXCEPT ![1] = [v |-> (@.v % 3) + 1]]
        \\  /\ s' = s
        \\Inv ==
        \\  /\ LET r == FoldFunction(Combine, Zero, f)
        \\     IN r.sum >= 3 /\ r.cnt = 2
        \\  /\ FoldFunctionOnSet(NonComm, 0, [k \in {1, 2, 3} |-> k], s) = 12
        \\  /\ FoldSet(LAMBDA x, acc : acc + x * x, 0, s) = 5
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
    try testing.expect(env.compiled.invariants[0].entry != invalid_pc);
    try testing.expect(env.compiled.invariants[0].masks_closed);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const n = env.var_count();
    const row0 = inits.items[0..n];
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    const vr = try vm.eval_bool(&env.compiled, env.compiled.invariants[0].entry, env, row0, null);
    const ar = try env.eval_pred(env.invariants.items[0], row0, null);
    try testing.expectEqual(EvalBoolResult{ .ok = ar }, vr);
    try testing.expect(ar);
}

test "wave30: primed rec_fcn and CONSTANT operator override match AST oracle" {
    const tla =
        \\---- MODULE PrimedRecConst ----
        \\EXTENDS Naturals
        \\CONSTANT Send(_, _)
        \\VARIABLE x
        \\MCSend(d, newX) == newX = d
        \\RecVal == LET f[i \in 0..x] == IF i = 0 THEN 0 ELSE f[i - 1] + i IN f[x]
        \\Init == x = 1
        \\Next == Send((x % 3) + 1, x')
        \\Imp == RecVal' >= 1
        \\Prop == [][Imp]_x
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_in_place(
        gpa,
        tla,
        "CONSTANT Send <- MCSend\nINIT Init\nNEXT Next\nPROPERTY Prop\n",
    );
    defer tm.deinit(gpa);
    const env = &tm.env;
    try testing.expect(env.compiled.actions[0].fast_body_entry != invalid_pc);
    try testing.expect(env.compiled.implied_actions[0].entry != invalid_pc);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const n = env.var_count();
    const row0 = inits.items[0..n];
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    const a_ent = env.compiled.actions[0].fast_body_entry;
    _ = try vm.exec_action(&env.compiled, a_ent, env, row0, n, &succs, &acts, 0);
    try testing.expectEqual(@as(usize, n), succs.items.len);
    const vr = try vm.eval_bool(
        &env.compiled,
        env.compiled.implied_actions[0].entry,
        env,
        row0,
        succs.items[0..n],
    );
    const ar = try env.eval_pred(env.implied_actions.items[0], row0, succs.items[0..n]);
    try testing.expectEqual(EvalBoolResult{ .ok = ar }, vr);
    try testing.expect(ar);
}

test "wave30: UNCHANGED plain-var split, 0-arg fcn_def memo, and primed call_def JIT parity" {
    const tla =
        \\---- MODULE UnchMemoJit ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c
        \\vars == <<a, b, c>>
        \\Derived == [i \in {1, 2} |-> IF i = 1 THEN a + 1 ELSE a * 2]
        \\Tok == LET x == CHOOSE v \in {1, 2, 3} : \E y \in {1, 2, 3} : y = v /\ y = a
        \\       IN [pos |-> x, val |-> x + 10]
        \\Init == a = 1 /\ b = 0 /\ c = 0
        \\Next ==
        \\  \/ (a' = (a % 3) + 1 /\ UNCHANGED <<b, c>>)
        \\  \/ (b' = (b + 1) % 2 /\ UNCHANGED <<a, c>>)
        \\Imp ==
        \\  \/ (Tok.pos = a /\ Tok'.pos = a' /\ Derived'[1] = a' + 1 /\ UNCHANGED <<b, c>>)
        \\  \/ (b' # b /\ UNCHANGED <<a, c, Derived, Tok>>)
        \\  \/ UNCHANGED <<vars, Derived, Tok>>
        \\Prop == [][Imp]_vars
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nPROPERTY Prop\n");
    defer tm.deinit(gpa);
    const env = &tm.env;
    const imp = env.compiled.implied_actions[0];
    try testing.expect(imp.entry != invalid_pc);
    try testing.expect(env.compiled.rec_defs.len >= 2);
    var has_eq_var = false;
    for (env.compiled.code[imp.entry..][0..imp.code_len]) |inst| {
        if (inst.op == .eq_cur_nxt_var) has_eq_var = true;
    }
    try testing.expect(has_eq_var);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const n = env.var_count();
    const row0 = inits.items[0..n];
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    try env.eval_next(row0, &succs, &acts);
    // Run twice to exercise both cold rec_memo miss and warm jit_try_call_memo_primed hit.
    for (0..2) |_| {
        var k: usize = 0;
        while (k < succs.items.len) : (k += n) {
            const nxt = succs.items[k .. k + n];
            const ar = try env.eval_pred(env.implied_actions.items[0], row0, nxt);
            const ir = try vm_int.eval_bool(&env.compiled, imp.entry, env, row0, nxt);
            const jr = try vm_jit.eval_bool(&env.compiled, imp.entry, env, row0, nxt);
            try testing.expectEqual(EvalBoolResult{ .ok = ar }, ir);
            try testing.expectEqual(EvalBoolResult{ .ok = ar }, jr);
            try testing.expect(ar);
        }
    }
}

test "wave30: LET INSTANCE with cfg operator override compiles parallel_safe and matches AST" {
    const base_mod =
        \\---- MODULE BaseCheck ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\CanStep(v) == v < 2
        \\Init == x = 0
        \\Next == CanStep(x) /\ x' = x + 1
        \\====
    ;
    const mc_mod =
        \\---- MODULE MCBaseCheck ----
        \\EXTENDS BaseCheck
        \\OverrideCanStep(v) ==
        \\  LET B == INSTANCE BaseCheck IN
        \\  \/ B!CanStep(v)
        \\  \/ v = 2
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_stubbed_in_place(
        gpa,
        &.{base_mod},
        mc_mod,
        "CONSTANT CanStep <- OverrideCanStep\nINIT Init\nNEXT Next\n",
    );
    defer tm.deinit(gpa);
    const env = &tm.env;
    try testing.expect(env.compiled.parallel_safe);
    try testing.expect(env.compiled.actions[0].fast_body_entry != invalid_pc);
    const v2 = try env.pool.promote(try env.pool.mk_int(2));
    const cur = [_]ValueId{v2};
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    try env.eval_next(&cur, &ast_rows, &ast_acts);
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    const ent = env.compiled.actions[0].fast_body_entry;
    _ = try vm.exec_action(&env.compiled, ent, env, &cur, 1, &vm_rows, &vm_acts, 0);
    try testing.expectEqual(@as(usize, 1), ast_rows.items.len);
    try testing.expectEqual(ast_rows.items.len, vm_rows.items.len);
    try testing.expect(try env.pool.value_eq(ast_rows.items[0], vm_rows.items[0]));
}

test "wave30: eq_nxt_var_except1 (direct, @+k, @-k, OOD key) matches interp and AST in JIT" {
    const tla =
        \\---- MODULE ExceptEqJit ----
        \\EXTENDS Naturals
        \\VARIABLES f, c
        \\Init == f = [i \in 0..2 |-> "w"] /\ c = [i \in 0..2 |-> 1]
        \\Next ==
        \\  \/ \E i \in 0..2 : f' = [f EXCEPT ![i] = "b"] /\ c' = [c EXCEPT ![i] = @ + 1]
        \\  \/ \E i \in 0..2 : f' = [f EXCEPT ![9] = "b"] /\ c' = [c EXCEPT ![i] = @ - 1]
        \\Derived == [i \in 0..2 |-> c[i]]
        \\Imp ==
        \\  \/ \E i \in 0..2 : f' = [f EXCEPT ![i] = "b"] /\ c' = [c EXCEPT ![i] = @ + 1]
        \\     /\ Derived' = [Derived EXCEPT ![i] = @ + 1]
        \\  \/ \E i \in 0..2 : f' = [f EXCEPT ![9] = "b"] /\ c' = [c EXCEPT ![i] = @ - 1]
        \\     /\ Derived' = [Derived EXCEPT ![i] = @ - 1]
        \\Prop == [][Imp]_<<f, c>>
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nPROPERTY Prop\n");
    defer tm.deinit(gpa);
    const env = &tm.env;
    const imp = env.compiled.implied_actions[0];
    try testing.expect(imp.entry != invalid_pc);
    var n_exc: u32 = 0;
    var n_fexc: u32 = 0;
    for (env.compiled.code[imp.entry..][0..imp.code_len]) |inst| {
        if (inst.op == .eq_nxt_var_except1) n_exc += 1;
        if (inst.op == .eq_fcn_except1) n_fexc += 1;
    }
    try testing.expectEqual(@as(u32, 4), n_exc);
    try testing.expectEqual(@as(u32, 2), n_fexc);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const n = env.var_count();
    const row0 = inits.items[0..n];
    var schema = try packed_row.PackedSchema.infer_from_inits(gpa, &env.pool, row0, n);
    defer schema.deinit(gpa);
    var pcode = try PackedCode.build(gpa, &env.compiled, &schema, &env.pool, &env.def_cache);
    defer pcode.deinit(gpa);
    try pcode.ensure_jit(gpa, &env.compiled, &env.pool, &schema);
    var leaves: packed_row.PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    var lctx: TestLeafCtx = .{ .leaves = &leaves, .gpa = gpa };
    const interner = lctx.interner();
    var s0: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    var s1: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    try pack_test_row(&schema, interner, &env.pool, row0, s0[0..schema.total_slots]);
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    try env.eval_next(row0, &succs, &acts);
    const pentry = pcode.imp_entries[0];
    var k: usize = 0;
    while (k < succs.items.len) : (k += n) {
        const nxt = succs.items[k .. k + n];
        try pack_test_row(&schema, interner, &env.pool, nxt, s1[0..schema.total_slots]);
        var pctx: PackedExecCtx = .{
            .schema = &schema,
            .leaves = &leaves,
            .cur_slots = s0[0..schema.total_slots],
            .nxt_slots = s1[0..schema.total_slots],
            .pcode = &pcode,
            .code = pcode.code,
            .spans = pcode.spans,
        };
        const ar = try env.eval_pred(env.implied_actions.items[0], row0, nxt);
        try testing.expectEqual(
            EvalBoolResult{ .ok = ar },
            try vm_int.eval_bool(&env.compiled, imp.entry, env, row0, nxt),
        );
        try testing.expectEqual(
            EvalBoolResult{ .ok = ar },
            try vm_jit.eval_bool_packed(&env.compiled, pentry, env, &pctx),
        );
        try testing.expect(ar);
    }
}

test "track2: lazy set-membership fusion passing parity and non-set runtime errors" {
    const tla =
        \\---- MODULE LazySetMem ----
        \\EXTENDS Integers
        \\VARIABLES x, a, b
        \\Init == x \in 0..4 /\ a = {1, 2} /\ b = {2, 3}
        \\Next == x' = x /\ a' = a /\ b' = b
        \\OkInv ==
        \\  /\ (x \in (a \cap b)) <=> (x = 2)
        \\  /\ (x \notin (a \cap b)) <=> (x # 2)
        \\  /\ (x \in (a \cup b)) <=> (x \in {1, 2, 3})
        \\  /\ (x \notin (a \cup b)) <=> (x \notin {1, 2, 3})
        \\  /\ (x \in (a \ b)) <=> (x = 1)
        \\  /\ (x \notin (a \ b)) <=> (x # 1)
        \\ErrConstCap == x \in ({1} \cap 5)
        \\ErrDynCap == x \in (a \cap 5)
        \\ErrDynCup == x \in (a \cup 5)
        \\ErrDynDiff == x \in (a \ 5)
        \\====
    ;
    const cfg_txt =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT OkInv
        \\INVARIANT ErrConstCap
        \\INVARIANT ErrDynCap
        \\INVARIANT ErrDynCup
        \\INVARIANT ErrDynDiff
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, cfg_txt);
    defer tm.deinit(gpa);
    const env = &tm.env;

    // Verify OkInv fused all 6 binary set memberships without materializing cap/cup/diff.
    const ok_inv = env.compiled.invariants[0];
    try testing.expect(ok_inv.entry != invalid_pc);
    var saw_check_set: u32 = 0;
    for (env.compiled.code[ok_inv.entry..][0..ok_inv.code_len]) |inst| {
        try testing.expect(inst.op != .set_cap and inst.op != .set_cup and inst.op != .set_diff);
        if (inst.op == .check_set) saw_check_set += 1;
    }
    try testing.expect(saw_check_set >= 12);

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const n = env.var_count();
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);

    var k: usize = 0;
    while (k < inits.items.len) : (k += n) {
        const row = inits.items[k .. k + n];
        const oracle = try env.eval_pred(env.invariants.items[0], row, null);
        try testing.expect(oracle);
        try expect_bool(&vm_int, env, ok_inv.entry, row, EvalBoolResult{ .ok = true });
        try expect_bool(&vm_jit, env, ok_inv.entry, row, EvalBoolResult{ .ok = true });
        // Every non-set RHS must fail even when x \notin {1} or x \in {1}!
        for (1..5) |inv_idx| {
            const ci = env.compiled.invariants[inv_idx];
            try testing.expect(ci.entry != invalid_pc);
            try expect_bool(&vm_int, env, ci.entry, row, EvalBoolResult.eval_failed);
            try expect_bool(&vm_jit, env, ci.entry, row, EvalBoolResult.eval_failed);
        }
    }
}
