//! Extracted `general_ir` unit tests (part 4 of 4).

const std = @import("std");
const testing = std.testing;
const general_ir = @import("general_ir.zig");
const test_support = @import("test_support.zig");
const th = @import("general_ir_tests_common.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const TestModel = test_support.TestModel;
const EvalBoolResult = general_ir.EvalBoolResult;
const ActionResult = general_ir.ActionResult;
const VmExec = general_ir.VmExec;
const invalid_pc = general_ir.invalid_pc;
const expect_bool = th.expect_bool;
const load_init_rows = th.load_init_rows;

test "track2: set-emptiness cap/diff fusion, subseteq, and fcn_set membership parity" {
    const tla =
        \\---- MODULE SetEmptyCapDiff ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, f, g
        \\Init ==
        \\  /\ a \in SUBSET {1, 2, 3}
        \\  /\ b \in SUBSET {2, 3, 4}
        \\  /\ f = [k \in {1, 2} |-> IF k = 1 THEN 0 ELSE 2]
        \\  /\ g = [t \in {1} |-> f]
        \\Next == UNCHANGED <<a, b, f, g>>
        \\OkInv ==
        \\  /\ ((a \cap b) = {}) <=> (\A x \in a : x \notin b)
        \\  /\ ((a \cap b) # {}) <=> (\E x \in a : x \in b)
        \\  /\ ((a \ b) = {}) <=> (a \subseteq b)
        \\  /\ ((a \ b) # {}) <=> ~(a \subseteq b)
        \\  /\ ((Nat \cap a) = {}) <=> (a = {})
        \\  /\ f \in [{1, 2} -> ({0} \cup {1, 2})]
        \\  /\ g \in [{1} -> [{1, 2} -> ({0} \cup {1, 2})]]
        \\ErrNonSet == ({} \cap 5) = {}
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nINVARIANT OkInv\nINVARIANT ErrNonSet\n");
    defer tm.deinit(gpa);
    const env = &tm.env;

    const ok_inv = env.compiled.invariants[0];
    try testing.expect(ok_inv.entry != invalid_pc);
    var saw_cap_eq: u32 = 0;
    var saw_cap_ne: u32 = 0;
    for (env.compiled.code[ok_inv.entry..][0..ok_inv.code_len]) |inst| {
        if (inst.op == .set_cap and inst.flags == 1) saw_cap_eq += 1;
        if (inst.op == .set_cap and inst.flags == 2) saw_cap_ne += 1;
    }
    try testing.expect(saw_cap_eq >= 2 and saw_cap_ne >= 1);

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
        try testing.expect(try env.eval_pred(env.invariants.items[0], row, null));
        try expect_bool(&vm_int, env, ok_inv.entry, row, EvalBoolResult{ .ok = true });
        try expect_bool(&vm_jit, env, ok_inv.entry, row, EvalBoolResult{ .ok = true });
    }
    const err_inv = env.compiled.invariants[1];
    try testing.expect(err_inv.entry != invalid_pc);
    try expect_bool(&vm_int, env, err_inv.entry, inits.items[0..n], EvalBoolResult.eval_failed);
    try expect_bool(&vm_jit, env, err_inv.entry, inits.items[0..n], EvalBoolResult.eval_failed);
}

test "track2: conjunct sorting preserves arithmetic overflow error order" {
    const tla =
        \\---- MODULE ArithOrder ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 2147483647
        \\Next == x' = x + 1 /\ x = 1
        \\Inv == (x + 1 = 2) /\ (x = 1)
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer tm.deinit(gpa);
    const env = &tm.env;

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    var vm: VmExec = .{ .disable_jit = true };
    defer vm.deinit(gpa);

    const act = env.compiled.actions[0];
    try testing.expect(act.fast_body_entry != invalid_pc);
    try testing.expectEqual(invalid_pc, act.guard_entry);
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    const act_res = try vm.exec_action(
        &env.compiled,
        act.fast_body_entry,
        env,
        row,
        env.var_count(),
        &succs,
        &acts,
        0,
    );
    try testing.expectEqual(ActionResult.eval_failed, act_res);

    const inv = env.compiled.invariants[0];
    try testing.expect(inv.entry != invalid_pc);
    try expect_bool(&vm, env, inv.entry, row, EvalBoolResult.eval_failed);
}

test "track2: pure level-0 helpers memoize in FoldFunction and strict 1-arg calls" {
    const tla =
        \\---- MODULE MemoFoldStrict ----
        \\EXTENDS Integers, Sequences, Functions
        \\VARIABLES weight, msgs
        \\Zero == [num |-> 0, den |-> 1]
        \\IsDyadic(r) == \E i \in 0..r.den : 2^i = r.den
        \\AddRat(p, q) ==
        \\  IF p = Zero THEN q
        \\  ELSE LET m == IF p.den >= q.den THEN p.den ELSE q.den
        \\           d == {x \in 1..m : \E k \in 1..m : m = x * k}
        \\       IN [num |-> p.num + q.num, den |-> IF 1 \in d THEN m ELSE m]
        \\Init ==
        \\  /\ weight = [p \in {1, 2} |-> [num |-> 1, den |-> 2]]
        \\  /\ msgs = [p \in {1, 2} |-> <<[num |-> 1, den |-> 4]>>]
        \\Next == UNCHANGED <<weight, msgs>>
        \\TypeOK ==
        \\  /\ \A p \in {1, 2} : IsDyadic(weight[p])
        \\  /\ \A p \in {1, 2} : \A i \in 1..Len(msgs[p]) : IsDyadic(msgs[p][i])
        \\  /\ FoldFunction(AddRat, Zero, weight) = [num |-> 2, den |-> 2]
        \\====
    ;
    const gpa = testing.allocator;
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer tm.deinit(gpa);
    const env = &tm.env;

    // Both IsDyadic (strict 1-arg quant) and AddRat (inside FoldFunction) compile to rec_defs.
    try testing.expect(env.compiled.rec_defs.len >= 2);
    for (env.compiled.rec_defs) |rd| try testing.expect(rd.entry != invalid_pc);
    const inv = env.compiled.invariants[0];
    try testing.expect(inv.entry != invalid_pc);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);
    try testing.expect(try env.eval_pred(env.invariants.items[0], row, null));
    try expect_bool(&vm_int, env, inv.entry, row, EvalBoolResult{ .ok = true });
    try expect_bool(&vm_jit, env, inv.entry, row, EvalBoolResult{ .ok = true });
}

test "wave2a: fcn_set non-function, thunk arith barrier, and asymmetric cap_empty match TLC" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Wave2aSoundness ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Op(a) == (\E k \in {1, 2} : a = k) /\ (x = 1)
        \\Init == x = 2147483647
        \\Next == UNCHANGED x
        \\InvNonFcnIn == 1 \in [1..2 -> {1, 2}]
        \\InvNonFcnNotIn == 1 \notin [1..2 -> {1, 2}]
        \\InvThunkOverflow == Op(x + 1)
        \\InvCapAsymOk == ({<<>>} \cap [a : {1}]) = {}
        \\InvCapAsymErr == ([a : 1..6] \cap (1..2)) = {}
        \\InvCapIntRecErr == ((1..5) \cap [a : {1}]) = {}
        \\====
    ;
    const cfg_src =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvNonFcnIn
        \\INVARIANT InvNonFcnNotIn
        \\INVARIANT InvThunkOverflow
        \\INVARIANT InvCapAsymOk
        \\INVARIANT InvCapAsymErr
        \\INVARIANT InvCapIntRecErr
    ;
    const expect_err = [_]bool{ true, true, true, false, true, true };
    try expect_invs_err_or_true(gpa, tla, cfg_src, &expect_err, false);
}

fn expect_invs_err_or_true(
    gpa: std.mem.Allocator,
    tla: []const u8,
    cfg_src: []const u8,
    expect_err: []const bool,
    allow_fallback_err: bool,
) !void {
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, cfg_src);
    defer tm.deinit(gpa);
    const env = &tm.env;

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);
    for (expect_err, 0..) |want_err, i| {
        const entry = env.compiled.invariants[i].entry;
        const pred = env.invariants.items[i];
        if (want_err) {
            try testing.expectError(error.EvalFailed, env.eval_pred(pred, row, null));
            if (entry != invalid_pc) {
                if (allow_fallback_err) {
                    const ri = try vm_int.eval_bool(&env.compiled, entry, env, row, null);
                    try testing.expect(ri == .eval_failed or ri == .fallback);
                    const rj = try vm_jit.eval_bool(&env.compiled, entry, env, row, null);
                    try testing.expect(rj == .eval_failed or rj == .fallback);
                } else {
                    try expect_bool(&vm_int, env, entry, row, EvalBoolResult.eval_failed);
                    try expect_bool(&vm_jit, env, entry, row, EvalBoolResult.eval_failed);
                }
            }
        } else {
            try testing.expect(entry != invalid_pc);
            try testing.expect(try env.eval_pred(pred, row, null));
            try expect_bool(&vm_int, env, entry, row, EvalBoolResult{ .ok = true });
            try expect_bool(&vm_jit, env, entry, row, EvalBoolResult{ .ok = true });
        }
    }
}

test "v014: ReduceSet, RECURSIVE set-peel fold, fast dyadics, and FoldFunction domain loop" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE V014HotPaths ----
        \\EXTENDS Integers, Sequences, Functions, DyadicRationals
        \\VARIABLES x, y
        \\ReduceSet(op(_, _), set, base) ==
        \\  LET iter[s \in SUBSET set] ==
        \\        IF s = {} THEN base
        \\        ELSE LET e == CHOOSE e \in s : TRUE
        \\             IN op(e, iter[s \ {e}])
        \\  IN iter[set]
        \\INTERSECTION(setOfSets) == ReduceSet(\intersect, setOfSets, UNION setOfSets)
        \\RECURSIVE SubFold(_, _)
        \\SubFold(f, s) ==
        \\  IF s = {} THEN 0
        \\  ELSE LET p == CHOOSE p \in s : TRUE
        \\       IN f[p] - SubFold(f, s \ {p})
        \\RECURSIVE DSum(_, _)
        \\DSum(f, s) ==
        \\  IF s = {} THEN Zero
        \\  ELSE LET p == CHOOSE p \in s : TRUE
        \\       IN Add(FoldFunction(Add, Zero, f[p]), DSum(f, s \ {p}))
        \\Init ==
        \\  /\ x = {{1, 2, 3}, {2, 3, 4}}
        \\  /\ y = [i \in {1, 2} |->
        \\          IF i = 1 THEN <<Half(One), Half(Half(One))>> ELSE <<Half(Half(One))>>]
        \\Next == UNCHANGED <<x, y>>
        \\InvInter == INTERSECTION(x) = {2, 3}
        \\InvSubOrder == ReduceSet(-, {1, 2, 3}, 0) = 2 /\ ReduceSet(-, {}, 7) = 7
        \\InvRecOrder ==
        \\  SubFold([i \in 1..3 |-> i * 10], {1, 2, 3}) = 20 /\ SubFold(1 \div 0, {}) = 0
        \\InvDyadic ==
        \\  /\ DSum(y, {1, 2}) = One
        \\  /\ Add(Zero, [num |-> 2, den |-> 4]) = [num |-> 2, den |-> 4]
        \\  /\ Add([num |-> 2, den |-> 4], Zero) = Half(One)
        \\  /\ Add([num |-> -1, den |-> 2], [num |-> 1, den |-> 4]) = [num |-> -1, den |-> 4]
        \\  /\ Add([num |-> -1, den |-> 2], Half(One)) = Zero
        \\  /\ Half([num |-> 0, den |-> 4]) = Zero
        \\  /\ IsDyadicRational(Half(One)) /\ ~IsDyadicRational([num |-> 1, den |-> 3])
        \\  /\ FoldFunction(+, 0, [a |-> 2, b |-> 5]) = 7
        \\  /\ FoldFunction(+, 0, <<3, 4>>) = 7
        \\InvErrNonSet == ReduceSet(+, 42, 1 \div 0) = 0
        \\InvErrBase == ReduceSet(+, {1, 2}, 1 \div 0) = 0
        \\InvErrDyadicOv == IsDyadicRational([num |-> 1, den |-> 31])
        \\InvErrFoldNonFcn == FoldFunction(+, 0, 42) = 0
        \\====
    ;
    const cfg_src =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvInter
        \\INVARIANT InvSubOrder
        \\INVARIANT InvRecOrder
        \\INVARIANT InvDyadic
        \\INVARIANT InvErrNonSet
        \\INVARIANT InvErrBase
        \\INVARIANT InvErrDyadicOv
        \\INVARIANT InvErrFoldNonFcn
    ;
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, cfg_src);
    defer tm.deinit(gpa);
    const env = &tm.env;

    // InvInter must compile cleanly AND have closed mask reading ONLY variable `x`.
    const inter_inv = env.compiled.invariants[0];
    try testing.expect(inter_inv.entry != invalid_pc);
    try testing.expect(inter_inv.masks_closed and inter_inv.is_pure_total);
    try testing.expectEqual(@as(u64, 1), inter_inv.read_cur_mask);

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);
    const expect_err = [_]bool{ false, false, false, false, true, true, true, true };
    for (expect_err, 0..) |want_err, i| {
        const entry = env.compiled.invariants[i].entry;
        try testing.expect(entry != invalid_pc);
        if (want_err) {
            try testing.expectError(
                error.EvalFailed,
                env.eval_pred(env.invariants.items[i], row, null),
            );
            try expect_bool(&vm_int, env, entry, row, EvalBoolResult.eval_failed);
            try expect_bool(&vm_jit, env, entry, row, EvalBoolResult.eval_failed);
        } else {
            try testing.expect(try env.eval_pred(env.invariants.items[i], row, null));
            try expect_bool(&vm_int, env, entry, row, EvalBoolResult{ .ok = true });
            try expect_bool(&vm_jit, env, entry, row, EvalBoolResult{ .ok = true });
        }
    }
}

test "v014: rec set-fold matchers reject shadowed and duplicate parameter names" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE RecFoldShadow ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\S == {1, 2}
        \\RECURSIVE F(_)
        \\F(F) ==
        \\  IF F = {} THEN 0
        \\  ELSE LET e == CHOOSE e \in F : TRUE IN e + F(F \ {e})
        \\RECURSIVE OkSum(_)
        \\OkSum(s) ==
        \\  IF s = {} THEN 0
        \\  ELSE LET e == CHOOSE e \in s : TRUE IN e + OkSum(s \ {e})
        \\Init == x = 0
        \\Next == x' = x
        \\InvShadowLet ==
        \\  (LET S[s \in SUBSET S] ==
        \\         IF s = {} THEN 0
        \\         ELSE LET e == CHOOSE e \in s : TRUE IN e + S[s \ {e}]
        \\   IN S[S]) = 3
        \\InvShadowRecDef == F(S) = 3
        \\InvOkFold ==
        \\  (LET iter[s \in SUBSET S] ==
        \\         IF s = {} THEN 0
        \\         ELSE LET e == CHOOSE e \in s : TRUE IN e + iter[s \ {e}]
        \\   IN iter[S]) = 3 /\ OkSum(S) = 3
        \\====
    ;
    const cfg_src =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvShadowLet
        \\INVARIANT InvShadowRecDef
        \\INVARIANT InvOkFold
    ;
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, cfg_src);
    defer tm.deinit(gpa);
    const env = &tm.env;

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);
    const expect_err = [_]bool{ true, true, false };
    for (expect_err, 0..) |want_err, i| {
        const entry = env.compiled.invariants[i].entry;
        if (want_err) {
            try testing.expectError(
                error.EvalFailed,
                env.eval_pred(env.invariants.items[i], row, null),
            );
            if (entry != invalid_pc) {
                const ri = try vm_int.eval_bool(&env.compiled, entry, env, row, null);
                try testing.expect(ri == .eval_failed or ri == .fallback);
                const rj = try vm_jit.eval_bool(&env.compiled, entry, env, row, null);
                try testing.expect(rj == .eval_failed or rj == .fallback);
            }
        } else {
            try testing.expect(entry != invalid_pc);
            try testing.expect(try env.eval_pred(env.invariants.items[i], row, null));
            try expect_bool(&vm_int, env, entry, row, EvalBoolResult{ .ok = true });
            try expect_bool(&vm_jit, env, entry, row, EvalBoolResult{ .ok = true });
        }
    }
}

test "v014: extrema and fold_bin_op matchers reject shadowed names and duplicate lambda params" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE ExtremaFoldShadow ----
        \\EXTENDS Integers, FiniteSetsExt
        \\VARIABLE x
        \\T == 99
        \\S == {1, 2}
        \\A == {x, 2}
        \\Init == x = 1
        \\Next == x' = x
        \\InvExtremaSelf ==
        \\  (LET S[U \in SUBSET S] == IF U = {} THEN 0
        \\       ELSE LET n == CHOOSE e \in U : TRUE
        \\                r == S[U \ {n}]
        \\            IN IF n >= r THEN n ELSE r
        \\   IN S[S]) = 2
        \\InvExtremaBase ==
        \\  (LET F[T \in SUBSET S] == IF T = {} THEN T
        \\       ELSE LET n == CHOOSE e \in T : TRUE
        \\                r == F[T \ {n}]
        \\            IN IF n >= r THEN n ELSE r
        \\   IN F[S]) = 2
        \\InvExtremaInnerLet ==
        \\  (LET F[U \in SUBSET S] == IF U = {} THEN 0
        \\       ELSE LET F == CHOOSE e \in U : TRUE
        \\                r == F[U \ {F}]
        \\            IN IF F >= r THEN F ELSE r
        \\   IN F[S]) = 2
        \\InvChooseShadow == (CHOOSE A \in A : \A z \in A : A >= z) = 2
        \\InvDupLambda == FoldSet(LAMBDA a, a : a + a, 1, {x, 20}) = 4
        \\====
    ;
    const cfg_src =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvExtremaSelf
        \\INVARIANT InvExtremaBase
        \\INVARIANT InvExtremaInnerLet
        \\INVARIANT InvChooseShadow
        \\INVARIANT InvDupLambda
    ;
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, cfg_src);
    defer tm.deinit(gpa);
    const env = &tm.env;

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var vm_jit: VmExec = .{};
    defer vm_jit.deinit(gpa);
    const expect_err = [_]bool{ true, true, true, true, false };
    for (expect_err, 0..) |want_err, i| {
        const entry = env.compiled.invariants[i].entry;
        if (want_err) {
            try testing.expectError(
                error.EvalFailed,
                env.eval_pred(env.invariants.items[i], row, null),
            );
            if (entry != invalid_pc) {
                const ri = try vm_int.eval_bool(&env.compiled, entry, env, row, null);
                try testing.expect(ri == .eval_failed or ri == .fallback);
                const rj = try vm_jit.eval_bool(&env.compiled, entry, env, row, null);
                try testing.expect(rj == .eval_failed or rj == .fallback);
            }
        } else {
            try testing.expect(try env.eval_pred(env.invariants.items[i], row, null));
            if (entry != invalid_pc) {
                const ri = try vm_int.eval_bool(&env.compiled, entry, env, row, null);
                try testing.expect(ri == .fallback or std.meta.eql(ri, .{ .ok = true }));
                const rj = try vm_jit.eval_bool(&env.compiled, entry, env, row, null);
                try testing.expect(rj == .fallback or std.meta.eql(rj, .{ .ok = true }));
            }
        }
    }
}

test "general_ir: A-T438-4b regressions (all 13 P0/P1 blockers)" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE A4bRepro ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES s, a, b, x, y, step
        \\vars == <<x, y>>
        \\MyPred(v) == v > 10
        \\RealPred(v) == v > 0
        \\UnusedErr(z) == 1
        \\Init == s = {{1}, {2}} /\ a = {1} /\ b = {} /\ x = 0 /\ y = 0 /\ step = 0
        \\Next == step = 0 /\ s' = (s \ {a}) \cup {b} /\ a' = a /\ b' = b
        \\  /\ x' = 0 /\ y' = 1 /\ step' = 1
        \\InvSetDelAdd == step = 1 => s = {{2}, {}}
        \\InvInFilter == ({1, 2} \in {z \in {{1, 2}, {3}} : z = {1, 2}})
        \\InvBetaFcn == ([k \in {1, 2} |-> (\E z \in {10, 20} : z = k + 9) /\ k = 1])[1]
        \\InvSetEmptyFilter == ({z \in {1, 2} : z > x + 5} \cup {}) = {}
        \\InvSetEmptyErr == ({x + 1} \cup (1 \div 0)) /= {}
        \\InvRecFoldOob == (LET f[u \in SUBSET {1, 2}] ==
        \\  IF u = {} THEN 0 ELSE LET e == CHOOSE z \in u : TRUE IN e + f[u \ {e}]
        \\  IN f[{1, 2, 3}]) = 6
        \\InvHoOv == SelectSeq(<<1, 2>>, MyPred) = <<1, 2>>
        \\InvCbn1Arg == UnusedErr(1 \div 0) = 1 /\ (LET t == 0 IN t = 0)
        \\EmptyAct == x = 0 /\ x' \in {}
        \\BadAct == x = 0 /\ x' = (1 \div 0)
        \\InvEnEmpty == ~ENABLED EmptyAct
        \\InvEnBad == ENABLED BadAct
        \\EnOrderAct == x' = (1 \div 0) /\ x = 1
        \\InvEnOrder == ~ENABLED EnOrderAct
        \\ACUnch == FALSE = (UNCHANGED vars)
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvSetDelAdd
        \\INVARIANT InvInFilter
        \\INVARIANT InvBetaFcn
        \\INVARIANT InvSetEmptyFilter
        \\INVARIANT InvSetEmptyErr
        \\INVARIANT InvRecFoldOob
        \\INVARIANT InvHoOv
        \\INVARIANT InvCbn1Arg
        \\INVARIANT InvEnEmpty
        \\INVARIANT InvEnBad
        \\INVARIANT InvEnOrder
        \\ACTION_CONSTRAINT ACUnch
        \\CONSTANT MyPred <- RealPred
    ;
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, cfg);
    defer tm.deinit(gpa);
    const env = &tm.env;
    var vm: VmExec = .{ .disable_jit = true };
    defer vm.deinit(gpa);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const n = env.var_count();
    const row = inits.items[0..n];
    var nxt_row: [6]ValueId = undefined;
    @memcpy(&nxt_row, row);
    nxt_row[4] = try env.pool.mk_int(1); // y' = 1

    // P1 #10: all compiled spans must be valid AST NodeIds.
    for (env.compiled.spans) |sp| try testing.expect(sp < env.store.nodes.items.len);

    // P0 #1: multi-var UNCHANGED in expr position yields FALSE, so FALSE = FALSE is true.
    const ac_e = env.compiled.action_constraints[0].entry;
    if (ac_e != invalid_pc) {
        const rac = try vm.eval_bool(&env.compiled, ac_e, env, row, &nxt_row);
        try testing.expectEqual(general_ir.EvalBoolResult{ .ok = true }, rac);
    }

    const want_ok = [_]bool{ true, true, true, true, false, false, true, true, true, false, false };
    for (want_ok, 0..) |ok, i| {
        const entry = env.compiled.invariants[i].entry;
        if (entry == invalid_pc) continue;
        const r = try vm.eval_bool(&env.compiled, entry, env, row, null);
        if (ok) {
            try testing.expect(r == .fallback or std.meta.eql(r, .{ .ok = true }));
        } else {
            try testing.expect(r == .eval_failed or r == .fallback);
            if (r == .eval_failed) try testing.expect(vm.err_node < env.store.nodes.items.len);
        }
    }

    // P0 #2: s' = (s \ {a}) \cup {b} produces s' = {{2}, {}}.
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    const a_ent = env.compiled.actions[0].fast_body_entry;
    if (a_ent != invalid_pc) {
        const ar = try vm.exec_action(&env.compiled, a_ent, env, row, n, &succs, &acts, 0);
        try testing.expectEqual(general_ir.ActionResult.done, ar);
        try testing.expectEqual(@as(usize, n), succs.items.len);
        try testing.expect(try env.eval_pred(env.invariants.items[0], succs.items[0..n], null));
    }
}

test "general_ir: ENABLED action with IF and primed LET compiles and evaluates" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE EnPrimedLetRepro ----
        \\EXTENDS Naturals
        \\VARIABLES dirty, curr, lo, buff, out
        \\FillBuffer ==
        \\  LET diskPosA == lo' IN
        \\  /\ buff' = [i \in 0..1 |-> diskPosA + i]
        \\  /\ out' = diskPosA
        \\Seek(pos) ==
        \\  /\ curr' = pos
        \\  /\ IF pos < lo \/ pos >= lo + 2 THEN
        \\       /\ ~dirty
        \\       /\ lo' = (pos \div 2) * 2
        \\       /\ FillBuffer
        \\     ELSE
        \\       UNCHANGED <<lo, buff, out>>
        \\  /\ UNCHANGED dirty
        \\Init ==
        \\  /\ dirty = FALSE
        \\  /\ curr = 0
        \\  /\ lo = 2
        \\  /\ buff = [i \in 0..1 |-> 0]
        \\  /\ out = 0
        \\Next ==
        \\  \/ Seek(curr)
        \\  \/ \E p \in 0..2 : Seek(p)
        \\SeekCurrPossibleWhenNotDirty == ~dirty => ENABLED Seek(curr)
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT SeekCurrPossibleWhenNotDirty
    ;
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, cfg);
    defer tm.deinit(gpa);
    const env = &tm.env;
    var vm: VmExec = .{ .disable_jit = true };
    defer vm.deinit(gpa);
    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const n = env.var_count();
    const row = inits.items[0..n];
    try testing.expect(env.compiled.invariants.len == 1);
    const entry = env.compiled.invariants[0].entry;
    try testing.expect(entry != invalid_pc);
    const res = try vm.eval_bool(&env.compiled, entry, env, row, null);
    try testing.expectEqual(general_ir.EvalBoolResult{ .ok = true }, res);
}

test "general_ir: MCKVsnap nested action quant slot lifetime" {
    const gpa = testing.allocator;
    const kv_tla =
        \\---- MODULE KvSlotRepro ----
        \\VARIABLES pc, read_keys, write_keys
        \\Init == pc = [t \in {1, 2} |-> "START"]
        \\  /\ read_keys = [t \in {1, 2} |-> {}]
        \\  /\ write_keys = [t \in {1, 2} |-> {}]
        \\Start(t) == /\ pc[t] = "START"
        \\  /\ \E rk \in (SUBSET {1, 2}) \ {{}} :
        \\       \E wk \in (SUBSET {1, 2}) \ {{}} :
        \\         /\ read_keys' = [read_keys EXCEPT ![t] = rk]
        \\         /\ write_keys' = [write_keys EXCEPT ![t] = wk]
        \\  /\ pc' = [pc EXCEPT ![t] = "READ"]
        \\Next == \E t \in {1, 2} : Start(t)
        \\InvKeysSet == \A t \in {1, 2} : read_keys[t] \subseteq {1, 2}
        \\====
    ;
    const kv_cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvKeysSet
    ;
    var kv: TestModel = undefined;
    try kv.init_loaded_in_place(gpa, kv_tla, kv_cfg);
    defer kv.deinit(gpa);
    var vm: VmExec = .{ .disable_jit = true };
    defer vm.deinit(gpa);
    var inits = try load_init_rows(gpa, &kv.env);
    defer inits.deinit(gpa);
    const n = kv.env.var_count();
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    const ae = kv.env.compiled.actions[0].fast_body_entry;
    try testing.expect(ae != invalid_pc);
    const ar = try vm.exec_action(
        &kv.env.compiled,
        ae,
        &kv.env,
        inits.items[0..n],
        n,
        &succs,
        &acts,
        0,
    );
    try testing.expectEqual(general_ir.ActionResult.done, ar);
    var off: usize = 0;
    while (off + n <= succs.items.len) : (off += n) {
        const ok = try kv.env.eval_pred(
            kv.env.invariants.items[0],
            succs.items[off .. off + n],
            null,
        );
        try testing.expect(ok);
    }
}

test "general_ir: EWD998 action purity prevents false rec_def caching" {
    const gpa = testing.allocator;
    const ewd_tla =
        \\---- MODULE EwdPureRepro ----
        \\EXTENDS Integers
        \\VARIABLES active, counter, pending
        \\Init == active = [i \in {0, 1} |-> TRUE]
        \\  /\ counter = [i \in {0, 1} |-> 0]
        \\  /\ pending = [i \in {0, 1} |-> 0]
        \\Send(i) == active[i]
        \\  /\ counter' = [counter EXCEPT ![i] = @ + 1]
        \\  /\ \E j \in {0, 1} \ {i} : pending' = [pending EXCEPT ![j] = @ + 1]
        \\  /\ UNCHANGED active
        \\Deact(i) == active[i] /\ active' = [active EXCEPT ![i] = FALSE]
        \\  /\ UNCHANGED <<counter, pending>>
        \\Next == \E i \in {0, 1} : Send(i) \/ Deact(i)
        \\StepOk == \E i \in {0, 1} : Send(i) \/ Deact(i)
        \\====
    ;
    const ewd_cfg =
        \\INIT Init
        \\NEXT Next
        \\ACTION_CONSTRAINT StepOk
    ;
    var ew: TestModel = undefined;
    try ew.init_loaded_in_place(gpa, ewd_tla, ewd_cfg);
    defer ew.deinit(gpa);
    for (ew.env.compiled.rec_defs) |rd| {
        if (rd.kind == .def) try testing.expect(!rd.is_pure);
    }
    var vm: VmExec = .{ .disable_jit = true };
    defer vm.deinit(gpa);
    var ew_inits = try load_init_rows(gpa, &ew.env);
    defer ew_inits.deinit(gpa);
    const en = ew.env.var_count();
    const erow = ew_inits.items[0..en];
    var e_succs: std.ArrayList(ValueId) = .empty;
    defer e_succs.deinit(gpa);
    var e_acts: std.ArrayList(u32) = .empty;
    defer e_acts.deinit(gpa);
    try ew.env.eval_next(erow, &e_succs, &e_acts);
    const ac_ent = ew.env.compiled.action_constraints[0].entry;
    if (ac_ent != invalid_pc) {
        var soff: usize = 0;
        while (soff + en <= e_succs.items.len) : (soff += en) {
            const r = try vm.eval_bool(
                &ew.env.compiled,
                ac_ent,
                &ew.env,
                erow,
                e_succs.items[soff .. soff + en],
            );
            try testing.expectEqual(general_ir.EvalBoolResult{ .ok = true }, r);
        }
    }
}

test "general_ir: higher-order arity 5 and 7 compile and evaluate" {
    const tla =
        \\---- MODULE HoArity57 ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Add5(a, b, c, d, e) == a + b + c + d + e
        \\Add7(a, b, c, d, e, f, g) == a + b + c + d + e + f + g
        \\Apply5(F(_, _, _, _, _), v) == F(v, v + 1, v + 2, v + 3, v + 4)
        \\Apply7(G(_, _, _, _, _, _, _), v) ==
        \\  G(v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6)
        \\Init == x = 1
        \\Next == UNCHANGED x
        \\Inv5 == Apply5(Add5, x) = 15
        \\Inv7 == Apply7(Add7, x) = 28
        \\====
    ;
    try expect_invs_err_or_true(
        testing.allocator,
        tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv5\nINVARIANT Inv7\n",
        &.{ false, false },
        false,
    );
}

test "general_ir: record set > 32 fields falls back cleanly and evaluates TRUE" {
    const gpa = testing.allocator;
    var tla: std.ArrayList(u8) = .empty;
    defer tla.deinit(gpa);
    try tla.appendSlice(
        gpa,
        "---- MODULE RecSet33 ----\nVARIABLE x\nInit == x = 1\nNext == UNCHANGED x\nInv == [",
    );
    for (1..34) |k| {
        if (k > 1) try tla.appendSlice(gpa, ", ");
        try tla.print(gpa, "f{d} : {{x}}", .{k});
    }
    try tla.appendSlice(gpa, "] /= {}\n====\n");

    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla.items, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer tm.deinit(gpa);
    const env = &tm.env;

    var inits = try load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    try testing.expect(try env.eval_pred(env.invariants.items[0], row, null));

    const entry = env.compiled.invariants[0].entry;
    if (entry != invalid_pc) {
        var vm_int: VmExec = .{ .disable_jit = true };
        defer vm_int.deinit(gpa);
        var vm_jit: VmExec = .{};
        defer vm_jit.deinit(gpa);
        const ri = try vm_int.eval_bool(&env.compiled, entry, env, row, null);
        const rj = try vm_jit.eval_bool(&env.compiled, entry, env, row, null);
        try testing.expect(ri == .fallback or std.meta.eql(ri, EvalBoolResult{ .ok = true }));
        try testing.expect(rj == .fallback or std.meta.eql(rj, EvalBoolResult{ .ok = true }));
    }
}

test "general_ir: live_atom_may_error handles > 64 op args conservatively" {
    const gpa = testing.allocator;
    var tla: std.ArrayList(u8) = .empty;
    defer tla.deinit(gpa);
    try tla.appendSlice(
        gpa,
        "---- MODULE LiveArgs65 ----\nEXTENDS Integers\nVARIABLE x\n" ++
            "Init == x = 0\nNext == x' = (x + 1) % 3\nTypeOK == x \\in 0..2\n" ++
            "PropTuple == []<>(<<x",
    );
    for (1..65) |k| try tla.print(gpa, ", {d}", .{k});
    try tla.appendSlice(gpa, ">> /= <<>>)\nPropConj == []<>(\n");
    for (10..75) |k| try tla.print(gpa, "  /\\ x < {d}\n", .{k});
    try tla.appendSlice(gpa, ")\n====\n");

    const cfg =
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY PropTuple\nPROPERTY PropConj\n";
    var tm: TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla.items, cfg);
    defer tm.deinit(gpa);
    const env = &tm.env;

    try testing.expectEqual(@as(usize, 2), env.live_props.items.len);
    var specs: [2]general_ir.LiveAtomSpec = undefined;
    for (env.live_props.items, 0..) |p, k| {
        const outer = env.node(p.node);
        try testing.expect(outer == .op and outer.op.kind == .always);
        const ev_node = env.node_ids(outer.op.args)[0];
        const ev = env.node(ev_node);
        try testing.expect(ev == .op and ev.op.kind == .eventually);
        const atom_node = env.node_ids(ev.op.args)[0];
        specs[k] = .{ .kind = .state_pred, .node = atom_node, .env = p.env };
    }
    var lc = try general_ir.LiveCompiled.build(gpa, env, &specs);
    defer lc.deinit(gpa);
    try testing.expectEqual(@as(usize, 2), lc.atoms.len);
    try testing.expect(lc.atoms[0].may_error);
    try testing.expect(lc.atoms[1].may_error);
}
