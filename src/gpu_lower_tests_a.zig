//! Unit and lowering tests for `gpu_lower.zig` (part A: invariants, guards, coercion).

const std = @import("std");
const gpu_ir = @import("gpu_ir.zig");
const gpu_sim = @import("gpu_sim.zig");
const lower = @import("gpu_lower.zig");

const LowerDiag = gpu_ir.LowerDiag;
const try_lower_extended = lower.try_lower_extended;

test "gpu_lower: retains stricter range and subset invariants after wider type invariants" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const int_tla =
        \\---- MODULE WideBeforeTightInt ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Wide == x \in 0..2
        \\Tight == x \in 0..0
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT Wide\nINVARIANT Tight\n";
    var loaded_int: gpu_ir.LoadedEnv = undefined;
    try loaded_int.load_buffers(gpa, io, int_tla, cfg_src);
    defer loaded_int.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog_int = try try_lower_extended(gpa, &loaded_int.env, .{}, &diag);
    defer prog_int.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_int.invariants.len);
    try testing.expectEqualStrings("Tight", prog_int.invariants[0].name);

    const sub_tla =
        \\---- MODULE WideBeforeTightSubset ----
        \\EXTENDS Naturals
        \\VARIABLE s
        \\Init == s = {1}
        \\Next == s' = {1, 2}
        \\Wide == s \subseteq {1, 2}
        \\Tight == s \subseteq {1}
        \\====
    ;
    var loaded_sub: gpu_ir.LoadedEnv = undefined;
    try loaded_sub.load_buffers(gpa, io, sub_tla, cfg_src);
    defer loaded_sub.deinit(gpa);
    var prog_sub = try try_lower_extended(gpa, &loaded_sub.env, .{}, &diag);
    defer prog_sub.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_sub.invariants.len);
    try testing.expectEqualStrings("Tight", prog_sub.invariants[0].name);
}

test "gpu_lower: static AST pre-decline rejects ENABLED and impure TLC calls before prerun" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const imp_tla =
        \\---- MODULE ImpureAct ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == PrintT(x) /\ x' = x + 1
        \\====
    ;
    var env1: gpu_ir.LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, imp_tla, "INIT Init\nNEXT Next\n");
    defer env1.deinit(gpa);
    var d1: LowerDiag = .{};
    try testing.expectError(error.GpuUnsupported, try_lower_extended(gpa, &env1.env, .{}, &d1));
    try testing.expect(std.mem.indexOf(u8, d1.reason, "impure") != null);

    const en_tla =
        \\---- MODULE EnabledAct ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x' = x + 1
        \\Next == ENABLED Step /\ x' = x + 1
        \\====
    ;
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, en_tla, "INIT Init\nNEXT Next\n");
    defer env2.deinit(gpa);
    var d2: LowerDiag = .{};
    try testing.expectError(error.GpuUnsupported, try_lower_extended(gpa, &env2.env, .{}, &d2));
    try testing.expect(std.mem.indexOf(u8, d2.reason, "ENABLED") != null);
}

test "gpu_lower: dirty-variable inv_mask skips disjoint invs but never skips error-throwing invs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE DirtyInvMask ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 1 /\ y = 1
        \\StepX == x < 3 /\ x' = x + 1 /\ UNCHANGED y
        \\StepY == y < 3 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == StepX \/ StepY
        \\TypeOK == x \in 0..3 /\ y \in 0..3
        \\InvX == x <= 3
        \\InvY == y <= 3
        \\InvErr == (x \div y) >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK InvX InvY InvErr\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    var idx_x: ?usize = null;
    var idx_y: ?usize = null;
    var idx_err: ?usize = null;
    for (prog.invariants, 0..) |inv, i| {
        try testing.expect(inv.has_read_mask);
        if (std.mem.eql(u8, inv.name, "InvX")) idx_x = i;
        if (std.mem.eql(u8, inv.name, "InvY")) idx_y = i;
        if (std.mem.eql(u8, inv.name, "InvErr")) idx_err = i;
    }
    try testing.expect(idx_err != null);
    try testing.expect(prog.invariants[idx_err.?].may_error);
    try testing.expectEqual(@as(usize, 2), prog.action_count());
    // Folded bit/delta rules and unfolded actions all carry their own invariant mask.
    var masks: [2]u64 = undefined;
    var n_masks: usize = 0;
    for (prog.bit_rules) |br| {
        masks[n_masks] = br.check_inv_mask;
        n_masks += 1;
    }
    for (prog.delta_rules) |dr| {
        masks[n_masks] = dr.rule.check_inv_mask;
        n_masks += 1;
    }
    for (prog.actions) |act| {
        try testing.expect(act.has_write_mask);
        masks[n_masks] = act.inv_mask;
        n_masks += 1;
    }
    try testing.expectEqual(@as(usize, 2), n_masks);
    for (masks) |m| {
        // Error-throwing invariant (`div_floor`) must NEVER be skipped by any action!
        try testing.expect((m & (@as(u64, 1) << @intCast(idx_err.?))) != 0);
    }
    if (idx_x != null and idx_y != null) {
        const bx = @as(u64, 1) << @intCast(idx_x.?);
        const by = @as(u64, 1) << @intCast(idx_y.?);
        // One action modifies only x (skips InvY), the other modifies only y (skips InvX).
        try testing.expect(((masks[0] & by) == 0 and (masks[1] & bx) == 0) or
            ((masks[0] & bx) == 0 and (masks[1] & by) == 0));
    }
    try testing.expect(prog.action_inv_indices.len > 0);
}

test "gpu_lower: leading-guard hoisting, compact_guards, dead-branch stub, and GpuFastPred" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE HoistAndFastPred ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x = 0 /\ y < 3 /\ x' = 1 /\ y' = y + 1)
        \\  \/ (x = 1 /\ x = 2 /\ x' = 0 /\ UNCHANGED y)
        \\TypeOK == x \in 0..2 /\ y \in 0..3
        \\Safety == (x = 1) => (y >= 1)
        \\Bound == y <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Safety\nCONSTRAINT Bound\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    // Dead branch (`x = 1 /\ x = 2`) pruned; live branch hoists `x = 0` & `y < 3`.
    try testing.expectEqual(@as(usize, 1), prog.action_count());
    if (prog.actions.len == 1) {
        const act = prog.actions[0];
        try testing.expect(act.entry > 0);
        try testing.expect(act.has_guard_mask);
        try testing.expect(act.compact_len > 0);
    } else {
        // `x' = 1 /\ y' = y + 1` is a straight-line write set: it folds into a delta rule.
        try testing.expectEqual(@as(usize, 1), prog.delta_rules.len);
        const dr = prog.delta_rules[0];
        try testing.expect(dr.compact_len > 0);
        try testing.expect(dr.update_len > 0);
        const wk = prog.word_kind;
        try testing.expect(!gpu_ir.word_eql(wk, dr.rule.guard_mask, gpu_ir.word_zero));
    }
    // `Safety` (`x = 1 => y >= 1`) folds into a GpuFastPred program!
    try testing.expectEqual(@as(usize, 1), prog.invariants.len);
    try testing.expect(prog.invariants[0].fast != null);
    try testing.expect(prog.constraints_fast != null);

    // All-dead deadlock spec emits 1 disabled stub action so `actions.len >= 1`.
    const dead_tla =
        \\---- MODULE AllDeadStub ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 1 /\ x = 2 /\ x' = 0
        \\TypeOK == x \in 0..2
        \\====
    ;
    var loaded_d: gpu_ir.LoadedEnv = undefined;
    try loaded_d.load_buffers(gpa, io, dead_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded_d.deinit(gpa);
    var prog_d = try try_lower_extended(gpa, &loaded_d.env, .{}, &diag);
    defer prog_d.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_d.action_count());
}

test "gpu_lower: general constructs (IMPLIED_ACTION, dyn EXCEPT, CASE/no-OTHER, <=>, SubSeq, min)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE GeneralConstructs ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES f, q, idx, flag
        \\Range(g) == {g[k] : k \in DOMAIN g}
        \\MinF == CHOOSE m \in Range(f) : \A k \in 1..2 : m <= f[k]
        \\Inc(v) == (v + 1) % 3
        \\Init == f = [i \in 1..2 |-> 0] /\ q = <<>> /\ idx = 1 /\ flag = TRUE
        \\Next ==
        \\  LET
        \\    m == MinF
        \\    ks == DOMAIN f
        \\  IN
        \\    /\ idx \in ks
        \\    /\ f' = [f EXCEPT ![idx] = Inc(@)]
        \\    /\ flag' = (flag <=> (m = 0))
        \\    /\ idx' = CASE idx = 1 -> 2 [] idx = 2 -> 1 [] OTHER -> 1
        \\    /\ q' = IF Len(q) < 2 THEN q \o <<m>> ELSE SubSeq(q, 2, Len(q))
        \\TypeOK ==
        \\  /\ f \in [1..2 -> 0..2]
        \\  /\ q \in Seq(0..2) /\ Len(q) <= 2
        \\  /\ idx \in 1..2
        \\  /\ flag \in BOOLEAN
        \\AbsF == [i \in 1..2 |-> IF f[i] = 0 THEN "z" ELSE "nz"]
        \\Prop == [][AbsF' = AbsF \/ AbsF' /= AbsF]_AbsF
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY Prop\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.action_count() > 0);
    try testing.expectEqual(@as(usize, 1), prog.implied_actions.len);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);

    // CASE without OTHER must emit `.bail` so unmatched arms fail cleanly like TLC.
    const no_other_tla =
        \\---- MODULE CaseNoOtherBail ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == CASE x = 1 -> x' = 0
        \\TypeOK == x \in 0..1
        \\====
    ;
    var loaded_no: gpu_ir.LoadedEnv = undefined;
    try loaded_no.load_buffers(gpa, io, no_other_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded_no.deinit(gpa);
    var prog_no = try try_lower_extended(gpa, &loaded_no.env, .{}, &diag);
    defer prog_no.deinit(gpa);
    var saw_bail = false;
    for (prog_no.ops) |op| if (op == .bail) {
        saw_bail = true;
    };
    try testing.expect(saw_bail);
}

test "gpu_lower: ValKind coercion for mixed Int union NULL, distinct enums, seq index, IF/CASE" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var diag: LowerDiag = .{};

    // Mixed `Int \cup {NULL}` vs `0..1`: `NULL = 0` is FALSE, `0 = 0` is TRUE, `0 + 1 = 1` ok,
    // `s[x]` indexes by decoded int, IF/CASE branches preserve NULL properly.
    const mix_ok_tla =
        \\---- MODULE MixedIntNullOk ----
        \\EXTENDS Naturals, Sequences
        \\CONSTANT NULL
        \\VARIABLES x, y, s, ok
        \\Init == x = NULL /\ y = 0 /\ s = <<10, 20>> /\ ok = TRUE
        \\Next ==
        \\  \/ (x = NULL /\ x' = 0 /\ y' = 0 /\ UNCHANGED s /\ ok' = (~(x = y) /\ ~(y = x)))
        \\  \/ (x = 0 /\ x' = 1 /\ y' = x + 1 /\ UNCHANGED s /\ ok' = (x = y /\ y = x))
        \\  \/ (x = 1 /\ x' = 1 /\ y' = 1 /\ UNCHANGED s /\
        \\      ok' = (s[x] = 10 /\ (IF y = 1 THEN x ELSE 0) = 1))
        \\TypeOK ==
        \\  /\ x \in {NULL, 0, 1} /\ y \in 0..1
        \\  /\ s \in Seq(10..20) /\ Len(s) <= 2 /\ ok \in BOOLEAN
        \\Inv ==
        \\  /\ ok
        \\  /\ ((x = NULL) => (~(x = 0) /\ ~(0 = x) /\ ~(x = y) /\ ~(y = x) /\
        \\                     ~((IF y = 0 THEN x ELSE 0) = 0)))
        \\  /\ ((x = 0 /\ y = 0) => (x = y /\ y = x /\
        \\                           (IF y = 0 THEN x ELSE y) = 0 /\
        \\                           (CASE x = 0 -> x [] OTHER -> y) = 0))
        \\====
    ;
    const mix_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\n";
    var env_m: gpu_ir.LoadedEnv = undefined;
    try env_m.load_buffers(gpa, io, mix_ok_tla, mix_cfg);
    defer env_m.deinit(gpa);
    var prog_m = try try_lower_extended(gpa, &env_m.env, .{}, &diag);
    defer prog_m.deinit(gpa);
    const res_m = try gpu_sim.run_sim(gpa, &prog_m, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_m.violation);
    try testing.expectEqual(@as(u64, 3), res_m.distinct);

    // `NULL + 1` must trigger runtime_bail (never silently compute `0 + 1 = 1`).
    const null_add_tla =
        \\---- MODULE NullAddBail ----
        \\EXTENDS Naturals
        \\CONSTANT NULL
        \\VARIABLES x, y
        \\Init == x = NULL /\ y = 0
        \\Next == y' = x + 1 /\ UNCHANGED x
        \\TypeOK == x \in {NULL, 0, 1} /\ y \in 0..2
        \\====
    ;
    const null_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var env_na: gpu_ir.LoadedEnv = undefined;
    try env_na.load_buffers(gpa, io, null_add_tla, null_cfg);
    defer env_na.deinit(gpa);
    var prog_na = try try_lower_extended(gpa, &env_na.env, .{}, &diag);
    defer prog_na.deinit(gpa);
    const res_na = try gpu_sim.run_sim(gpa, &prog_na, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_na.violation);

    // `s[NULL]` must trigger runtime_bail (never index by raw enum code 0).
    const null_idx_tla =
        \\---- MODULE NullSeqIdxBail ----
        \\EXTENDS Naturals, Sequences
        \\CONSTANT NULL
        \\VARIABLES x, y, s
        \\Init == x = NULL /\ y = 1 /\ s = <<1, 2>>
        \\Next == y' = s[x] /\ UNCHANGED <<x, s>>
        \\TypeOK == x \in {NULL, 1, 2} /\ y \in 1..2 /\ s \in Seq(1..2) /\ Len(s) <= 2
        \\====
    ;
    var env_ni: gpu_ir.LoadedEnv = undefined;
    try env_ni.load_buffers(gpa, io, null_idx_tla, null_cfg);
    defer env_ni.deinit(gpa);
    var prog_ni = try try_lower_extended(gpa, &env_ni.env, .{}, &diag);
    defer prog_ni.deinit(gpa);
    const res_ni = try gpu_sim.run_sim(gpa, &prog_ni, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_ni.violation);

    // Distinct enum domains `{"x","y"}` vs `{"y","z"}`: `"x" = "y"` is FALSE, `"y" = "y"` TRUE.
    const enum_tla =
        \\---- MODULE DistinctEnumEq ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, eq_ab
        \\Init == a = "x" /\ b = "y" /\ eq_ab = FALSE
        \\Next ==
        \\  \/ (a = "x" /\ b = "y" /\ a' = "y" /\ b' = "y" /\ eq_ab' = (a = b))
        \\  \/ (a = "y" /\ b = "y" /\ a' = "y" /\ b' = "z" /\ eq_ab' = (a = b))
        \\  \/ (a = "y" /\ b = "z" /\ a' = "y" /\ b' = "z" /\ eq_ab' = (a = b))
        \\TypeOK == a \in {"x", "y"} /\ b \in {"y", "z"} /\ eq_ab \in BOOLEAN
        \\Inv ==
        \\  /\ ((a = "x" /\ b = "y") => ~(a = b))
        \\  /\ ((a = "y" /\ b = "y") => (a = b))
        \\  /\ ((a = "y" /\ b = "z") => ~(a = b))
        \\====
    ;
    var env_e: gpu_ir.LoadedEnv = undefined;
    try env_e.load_buffers(gpa, io, enum_tla, "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\n");
    defer env_e.deinit(gpa);
    var prog_e = try try_lower_extended(gpa, &env_e.env, .{}, &diag);
    defer prog_e.deinit(gpa);
    const res_e = try gpu_sim.run_sim(gpa, &prog_e, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_e.violation);
    try testing.expectEqual(@as(u64, 4), res_e.distinct);

    // Incomparable `int` vs `str_v` equality must bail (never silently evaluate to FALSE).
    const bad_eq_tla =
        \\---- MODULE IncompatIntStrEq ----
        \\EXTENDS Naturals
        \\VARIABLES a, n
        \\Init == a = "x" /\ n = 0
        \\Next == (a = n) /\ UNCHANGED <<a, n>>
        \\TypeOK == a \in {"x", "y"} /\ n \in 0..1
        \\====
    ;
    var env_be: gpu_ir.LoadedEnv = undefined;
    try env_be.load_buffers(gpa, io, bad_eq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_be.deinit(gpa);
    if (try_lower_extended(gpa, &env_be.env, .{}, &diag)) |prog_be_val| {
        var prog_be = prog_be_val;
        defer prog_be.deinit(gpa);
        try testing.expect(prog_be.host_regions.len > 0);
        const res_be = try gpu_sim.run_sim(gpa, &prog_be, .{});
        try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_be.violation);
    } else |err| {
        try testing.expectEqual(error.GpuUnsupported, err);
    }
}
