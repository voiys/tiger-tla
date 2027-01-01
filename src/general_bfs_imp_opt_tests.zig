//! Soundness, error-preservation, and 1w/4w parity tests for Wave 2A Lane 1
//! implied-action optimizations (T1688, T1674, T1660, T1630).
const std = @import("std");
const testing = std.testing;
const assert = std.debug.assert;
const core = @import("pipeline_core_tests.zig");
const general_ir = @import("general_ir.zig");
const ir_imp_cert = @import("general_ir_imp_cert.zig");
const ir_types = @import("general_ir_types.zig");
const types = @import("types.zig");

fn expect_1w_4w_parity(
    tla: []const u8,
    cfg: []const u8,
    want_status: types.CheckStatus,
) !void {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var r1 = core.check_text(tla, cfg, .{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(want_status, r1.status);
    var r4 = core.check_text(tla, cfg, .{ .workers = 4 });
    defer r4.deinit(testing.allocator);
    try testing.expectEqual(want_status, r4.status);
    try testing.expectEqual(r1.distinct, r4.distinct);
    try testing.expectEqual(r1.generated, r4.generated);
    try testing.expectEqual(r1.depth, r4.depth);
    if (want_status == .action_property or want_status == .invariant) {
        try testing.expect(r1.trace_text != null);
        try testing.expect(r4.trace_text != null);
    }
}

test "T1688: stutter-only var equal vs unequal preserves violation when only stutter var changes" {
    // Variable `w` appears ONLY in `_<<x, w>>` (stutter-only); `z` is truly unread.
    // On (x:0->0, w:0->0) and (x:0->0, w:1->1), 1-bit unchanged(w)=1 holds.
    // On (x:0->0, w:0->1), unchanged(w)=0 MUST detect the action property violation!
    const tla_ok =
        \\---- MODULE StutterVarOk ----
        \\EXTENDS Naturals
        \\VARIABLES x, w, z
        \\Init == x = 0 /\ w \in {0, 1} /\ z \in {0, 1}
        \\Next ==
        \\  \/ (x = 0 /\ x' = 1 /\ w' = w /\ z' = 1 - z)
        \\  \/ (x' = x /\ w' = w /\ z' = 1 - z)
        \\Spec == Init /\ [][Next]_<<x, w, z>>
        \\Prop == [][x = 0 /\ x' = 1]_<<x, w>>
        \\====
    ;
    const tla_viol =
        \\---- MODULE StutterVarViol ----
        \\EXTENDS Naturals
        \\VARIABLES x, w, z
        \\Init == x = 0 /\ w = 0 /\ z \in {0, 1}
        \\Next ==
        \\  \/ (x' = x /\ w' = w /\ z' = 1 - z)
        \\  \/ (x = 0 /\ x' = 0 /\ w = 0 /\ w' = 1 /\ z' = z)
        \\Spec == Init /\ [][Next]_<<x, w, z>>
        \\Prop == [][x = 0 /\ x' = 1]_<<x, w>>
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    try expect_1w_4w_parity(tla_ok, cfg, .ok);
    try expect_1w_4w_parity(tla_viol, cfg, .action_property);
}

test "T1688: mixed var in both A and v stays full-word and detects value-dependent failure" {
    // Variable `y` is read by value in A (`y = 0`) AND appears in `_<<x, y, w>>`.
    // Collapsing `y` to 1-bit `y' = y` would falsely hit cache from y=0->0 onto y=1->1!
    const tla =
        \\---- MODULE MixedVar ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, w, z
        \\Init == x = 0 /\ y \in {0, 1} /\ w = 0 /\ z \in {0, 1}
        \\Next ==
        \\  \/ (x = 0 /\ x' = 1 /\ y' = y /\ w' = w /\ z' = 1 - z)
        \\  \/ (x = 1 /\ x' = 0 /\ y' = 1 - y /\ w' = w /\ z' = z)
        \\Spec == Init /\ [][Next]_<<x, y, w, z>>
        \\Prop == [][(x = 0 /\ x' = 1 /\ y = 0) \/ (x = 1 /\ x' = 0)]_<<x, y, w>>
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    try expect_1w_4w_parity(tla, cfg, .action_property);
}

test "T1660: bare action A vs [A]_v stutter semantics and ACTION_CONSTRAINT parity" {
    // 1. Pure total [A]_v accepts stuttering transitions.
    const tla_box =
        \\---- MODULE BoxStutter ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x < 2 /\ x' = x + 1 /\ y' = y)
        \\  \/ (x' = x /\ y' = y)
        \\Spec == Init /\ [][Next]_<<x, y>>
        \\BoxProp == [][x' = x + 1 /\ UNCHANGED y]_<<x, y>>
        \\====
    ;
    try expect_1w_4w_parity(tla_box, "SPECIFICATION Spec\nPROPERTY BoxProp\n", .ok);

    // 2. Bare action A in ACTION_CONSTRAINT must NOT stutter-skip (x' # x rejects x'=x).
    // Only non-stuttering steps are admitted (distinct=3: x=0,1,2), and BoxProp still holds.
    const tla_bare =
        \\---- MODULE BareActCon ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x < 2 /\ x' = x + 1 /\ y' = y)
        \\  \/ (x' = x /\ y' = y)
        \\Spec == Init /\ [][Next]_<<x, y>>
        \\BareAct == x' # x
        \\BoxProp == [][x' = x + 1 /\ UNCHANGED y]_<<x, y>>
        \\====
    ;
    const cfg_bare = "SPECIFICATION Spec\nACTION_CONSTRAINT BareAct\nPROPERTY BoxProp\n";
    try expect_1w_4w_parity(tla_bare, cfg_bare, .ok);
    // And if BareAct is `x' = 99` (always false on stutter too), only Init (distinct=1) survives.
    const tla_bare_cut =
        \\---- MODULE BareActCut ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\Spec == Init /\ [][Next]_x
        \\BareAct == x' # x
        \\====
    ;
    var r1 = core.check_text(tla_bare_cut, "SPECIFICATION Spec\nACTION_CONSTRAINT BareAct\n", .{});
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(@as(u64, 1), r1.distinct);
}

test "T1660: non-stuttering violation and hoisted UNCHANGED conjunctions match 1w/4w" {
    const tla_ok =
        \\---- MODULE HoistOk ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c
        \\Init == a = [i \in 0..2 |-> 0] /\ b = [i \in 0..2 |-> TRUE] /\ c = [i \in 0..2 |-> "w"]
        \\IncA(i) == a[i] < 2 /\ a' = [a EXCEPT ![i] = @ + 1] /\ UNCHANGED <<b, c>>
        \\FlipB(i) == b[i] /\ b' = [b EXCEPT ![i] = FALSE] /\ UNCHANGED <<a, c>>
        \\Stutter == UNCHANGED <<a, b, c>>
        \\Next == (\E i \in 0..2 : IncA(i) \/ FlipB(i)) \/ Stutter
        \\Spec == Init /\ [][Next]_<<a, b, c>>
        \\Prop == [][(\E i \in 0..2 : IncA(i)) \/ (\E i \in 0..2 : FlipB(i))]_<<a, b, c>>
        \\====
    ;
    const tla_bad =
        \\---- MODULE HoistBad ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c
        \\Init == a = [i \in 0..2 |-> 0] /\ b = [i \in 0..2 |-> TRUE] /\ c = [i \in 0..2 |-> "w"]
        \\IncA(i) == a[i] < 2 /\ a' = [a EXCEPT ![i] = @ + 1] /\ UNCHANGED <<b, c>>
        \\BadStep == a' = [a EXCEPT ![0] = @ + 1] /\ b' = [b EXCEPT ![0] = FALSE] /\ UNCHANGED c
        \\Next == (\E i \in 0..2 : IncA(i)) \/ BadStep
        \\Spec == Init /\ [][Next]_<<a, b, c>>
        \\Prop == [][\E i \in 0..2 : IncA(i)]_<<a, b, c>>
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    try expect_1w_4w_parity(tla_ok, cfg, .ok);
    try expect_1w_4w_parity(tla_bad, cfg, .action_property);
}

test "T1660: evaluation errors are never masked by stutter-skip or UNCHANGED hoisting" {
    const cfg = "SPECIFICATION Spec\nPROPERTY Bad\n";
    // 1. Division by zero on stuttering transition.
    const div_stutter =
        \\---- MODULE ErrDivStutter ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Spec == x = 0 /\ [][x' = 0]_x
        \\Bad == [][x' = 1 \div x]_x
        \\====
    ;
    try core.expect_text_exit(div_stutter, cfg, .{}, .runtime_error, 75);
    try core.expect_text_exit(div_stutter, cfg, .{ .workers = 4 }, .runtime_error, 75);

    // 2. Division by zero BEFORE UNCHANGED y when y changes (must NOT hoist UNCHANGED y!).
    const div_before_unch =
        \\---- MODULE ErrDivBeforeUnch ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Spec == (x = 0 /\ y = 0) /\ [][x' = 0 /\ y' = 1]_<<x, y>>
        \\Bad == [][(1 \div x = 0) /\ UNCHANGED y]_<<x, y>>
        \\====
    ;
    try core.expect_text_exit(div_before_unch, cfg, .{}, .runtime_error, 75);
    try core.expect_text_exit(div_before_unch, cfg, .{ .workers = 4 }, .runtime_error, 75);

    // 3. Empty CHOOSE in 0-arg def before UNCHANGED on stuttering & non-stuttering steps.
    const choose_err =
        \\---- MODULE ErrChoose ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Tok == CHOOSE m \in {} : TRUE
        \\Spec == (x = 0 /\ y = 0) /\ [][x' = x /\ y' = y]_<<x, y>>
        \\Bad == [][(Tok = 0) /\ UNCHANGED y]_<<x, y>>
        \\====
    ;
    try core.expect_text_exit(choose_err, cfg, .{}, .runtime_error, 75);
    try core.expect_text_exit(choose_err, cfg, .{ .workers = 4 }, .runtime_error, 75);

    // 4. Dynamic leaf type mismatch (string in int arithmetic) on stuttering step.
    const type_err =
        \\---- MODULE ErrType ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Spec == (x = "oops" /\ y = 0) /\ [][x' = x /\ y' = y]_<<x, y>>
        \\Bad == [][x + 1 = 2 /\ UNCHANGED y]_<<x, y>>
        \\====
    ;
    try core.expect_text_exit(type_err, cfg, .{}, .runtime_error, 75);

    // 5. Non-boolean IF branch in conjunction must NOT be certified as boolean.
    const if_nonbool =
        \\---- MODULE ErrIfNonBool ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Spec == (x = 0 /\ y = 0) /\ [][x' = 0 /\ y' = 1]_<<x, y>>
        \\Bad == [][(IF x = 0 THEN 1 ELSE TRUE) /\ UNCHANGED y]_<<x, y>>
        \\====
    ;
    try core.expect_text_exit(if_nonbool, cfg, .{}, .runtime_error, 75);
}

test "T1630+T1674: multi-property ordinal indexing, raw dedup, VIEW, SYMMETRY, and CONSTRAINT" {
    // 8 implied actions with mixed projections + duplicate raw successors + early failure.
    const tla_multi =
        \\---- MODULE MultiOrd ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0
        \\Next ==
        \\  \/ (a < 2 /\ a' = a + 1 /\ b' = b /\ c' = c /\ d' = d)
        \\  \/ (a < 2 /\ a' = a + 1 /\ b' = b /\ c' = c /\ d' = d)
        \\  \/ (a = 2 /\ a' = 2 /\ b' = 1 /\ c' = c /\ d' = d)
        \\Spec == Init /\ [][Next]_<<a, b, c, d>>
        \\P1 == [][a' >= a]_<<a, b, c, d>>
        \\P2 == [][b' >= b]_<<a, b, c, d>>
        \\P3 == [][c' = c]_<<a, b, c, d>>
        \\P4 == [][d' = d]_<<a, b, c, d>>
        \\P5 == [][a' <= 2]_<<a, b, c, d>>
        \\P6 == [][b' = 0]_<<a, b, c, d>>
        \\P7 == [][a' + b' <= 3]_<<a, b, c, d>>
        \\P8 == [][c' + d' = 0]_<<a, b, c, d>>
        \\====
    ;
    const cfg_ok = "SPECIFICATION Spec\nPROPERTIES P1 P2 P3 P4 P5 P7 P8\n";
    const cfg_fail = "SPECIFICATION Spec\nPROPERTIES P1 P2 P3 P4 P5 P6 P7 P8\n";
    try expect_1w_4w_parity(tla_multi, cfg_ok, .ok);
    try expect_1w_4w_parity(tla_multi, cfg_fail, .action_property);

    // Constraint-rejected successor MUST still trigger implied-action violation (TLC parity!).
    const tla_con =
        \\---- MODULE ConRejectImp ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == (x < 3 /\ x' = x + 1 /\ y' = y) \/ (x' = x /\ y' = y)
        \\Spec == Init /\ [][Next]_<<x, y>>
        \\Con == x <= 1
        \\Prop == [][x' <= 1]_<<x, y>>
        \\====
    ;
    const cfg_con = "SPECIFICATION Spec\nCONSTRAINT Con\nPROPERTY Prop\n";
    try expect_1w_4w_parity(tla_con, cfg_con, .action_property);

    // VIEW + SYMMETRY with implied action parity at 1w and 4w.
    const tla_sym =
        \\---- MODULE SymViewImp ----
        \\EXTENDS Naturals, TLC
        \\CONSTANT S
        \\VARIABLES cur, aux
        \\Init == cur \in S /\ aux = 0
        \\Next == \E s \in S : cur' = s /\ aux' = (aux + 1) % 2
        \\Spec == Init /\ [][Next]_<<cur, aux>>
        \\Sym == Permutations(S)
        \\V == <<cur>>
        \\Prop == [][aux' \in {0, 1}]_<<cur, aux>>
        \\====
    ;
    const cfg_sym =
        \\SPECIFICATION Spec
        \\CONSTANT S = {a, b}
        \\SYMMETRY Sym
        \\VIEW V
        \\PROPERTY Prop
        \\
    ;
    try expect_1w_4w_parity(tla_sym, cfg_sym, .ok);
}

test "T1660: detect_box_stutter distinguishes [A]_v from bare A and call0 record equality" {
    const Inst = ir_types.Inst;
    const model: general_ir.CompiledModel = .{};
    // Bare A (no top-level jmp_true_keep to body_end followed by eq_cur_nxt_var).
    const bare_code = [_]Inst{
        .{ .op = .load_cur_var, .a = 0 },
        .{ .op = .load_nxt_var, .a = 0 },
        .{ .op = .eq, .a = 2 },
        .{ .op = .ret_bool },
    };
    try testing.expect(!ir_imp_cert.detect_box_stutter(&model, &bare_code));
    // Boxed [A]_v: `A \/ (x' = x /\ y' = y)`.
    const box_code = [_]Inst{
        .{ .op = .load_cur_var, .a = 0 },
        .{ .op = .jmp_true_keep, .a = 5 },
        .{ .op = .eq_cur_nxt_var, .a = 0 },
        .{ .op = .jmp_false_keep, .a = 5 },
        .{ .op = .eq_cur_nxt_var, .a = 1 },
        .{ .op = .ret_bool },
    };
    try testing.expect(ir_imp_cert.detect_box_stutter(&model, &box_code));
    // Flat [A]_v with mixed eq_cur_nxt_var + pure 0-arg call_def pair (EWD998Spec shape).
    var rec_defs = [_]ir_types.CompiledDef{.{ .is_pure = true, .arity = 0 }};
    const rec_model: general_ir.CompiledModel = .{ .rec_defs = &rec_defs };
    const flat_call0_box = [_]Inst{
        .{ .op = .load_cur_var, .a = 0 },
        .{ .op = .jmp_true_keep, .a = 7 },
        .{ .op = .eq_cur_nxt_var, .a = 0 },
        .{ .op = .jmp_false_keep, .a = 7 },
        .{ .op = .call_def, .flags = 1, .a = 0 },
        .{ .op = .call_def, .flags = 0, .a = 0 },
        .{ .op = .eq, .a = 2 },
        .{ .op = .ret_bool },
    };
    try testing.expect(ir_imp_cert.detect_box_stutter(&rec_model, &flat_call0_box));

    // Record-valued 0-arg helper (EWD998-like) with constant & dynamic record eq + type err check.
    const tla_rec =
        \\---- MODULE Call0Rec ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Tok == [pos |-> x, tag |-> "ok"]
        \\Init == x = 0 /\ y = 0
        \\Step ==
        \\  \/ (x = 0 /\ x' = 1 /\ y' = y)
        \\  \/ (x = 1 /\ x' = 0 /\ y' = y)
        \\  \/ (x' = x /\ y' = y)
        \\Spec == Init /\ [][Step]_<<x, y>>
        \\Prop == [][
        \\  \/ (Tok.pos = 0 /\ Tok' = [pos |-> 1, tag |-> "ok"] /\ UNCHANGED y)
        \\  \/ (Tok.pos = 1 /\ Tok' = [pos |-> Tok.pos - 1, tag |-> Tok.tag] /\ UNCHANGED y)
        \\]_<<x, y, Tok>>
        \\====
    ;
    try expect_1w_4w_parity(tla_rec, "SPECIFICATION Spec\nPROPERTY Prop\n", .ok);
}
