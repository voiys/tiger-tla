//! Pipeline regression tests for the ttla-017, ttla-018, ttla-019 and everystate-003 hardening.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const types = @import("types.zig");

const check_text = core_tests.check_text;
const expect_text = core_tests.expect_text;

const Status = types.CheckStatus;

// ------------------------------------------------------------ ttla-019 / everystate-003

const Row19 = struct {
    next: []const u8,
    prop: []const u8,
    want: Status,
};

fn module19(comptime next: []const u8, comptime prop: []const u8) []const u8 {
    assert(next.len > 0);
    assert(prop.len > 0);
    return "---- MODULE H19 ----\n" ++
        "VARIABLE b\n" ++
        "Init == b \\in {TRUE, FALSE}\n" ++
        "Next == " ++ next ++ "\n" ++
        "Spec == Init /\\ [][Next]_b\n" ++
        "Prop == " ++ prop ++ "\n" ++
        "====\n";
}

test "ttla-019: a non-state subscript tail is lazy only where TLC short-circuits it" {
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    const rows = [_]Row19{
        .{ .next = "b' = FALSE", .prop = "<>~<>(<<CASE b -> FALSE>>_b)", .want = .ok },
        .{ .next = "b' = FALSE", .prop = "<>~<>(<<CASE b -> FALSE>>_<<b>>)", .want = .ok },
        .{ .next = "b' = FALSE", .prop = "<>~<>(<<CASE b -> FALSE>>_FALSE)", .want = .ok },
        .{ .next = "b' = FALSE", .prop = "[]<>(<<CASE b -> FALSE>>_b)", .want = .property },
        .{
            .next = "b' = ~b",
            .prop = "<>~<>(<<CASE b -> FALSE>>_b)",
            .want = .runtime_error,
        },
        // `[A]_v` still evaluates `A` first, so the failing CASE is reached.
        .{
            .next = "b' = FALSE",
            .prop = "<>[][CASE b -> FALSE]_b",
            .want = .runtime_error,
        },
        .{
            .next = "b' = FALSE",
            .prop = "[]<>(<<b' # b /\\ CASE b -> FALSE>>_b)",
            .want = .property,
        },
    };
    inline for (rows) |row| {
        const tla = comptime module19(row.next, row.prop);
        try expect_text(tla, cfg, .{ .workers = 1, .check_deadlock = false }, .{
            .status = row.want,
        });
    }
}

// ------------------------------------------------------------------------------ ttla-018

const inline_variants =
    "Variant(__tagName, __value) == [__t \\in {__tagName} |-> __value]\n" ++
    "VariantGetOrElse(__tag, __v, __d) ==\n" ++
    "    IF __tag \\in DOMAIN __v THEN __v[__tag] ELSE __d\n";

const variant_v =
    "V == VariantGetOrElse(\"A\", Variant(\"B\", CASE FALSE -> <<1>>), <<1, 2, 3>>)\n";

fn module18(
    comptime ext: []const u8,
    comptime defs: []const u8,
    comptime body: []const u8,
) []const u8 {
    assert(ext.len > 0);
    assert(body.len > 0);
    return "---- MODULE H18 ----\n" ++
        "EXTENDS " ++ ext ++ "\n" ++
        defs ++
        variant_v ++
        "VARIABLE x\n" ++
        "Next == UNCHANGED x\n" ++
        body ++
        "\n====\n";
}

const Row18 = struct {
    body: []const u8,
    want: Status,
};

const rows18 = [_]Row18{
    // Row 1: a recursive-style function definition over the lazily defaulted domain.
    .{ .body = "Init == x = LET r[t \\in {V}] == Len(t) IN r[<<1, 2, 3>>]", .want = .ok },
    // Row 2: the domain element is `Len(V)`, an eagerly applied operator.
    .{ .body = "Init == x = LET r[t \\in {Len(V)}] == t IN r[3]", .want = .ok },
    // Row 3: function constructor applied directly.
    .{ .body = "Init == x = [t \\in {V} |-> Len(t)][<<1, 2, 3>>]", .want = .ok },
    // Row 4: function constructor bound by LET, then applied.
    .{
        .body = "Init == x = LET r == [t \\in {V} |-> Len(t)] IN r[<<1, 2, 3>>]",
        .want = .ok,
    },
    // Row 5: the same through an operator parameter.
    .{
        .body = "LenOf(s) == LET r[t \\in {s}] == Len(t) IN r[s]\nInit == x = LenOf(V)",
        .want = .ok,
    },
    // Row 6: the LET function is never applied.
    .{ .body = "Init == x = LET r[t \\in {V}] == Len(t) IN 3", .want = .ok },
    // Row 7: `Len(V)` is evaluated eagerly in the model, as TLC does.
    .{ .body = "Init == x = Len(V)", .want = .runtime_error },
    // Unapplied function used as a value: forces the domain element.
    .{
        .body = "Init == x = (LET r[t \\in {V}] == Len(t) IN r = r)",
        .want = .runtime_error,
    },
    // Lazily represented `.set_enum` domain element.
    .{
        .body = "Init == x = [t \\in { [a \\in {1} |-> 2] } |-> 99][ [a \\in {1} |-> 2] ]",
        .want = .ok,
    },
};

test "ttla-018: lazy variant domain elements with inline Variant definitions" {
    const cfg = "INIT Init\nNEXT Next\n";
    inline for (rows18) |row| {
        const tla = comptime module18("Integers, Sequences", inline_variants, row.body);
        try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = row.want });
    }
}

test "ttla-018: the bundled Variants module agrees with the inline definitions" {
    const cfg = "INIT Init\nNEXT Next\n";
    // `Variants` is embedded and its operators are native with lazy arguments, so the
    // failing `CASE` payload is never forced and every row matches the inline model.
    inline for (rows18) |row| {
        const tla = comptime module18("Integers, Sequences, Variants", "", row.body);
        try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = row.want });
    }
}

// ------------------------------------------------------------------------------ ttla-017

const cfg17 = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
const subset27 = "SUBSET (IF x THEN 1..27 ELSE {})";

fn module17(
    comptime ext: []const u8,
    comptime vars: []const u8,
    comptime init: []const u8,
    comptime next: []const u8,
    comptime inv: []const u8,
) []const u8 {
    assert(ext.len > 0);
    assert(vars.len > 0);
    return "---- MODULE H17 ----\n" ++
        "EXTENDS " ++ ext ++ "\n" ++
        "VARIABLES " ++ vars ++ "\n" ++
        "Init == " ++ init ++ "\n" ++
        "Next == " ++ next ++ "\n" ++
        "Inv == " ++ inv ++ "\n" ++
        "====\n";
}

fn simple17(comptime next: []const u8, comptime inv: []const u8) []const u8 {
    assert(next.len > 0);
    assert(inv.len > 0);
    return module17("Integers", "x", "x = TRUE", next, inv);
}

test "ttla-017: a huge lazy SUBSET with an early witness stays checkable" {
    const early = "\\E s \\in " ++ subset27 ++ " : s = {} /\\ x' = FALSE";
    try expect_text(simple17(early, "x"), cfg17, .{ .workers = 1 }, .{ .status = .invariant });
    try expect_text(simple17(early, "TRUE"), cfg17, .{ .workers = 1 }, .{ .status = .ok });
    const small = "\\E s \\in SUBSET (IF x THEN 1..20 ELSE {}) : s = {} /\\ x' = FALSE";
    try expect_text(simple17(small, "x"), cfg17, .{ .workers = 1 }, .{ .status = .invariant });
    // The witness comes after the quantifier: the conjunct order must not matter.
    const late = "x' = FALSE /\\ \\E s \\in " ++ subset27 ++ " : s = {}";
    try expect_text(simple17(late, "x"), cfg17, .{ .workers = 1 }, .{ .status = .invariant });
}

test "ttla-017: an unconstrained SUBSET witness finds the violation in both tiers" {
    const next = "\\E s \\in " ++ subset27 ++ " : x' = FALSE";
    const tla = comptime simple17(next, "x");
    var packed_run = check_text(tla, cfg17, .{ .workers = 1 });
    defer packed_run.deinit(testing.allocator);
    try testing.expectEqual(Status.invariant, packed_run.status);
    var general = check_text(tla, cfg17, .{ .workers = 1, .tier_mode = .force_general });
    defer general.deinit(testing.allocator);
    try testing.expectEqual(Status.invariant, general.status);
    try testing.expect(general.trace_text != null);
    try testing.expect(std.mem.indexOf(u8, general.trace_text.?, "x = FALSE") != null);
}

test "ttla-017: a huge function set is refused as too large" {
    const next = "\\E s \\in [(IF x THEN 1..27 ELSE {}) -> BOOLEAN] : x' = FALSE";
    var r = check_text(simple17(next, "x"), cfg17, .{ .workers = 1 });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(Status.runtime_error, r.status);
    try testing.expect(r.message != null);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "too large") != null);
}

test "ttla-017: eval fallback streams SUBSET and an uncompiled LET invariant holds" {
    const next = "\\E s \\in " ++ subset27 ++ " : (x' = FALSE /\\ Cardinality(s) = 0)";
    const inv = "LET ok == x IN ok";
    const tla = comptime module17("Integers, FiniteSets", "x", "x = TRUE", next, inv);
    var r = check_text(tla, cfg17, .{ .workers = 1 });
    defer r.deinit(testing.allocator);
    if (r.message) |m| try testing.expect(std.mem.indexOf(u8, m, "too large") == null);
    try testing.expectEqual(Status.invariant, r.status);
}

test "ttla-017: SUBSET of an infinite set reports a one-point error" {
    const next = "\\E s \\in SUBSET Int : s = {} /\\ x' = FALSE";
    try expect_text(simple17(next, "x"), cfg17, .{ .workers = 1 }, .{
        .status = .runtime_error,
    });
}

test "ttla-017: a multi-init batch defers the huge SUBSET and still finds the violation" {
    const next = "\\E s \\in " ++ subset27 ++ " : x' = FALSE /\\ y' = y";
    const init = "y \\in {0, 1} /\\ x = TRUE";
    const tla = comptime module17("Integers", "x, y", init, next, "x");
    try expect_text(tla, cfg17, .{ .workers = 1 }, .{ .status = .invariant });
}

// ------------------------------------------------------------------------------ ad833512

test "ad833512: single-element set with non-deep tuple child in hoisted quantifier" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const tla =
        "---- MODULE Ad833512Ok ----\n" ++
        "VARIABLE v\n" ++
        "Init == v = 0\n" ++
        "Next == UNCHANGED v\n" ++
        "Inv == \\A q \\in { x \\in {<<{1, 2, 3}>>} : TRUE } : TRUE\n" ++
        "====\n";
    try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .ok });
    try expect_text(tla, cfg, .{ .workers = 1, .tier_mode = .force_general }, .{
        .status = .ok,
    });
}

test "ad833512: hoisted non-deep singleton set with failing CHOOSE in Init errors cleanly" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const tla =
        "---- MODULE Ad833512Err ----\n" ++
        "VARIABLE v\n" ++
        "Init == v = (CHOOSE bound \\in {} : FALSE)\n" ++
        "Next == UNCHANGED v\n" ++
        "Inv == \\A q \\in { x \\in {<<{1, 2, 3}>>} : TRUE } : TRUE\n" ++
        "====\n";
    try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

// ------------------------------------------------------------------------------ A1 blockers

test "A1 blocker 1: unbounded forall in Init falls back cleanly instead of panicking" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const tla =
        "---- MODULE A1Blocker1 ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "TypeOK == x \\in 0..1\n" ++
        "Init == x = 0 /\\ (\\A y : y = y)\n" ++
        "Next == UNCHANGED x\n" ++
        "====\n";
    try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

test "A1 blocker 2a: Init equality after failing implication preserves TLC error order" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const tla =
        "---- MODULE A1Blocker2a ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "TypeOK == x \\in 0..1\n" ++
        "Init == x \\in 0..1 /\\ (x = 0 => 1 \\div 0 = 0) /\\ x = 1\n" ++
        "Next == UNCHANGED x\n" ++
        "====\n";
    try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

test "A1 blocker 2b: Init predicate before binding equality errors as undefined" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const tla =
        "---- MODULE A1Blocker2b ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "TypeOK == x \\in 0..1\n" ++
        "Init == (x # 0) /\\ x = 1\n" ++
        "Next == UNCHANGED x\n" ++
        "====\n";
    try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

test "A1 blocker 3: primed zero-width variable in Init falls back to runtime error" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const tla =
        "---- MODULE A1Blocker3 ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "TypeOK == x \\in 0..0\n" ++
        "Init == x \\in 0..0 /\\ x' = 0\n" ++
        "Next == UNCHANGED x\n" ++
        "====\n";
    try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

test "A1 blocker 4: compact record overflow at start_k > 0 preserves generated count" {
    const cfg = "SPECIFICATION Spec\nPROPERTY Live\n";
    const tla =
        "---- MODULE A1Blocker4 ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLES a, b, c, d, e\n" ++
        "Init == a = 0 /\\ b = 0 /\\ c = 0 /\\ d = 0 /\\ e = 0\n" ++
        "Next ==\n" ++
        "    \\/ (b = 0 /\\ b' = 1 /\\ UNCHANGED <<a, c, d, e>>)\n" ++
        "    \\/ (a < 80 /\\ a' = a + 1 /\\ UNCHANGED <<b, c, d, e>>)\n" ++
        "Spec == Init /\\ [][Next]_<<a, b, c, d, e>>\n" ++
        "Live == []<>(b >= 0)\n" ++
        "====\n";
    var r = check_text(tla, cfg, .{ .workers = 1, .check_deadlock = false });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(Status.ok, r.status);
    try testing.expectEqual(@as(u64, 162), r.distinct);
    try testing.expectEqual(@as(u64, 242), r.generated);
}

test "A1 blocker 5: compact record overflow after eval error preserves runtime error" {
    const cfg = "SPECIFICATION Spec\nPROPERTY Live\n";
    const tla =
        "---- MODULE A1Blocker5 ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLES a, b, c, d, e\n" ++
        "Init == a = 0 /\\ b = 0 /\\ c = 0 /\\ d = 0 /\\ e = 0\n" ++
        "Next ==\n" ++
        "    \\/ (b = 0 /\\ b' = 1 /\\ UNCHANGED <<a, c, d, e>>)\n" ++
        "    \\/ (a < 80 /\\ a' = a + 1 /\\ UNCHANGED <<b, c, d, e>>)\n" ++
        "    \\/ (a = 63 /\\ (1 \\div (a - a)) = 0 /\\ UNCHANGED <<a, b, c, d, e>>)\n" ++
        "Spec == Init /\\ [][Next]_<<a, b, c, d, e>>\n" ++
        "Live == []<>(b >= 0)\n" ++
        "====\n";
    try expect_text(tla, cfg, .{ .workers = 1, .check_deadlock = false }, .{
        .status = .runtime_error,
    });
}

// ------------------------------------------------------------------------------ A2 blockers

fn a2_module(
    comptime vars: []const u8,
    comptime type_ok: []const u8,
    comptime init: []const u8,
    comptime next: []const u8,
) []const u8 {
    assert(vars.len > 0);
    assert(type_ok.len > 0);
    assert(init.len > 0);
    assert(next.len > 0);
    return "---- MODULE A2Repro ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLES " ++ vars ++ "\n" ++
        "TypeOK == " ++ type_ok ++ "\n" ++
        "Init == " ++ init ++ "\n" ++
        "Next == " ++ next ++ "\n" ++
        "====\n";
}

test "A2 B1: unbounded binders in Init, TypeOK and Next error cleanly" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const cases = [_]struct {
        type_ok: []const u8,
        init: []const u8,
        next: []const u8,
    }{
        .{
            .type_ok = "x \\in 0..1",
            .init = "x \\in 0..1 /\\ x = (CHOOSE y : y = 0)",
            .next = "UNCHANGED x",
        },
        .{
            .type_ok = "x \\in 0..1 /\\ (\\A y : y = y)",
            .init = "x = 0",
            .next = "UNCHANGED x",
        },
        .{
            .type_ok = "x \\in 0..1",
            .init = "x = 0",
            .next = "x' = (CHOOSE y : y = 0)",
        },
        .{
            .type_ok = "x \\in 0..1",
            .init = "x = 0",
            .next = "\\E y : x' = 0",
        },
    };
    inline for (cases) |tc| {
        const tla = comptime a2_module("x", tc.type_ok, tc.init, tc.next);
        try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
    }
}

test "A2 B2/B3: unbound 0-width reads, DOMAIN, i32 overflow and primed Init error" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const cases = [_]struct {
        vars: []const u8,
        type_ok: []const u8,
        init: []const u8,
        next: []const u8,
    }{
        .{
            .vars = "x",
            .type_ok = "x \\in 0..0",
            .init = "(x # 1) /\\ x = 0",
            .next = "UNCHANGED x",
        },
        .{
            .vars = "s",
            .type_ok = "s \\in SUBSET {}",
            .init = "(s # {1}) /\\ s = {}",
            .next = "UNCHANGED s",
        },
        .{
            .vars = "f",
            .type_ok = "f \\in [1..2 -> 0..0]",
            .init = "(f[1] = 0) /\\ f = [i \\in 1..2 |-> 0]",
            .next = "UNCHANGED f",
        },
        .{
            .vars = "f",
            .type_ok = "f \\in [1..2 -> 0..1]",
            .init = "(1 \\in DOMAIN f) /\\ f = [i \\in 1..2 |-> 0]",
            .next = "UNCHANGED f",
        },
        .{
            .vars = "x, y",
            .type_ok = "x \\in 1..3 /\\ y \\in 0..1",
            .init = "x \\in 1..3 /\\ y \\in 0..1 /\\ " ++
                "((x = 1 /\\ y = 0) => (x + 2147483647 = 0)) /\\ (y = 1)",
            .next = "UNCHANGED <<x, y>>",
        },
        .{
            .vars = "f",
            .type_ok = "f \\in [1..2 -> 0..1]",
            .init = "f \\in [1..2 -> 0..1] /\\ (1 \\in DOMAIN f')",
            .next = "UNCHANGED f",
        },
    };
    inline for (cases) |tc| {
        const tla = comptime a2_module(tc.vars, tc.type_ok, tc.init, tc.next);
        try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
    }
}

test "A2 med: minmax CHOOSE with mismatched or unbounded inner forall errors cleanly" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const bad1 = comptime a2_module(
        "x",
        "x \\in 0..1",
        "x = 0",
        "x' = CHOOSE y \\in {0, 1} : \\A z \\in {99} : y >= z",
    );
    const bad2 = comptime a2_module(
        "x",
        "x \\in 0..1",
        "x = 0",
        "x' = CHOOSE y \\in {0, 1} : \\A z : y <= z",
    );
    try expect_text(bad1, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
    try expect_text(bad2, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

// ------------------------------------------------------------------------------ A3 blockers

test "A3 N1: Init shallow expansion preserves failing projections and beta-redexes" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const cases = [_]struct { vars: []const u8, type_ok: []const u8, init: []const u8 }{
        .{
            .vars = "x, y",
            .type_ok = "x \\in 0..1 /\\ y \\in 0..1",
            .init = "<<x, y'>>[1] = 0 /\\ y = 0",
        },
        .{
            .vars = "x, y",
            .type_ok = "x \\in 0..1 /\\ y \\in 0..1",
            .init = "x = 0 /\\ <<TRUE, y'>>[1] /\\ y = 0",
        },
        .{
            .vars = "x",
            .type_ok = "x \\in 0..1",
            .init = "[i \\in {1} |-> x][1] = 0",
        },
    };
    inline for (cases) |tc| {
        const next = "UNCHANGED <<" ++ tc.vars ++ ">>";
        const tla = comptime a2_module(tc.vars, tc.type_ok, tc.init, next);
        try expect_text(tla, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
    }
}

test "A3 N2: multi-bound quantifier domains evaluate in the outer env" {
    const cfg_t = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const cfg_i = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const init_err =
        "---- MODULE A3N2a ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "S == {x}\n" ++
        "TypeOK == x \\in 0..0\n" ++
        "Init == (\\A S \\in {{0}}, z \\in S : z = 0) /\\ x = 0\n" ++
        "Next == UNCHANGED x\n" ++
        "====\n";
    const inv_type =
        "---- MODULE A3N2b ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "S == {0}\n" ++
        "TypeOK == x \\in 0..1 /\\ (\\A S \\in {{1}}, z \\in S : z = x + 1)\n" ++
        "Init == x = 0\n" ++
        "Next == UNCHANGED x\n" ++
        "====\n";
    const inv_next =
        "---- MODULE A3N2c ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "S == {1}\n" ++
        "TypeOK == x \\in 0..1\n" ++
        "Init == x = 0\n" ++
        "Next == x = 0 /\\ (\\E S \\in {{0}}, z \\in S : x' = z)\n" ++
        "Inv == x = 0\n" ++
        "====\n";
    try expect_text(init_err, cfg_t, .{ .workers = 1 }, .{ .status = .runtime_error });
    try expect_text(inv_type, cfg_t, .{ .workers = 1 }, .{ .status = .invariant });
    try expect_text(inv_next, cfg_i, .{ .workers = 1 }, .{ .status = .invariant });
}

test "A3 N3: INSTANCE override of Len with a primed LAMBDA errors cleanly" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const in_init =
        "---- MODULE A3N3a ----\n" ++
        "EXTENDS Integers, Sequences\n" ++
        "VARIABLES x, y\n" ++
        "TypeOK == x \\in 0..1 /\\ y \\in 0..1\n" ++
        "---- MODULE Sub ----\n" ++
        "CONSTANT Len(_)\n" ++
        "Bad(s) == Len(s)\n" ++
        "====\n" ++
        "I == INSTANCE Sub WITH Len <- LAMBDA a : y'\n" ++
        "Init == x = 0 /\\ y = 0 /\\ I!Bad(<<>>) = 0\n" ++
        "Next == UNCHANGED <<x, y>>\n" ++
        "====\n";
    const in_next =
        "---- MODULE A3N3b ----\n" ++
        "EXTENDS Integers, Sequences\n" ++
        "VARIABLES x, y\n" ++
        "TypeOK == x \\in 0..1 /\\ y \\in 0..1\n" ++
        "---- MODULE Sub ----\n" ++
        "CONSTANT Len(_)\n" ++
        "Bad(s) == Len(s)\n" ++
        "====\n" ++
        "I == INSTANCE Sub WITH Len <- LAMBDA a : y'\n" ++
        "Init == x = 0 /\\ y = 0\n" ++
        "Next == x' = I!Bad(<<>>) /\\ y' = 0\n" ++
        "====\n";
    try expect_text(in_init, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
    try expect_text(in_next, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

test "A3 N4/N5: shadowed CHOOSE minmax, expanded body, and primed tuple projection error" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const n4_shadow =
        "---- MODULE A3N4a ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "S == {0, 1}\n" ++
        "TypeOK == x \\in 0..1\n" ++
        "Init == x = 0\n" ++
        "Next == x' = (CHOOSE S \\in S : \\A z \\in S : S <= z)\n" ++
        "====\n";
    const n4_expand =
        "---- MODULE A3N4b ----\n" ++
        "EXTENDS Integers\n" ++
        "VARIABLE x\n" ++
        "P(y) == \\A z \\in {0, 1} : y <= z\n" ++
        "TypeOK == x \\in 0..1\n" ++
        "Init == x = 0\n" ++
        "Next == x' = (CHOOSE y \\in {0, 1} : P(1))\n" ++
        "====\n";
    const n5_prime = comptime a2_module(
        "x, y",
        "x \\in 0..1 /\\ y \\in 0..1",
        "x = 0 /\\ y = 0",
        "<<TRUE, y'>>[1] /\\ x' = 1 /\\ y' = 0",
    );
    try expect_text(n4_shadow, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
    try expect_text(n4_expand, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
    try expect_text(n5_prime, cfg, .{ .workers = 1 }, .{ .status = .runtime_error });
}

// ------------------------------------------------------------------------------ A4 blockers

test "A4 B-A4-0: minmax CHOOSE never expands zero-arg defs across binder scope" {
    const ci = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    const ct = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const m1 = "---- MODULE A40a ----\nEXTENDS Integers\nVARIABLE x\nS == {x, 0}\ny == 1\n" ++
        "P == \\A z \\in S : y >= z\nTypeOK == x \\in 0..1\nInit == x = 1\n" ++
        "Next == x' = (CHOOSE y \\in S : P)\nInv == x = 1\n====\n";
    const m2 = "---- MODULE A40b ----\nEXTENDS Integers\nVARIABLE x\ny == 1\n" ++
        "T == {a \\in {0, 1} : a <= x}\nP == \\A z \\in T : y >= z\nTypeOK == x \\in 0..1\n" ++
        "Init == x = 1\nNext == x' = (CHOOSE y \\in T : P)\nInv == x = 1\n====\n";
    const m3 = "---- MODULE A40c ----\nEXTENDS Integers\nVARIABLE x\ny == 1\n" ++
        "P == \\A z \\in {0, 1} : y <= z\nTypeOK == x \\in 0..1\nInit == x = 0\n" ++
        "Next == x' = (CHOOSE y \\in {0, 1} : P)\n====\n";
    try expect_text(m1, ci, .{ .workers = 1 }, .{ .status = .invariant });
    try expect_text(m2, ci, .{ .workers = 1 }, .{ .status = .invariant });
    try expect_text(m3, ct, .{ .workers = 1 }, .{ .status = .runtime_error });
}

test "A4 B-A4-1/B-A4-2: Init const=var and multi-bound empty-first domains error" {
    const ct = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const b1 = comptime a2_module("x", "x \\in 0..1", "0 = x", "UNCHANGED x");
    const b2a = comptime a2_module(
        "x",
        "x \\in 0..1",
        "x = 0 /\\ (\\A a \\in {}, b \\in 42 : a = b)",
        "UNCHANGED x",
    );
    const b2b = "---- MODULE A42b ----\nEXTENDS Integers\nVARIABLE x\n" ++
        "TypeOK == x \\in 0..1\nInit == x = 0\nNext == UNCHANGED x\n" ++
        "Inv == \\A a \\in {}, b \\in (1 \\div 0) : a = x\n====\n";
    try expect_text(b1, ct, .{ .workers = 1 }, .{ .status = .runtime_error });
    try expect_text(b2a, ct, .{ .workers = 1 }, .{ .status = .runtime_error });
    try expect_text(
        b2b,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n",
        .{ .workers = 1 },
        .{ .status = .runtime_error },
    );
}

test "A4 B-A4-3/B-A4-4: seq-to-set and FoldFunctionOnSet respect binder scope and aliases" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    const b3 = "---- MODULE A43 ----\nEXTENDS Integers, Sequences\nVARIABLES s, res\n" ++
        "P(i) == s[i]\nTypeOK == s \\in Seq({1, 2}) /\\ Len(s) <= 2 /\\ res \\in SUBSET {1, 2}\n" ++
        "Init == s = <<1, 2>> /\\ res = {}\n" ++
        "Next == res' = { P(1) : i \\in DOMAIN s } /\\ UNCHANGED s\n" ++
        "Inv == res = {} \\/ 2 \\in res\n====\n";
    const b4 = "---- MODULE A44 ----\nEXTENDS Integers, Functions\nVARIABLES f, s\n" ++
        "---- MODULE Sub ----\na == 10\n====\nI == INSTANCE Sub\n" ++
        "TypeOK == f \\in [1..2 -> 1..2] /\\ s \\in 0..20\n" ++
        "Init == f = [i \\in 1..2 |-> i] /\\ s = 0\n" ++
        "Next == s' = FoldFunctionOnSet(LAMBDA a, b : I!a + b, 0, f, 1..2) /\\ UNCHANGED f\n" ++
        "Inv == s = 0 \\/ s = 3\n====\n";
    try expect_text(b3, cfg, .{ .workers = 1 }, .{ .status = .invariant });
    try expect_text(b4, cfg, .{ .workers = 1 }, .{ .status = .invariant });
}

test "H9: unassigned card, rec-fcn eq, and 0-width primed reads match TLC" {
    const ct = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const ci = ct ++ "INVARIANT Inv\n";
    const hd = "---- MODULE H9 ----\nEXTENDS Integers, FiniteSets\n";
    const c_m = hd ++ "VARIABLES x, S\nTypeOK == x \\in 0..1 /\\ S \\in SUBSET {0}\n" ++
        "Init == x = 0 /\\ S = {}\nNext == Cardinality({y \\in ";
    const r_m = hd ++ "VARIABLE x\nTypeOK == x \\in 0..1\nInit == x = 0\n" ++
        "Next == UNCHANGED x\nInv == [i \\in {\"a\"} |-> x] ";
    const z_m = hd ++ "VARIABLES x, f\nTypeOK == x \\in 1..2 /\\ f \\in ";
    const sfx = " : y = 0}) = 0 /\\ x' = 1 /\\ S' = {}\n====\n";
    const z1 = z_m ++ "[{<<1,1>>,<<2,1>>}->{1}]\nInit == x = 1 /\\ " ++
        "f = [t \\in {<<1,1>>,<<2,1>>} |-> 1]\nNext == x' = f'[x,1] /\\ f' = f\n====\n";
    const z2 = z_m ++ "[1..2->[a:{1},b:0..1]]\nInit == x = 1 /\\ " ++
        "f = [i \\in 1..2 |-> [a |-> 1, b |-> 0]]\nNext == x' = f'[x].a /\\ f' = f\n====\n";
    const z3 = z_m ++ "[1..2->{1}]\nInit == x = 1 /\\ f = [i \\in 1..2 |-> 1]\n" ++
        "Next == (~(f' # f)) /\\ x' = 2 /\\ f' = [i \\in 1..2 |-> 1]\n====\n";
    const cases = [_]struct { tla: []const u8, cfg: []const u8, want: Status }{
        .{ .tla = c_m ++ "S'" ++ sfx, .cfg = ct, .want = .runtime_error },
        .{ .tla = c_m ++ "S" ++ sfx, .cfg = ct, .want = .ok },
        .{ .tla = r_m ++ "# [a |-> x]\n====\n", .cfg = ci, .want = .invariant },
        .{ .tla = r_m ++ "= [a |-> x]\n====\n", .cfg = ci, .want = .ok },
        .{ .tla = z1, .cfg = ct, .want = .runtime_error },
        .{ .tla = z2, .cfg = ct, .want = .runtime_error },
        .{ .tla = z3, .cfg = ct, .want = .runtime_error },
    };
    inline for ([_]types.TierMode{ .auto, .force_general }) |tm| {
        const o: types.CheckOptions = .{ .workers = 1, .check_deadlock = false, .tier_mode = tm };
        inline for (cases) |c| try expect_text(c.tla, c.cfg, o, .{ .status = c.want });
    }
}
