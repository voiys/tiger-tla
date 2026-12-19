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
