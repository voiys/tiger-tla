//! Unit tests for `typecheck.zig` (Snowcat TS 1.2 & legacy TS 1 typechecker).
const std = @import("std");
const typecheck = @import("typecheck.zig");

const testing = std.testing;
const check_source = typecheck.check_source;
const format_json = typecheck.format_json;
const format_text = typecheck.format_text;

test "typecheck: full Snowcat TS 1.2 grammar with aliases, row records, and variants" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE SnowcatValid ----
        \\EXTENDS Integers, Sequences, Apalache, Variants, Option
        \\(*
        \\  @typeAlias: pid = PID;
        \\  @typeAlias: entry = {
        \\    // numeric id
        \\    id: Int,
        \\    tag: Str
        \\  };
        \\  @typeAlias: msg = Ping(Int) | Pong({ ok: Bool, id: Int });
        \\*)
        \\Typedefs == TRUE
        \\
        \\CONSTANTS
        \\  \* @type: Set($pid);
        \\  Procs
        \\
        \\VARIABLES
        \\  \* @type: $pid -> Int;
        \\  clock,
        \\  \* @type: Set($msg);
        \\  msgs,
        \\  \* @type: Seq($entry);
        \\  log,
        \\  \* @type: Some(Int) | None(UNIT);
        \\  leader
        \\
        \\\* @type: ({ id: Int, a }) => Int;
        \\GetId(r) == r.id
        \\
        \\\* @type: (Int, Str) => <<Int, Str>>;
        \\MkPair(n, s) == <<n, s>>
        \\
        \\Init ==
        \\  /\ clock := [p \in Procs |-> 0]
        \\  /\ msgs := { Variant("Ping", 1), Variant("Pong", [ok |-> TRUE, id |-> 2]) }
        \\  /\ log := <<[id |-> 1, tag |-> "init"]>>
        \\  /\ leader := Some(1)
        \\
        \\Next ==
        \\  /\ \E p \in Procs :
        \\       clock' := [clock EXCEPT ![p] = @ + 1]
        \\  /\ msgs' := msgs \cup { Variant("Ping", GetId(Head(log))) }
        \\  /\ log' := Append(log, [id |-> 2, tag |-> "step"])
        \\  /\ leader' := OptionMap(LAMBDA x : x + 1, leader)
        \\
        \\Inv ==
        \\  /\ ApaFoldSet(LAMBDA acc, x : acc + x, 0, VariantFilter("Ping", msgs)) >= 0
        \\  /\ OptionGetOrElse(leader, 0) >= 0
        \\  /\ MkPair(1, "a")[1] = 1
        \\====
    ;
    var res = try check_source(gpa, spec);
    defer res.deinit(gpa);
    try testing.expect(!res.has_errors());
    try testing.expectEqual(@as(u32, 3), res.alias_count);
    try testing.expectEqual(@as(usize, 4), res.var_types.items.len);

    const js = try format_json(gpa, "SnowcatValid.tla", &res);
    defer gpa.free(js);
    try testing.expect(std.mem.indexOf(u8, js, "\"ok\":true") != null);
}

test "typecheck: detects type mismatch, missing field, arity mismatch, undeclared alias" {
    const gpa = testing.allocator;
    const bad =
        \\---- MODULE SnowcatBad ----
        \\EXTENDS Integers
        \\VARIABLES
        \\  \* @type: Int;
        \\  x,
        \\  \* @type: $missingAlias;
        \\  bad_alias,
        \\  \* @type: { a: Int, b: Str };
        \\  rec
        \\
        \\\* @type: (Int, Int) => Int;
        \\Add(p, q) == p + q
        \\
        \\BadArithmetic == x + "not_an_int"
        \\BadField == rec.nonexistent
        \\BadArity == Add(1)
        \\BadPrime == x' = "oops"
        \\====
    ;
    var res = try check_source(gpa, bad);
    defer res.deinit(gpa);
    try testing.expect(res.has_errors());

    var saw_alias = false;
    var saw_mismatch = false;
    var saw_field = false;
    var saw_arity = false;
    for (res.diagnostics.items) |d| {
        if (d.code == .undeclared_alias) saw_alias = true;
        if (d.code == .type_mismatch) saw_mismatch = true;
        if (d.code == .missing_field) saw_field = true;
        if (d.code == .arity_mismatch) saw_arity = true;
    }
    try testing.expect(saw_alias);
    try testing.expect(saw_mismatch);
    try testing.expect(saw_field);
    try testing.expect(saw_arity);

    const txt = try format_text(gpa, "SnowcatBad.tla", &res);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "SnowcatBad.tla:") != null);
}

test "typecheck: detects closed variant tag mismatch and tuple out-of-bounds" {
    const gpa = testing.allocator;
    const bad =
        \\---- MODULE VariantBad ----
        \\EXTENDS Variants
        \\VARIABLE
        \\  \* @type: A(Int) | B(Str);
        \\  v,
        \\  \* @type: <<Int, Str>>;
        \\  pair
        \\Init ==
        \\  /\ v = Variant("C", 1)
        \\  /\ pair[3] = 0
        \\====
    ;
    var res = try check_source(gpa, bad);
    defer res.deinit(gpa);
    var saw_variant = false;
    var saw_oob = false;
    for (res.diagnostics.items) |d| {
        if (d.code == .variant_mismatch) saw_variant = true;
        if (d.code == .index_out_of_bounds) saw_oob = true;
    }
    try testing.expect(saw_variant);
    try testing.expect(saw_oob);
}

test "typecheck: supports legacy TS 1 record syntax [f: T] and LET annotations" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE LegacyRec ----
        \\EXTENDS Integers
        \\VARIABLE
        \\  \* @type: [ a: Int, b: Bool ];
        \\  r
        \\Init ==
        \\  LET \* @type: Int => Int;
        \\      Inc(n) == n + 1
        \\  IN r = [a |-> Inc(0), b |-> TRUE]
        \\====
    ;
    var res = try check_source(gpa, spec);
    defer res.deinit(gpa);
    try testing.expect(!res.has_errors());
}
