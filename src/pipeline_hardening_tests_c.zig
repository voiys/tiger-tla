//! Pipeline regression tests for model-checker-hardening issues #686, #715, #716, #717, #718,
//! #720, #721, #722 (ttla-025, ttla-029..ttla-036) plus ttla-011 / box-leads-to / tlx-028 parity.
const std = @import("std");
const assert = std.debug.assert;
const core_tests = @import("pipeline_core_tests.zig");
const types = @import("types.zig");

const expect_text_exit = core_tests.expect_text_exit;
const Status = types.CheckStatus;
const default_opts: types.CheckOptions = .{ .workers = 1, .check_deadlock = false };
const spec_cfg = "SPECIFICATION Spec\n";
const prop_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
const init_next_cfg = "INIT Init\nNEXT Next\n";

const SpecCase = struct {
    ext: []const u8 = "Integers, Sequences, FiniteSets",
    vars: []const u8 = "VARIABLE x",
    extra: []const u8 = "",
    init: []const u8 = "x = 0",
    nxt: []const u8 = "x < 2 /\\ x' = x + 1",
    inv: ?[]const u8 = null,
    prop: ?[]const u8 = null,
    use_spec: bool = true,
    st: Status = .runtime_error,
    exit: u8 = 75,
};

fn build_mod(comptime c: SpecCase) []const u8 {
    assert(c.init.len > 0);
    assert(c.nxt.len > 0);
    const ex = if (c.extra.len > 0) c.extra ++ "\n" else "";
    const sp = if (c.use_spec) "Spec == Init /\\ [][Next]_x\n" else "";
    const iv = if (c.inv) |s| "Inv == " ++ s ++ "\n" else "";
    const pr = if (c.prop) |s| "Prop == " ++ s ++ "\n" else "";
    return "---- MODULE H30 ----\nEXTENDS " ++ c.ext ++ "\n" ++ c.vars ++ "\n" ++ ex ++
        "Init == " ++ c.init ++ "\nNext == " ++ c.nxt ++ "\n" ++ sp ++ iv ++ pr ++ "====\n";
}

fn build_cfg(comptime c: SpecCase) []const u8 {
    assert(c.init.len > 0);
    assert(c.nxt.len > 0);
    const head = if (c.use_spec) spec_cfg else init_next_cfg;
    const iv = if (c.inv != null) "INVARIANT Inv\n" else "";
    const pr = if (c.prop != null) "PROPERTY Prop\n" else "";
    return head ++ iv ++ pr;
}

fn run_tier_cases(comptime tiers: []const types.TierMode, comptime cases: []const SpecCase) !void {
    assert(tiers.len > 0);
    assert(cases.len > 0);
    inline for (tiers) |tm| {
        const o: types.CheckOptions = .{ .workers = 1, .check_deadlock = false, .tier_mode = tm };
        inline for (cases) |c| {
            try expect_text_exit(build_mod(c), build_cfg(c), o, c.st, c.exit);
        }
    }
}

test "ttla-025 (#686): multi-bound quantifiers and set maps check later bounds when earlier empty" {
    const tiers = [_]types.TierMode{ .auto, .force_general };
    try run_tier_cases(&tiers, &.{
        .{ .inv = "\\A a \\in {}, b \\in Int : TRUE" },
        .{ .inv = "~\\E a \\in {}, b \\in Nat : TRUE" },
        .{ .inv = "{ a + b : a \\in {}, b \\in Int } = {}" },
        .{ .inv = "\\A a \\in {}, b \\in SUBSET Int : TRUE" },
        .{ .inv = "\\A a \\in {}, b \\in {1} \\X Int : TRUE" },
        .{ .inv = "\\A a \\in {}, b \\in Int \\cup {1} : TRUE" },
        .{ .nxt = "x < 2 /\\ (\\A a \\in {}, b \\in Int : TRUE) /\\ x' = x + 1" },
        .{ .nxt = "x < 2 /\\ ((\\E a \\in {}, b \\in Int : x' = b) \\/ x' = x + 1)" },
        .{ .inv = "\\A a \\in {}, b \\in 5 : TRUE" },
        .{ .inv = "\\A b \\in Int, a \\in {} : TRUE" },
        .{ .inv = "\\A a \\in {1}, b \\in Int : TRUE" },
        .{ .inv = "\\A a \\in {}, b \\in {q \\in Int : q > 0} : TRUE" },
        .{ .inv = "\\A a \\in {} : \\A b \\in Int : TRUE", .st = .ok, .exit = 0 },
        .{ .inv = "{ a + b : a \\in {}, b \\in <<1, 2>>[x + 3] } = {}" },
        .{ .inv = "{ a + b : a \\in {}, b \\in (CASE x > 5 -> {1}) } = {}" },
        .{ .inv = "{ a + b : a \\in UNION {{}}, b \\in <<1, 2>>[x + 3] } = {}" },
        .{ .nxt = "(x < 2 /\\ x' = x + 1) \\/ (\\E a \\in {}, b \\in <<1>>[2] : x' = a)" },
        .{ .nxt = "x < 2 /\\ ((\\E a \\in {}, b \\in [Int -> {1}] : x' = 5) \\/ x' = x + 1)" },
    });
}

test "ttla-029 (#715): SANY rejects non-constant ASSUME (exit 150) and keeps unused param (0)" {
    const pe = Status.parse_error;
    const tiers = [_]types.TierMode{.auto};
    try run_tier_cases(&tiers, &.{
        .{ .extra = "ASSUME TRUE \\/ x = 0", .st = pe, .exit = 150 },
        .{ .extra = "ASSUME x = 0 \\/ TRUE", .st = pe, .exit = 150 },
        .{ .extra = "ASSUME x = 0", .st = pe, .exit = 150 },
        .{ .extra = "ASSUME x' = x' \\/ TRUE", .st = pe, .exit = 150 },
        .{ .extra = "ASSUME []TRUE", .st = pe, .exit = 150 },
        .{ .extra = "Q == x >= 0\nASSUME TRUE \\/ Q", .st = pe, .exit = 150 },
        .{ .extra = "ASSUME \\A q \\in {} : x = q", .st = pe, .exit = 150 },
        .{ .extra = "ASSUME ENABLED Next", .st = pe, .exit = 150 },
        .{ .extra = "A(v) == TRUE\nASSUME A(x)", .st = .ok, .exit = 0 },
    });
}

test "ttla-030 (#716): primed operator application is not an assignment (exit 75)" {
    const tiers = [_]types.TierMode{ .auto, .force_general };
    try run_tier_cases(&tiers, &.{
        .{ .extra = "I(a) == a", .nxt = "x < 2 /\\ I(x)' = x + 1" },
        .{ .extra = "I(a) == a", .nxt = "x < 2 /\\ I(x)' \\in {x + 1}" },
        .{ .extra = "I(a) == a\nJ(b) == I(b)", .nxt = "x < 2 /\\ J(x)' = x + 1" },
        .{ .nxt = "x < 2 /\\ LET I(a) == a IN I(x)' = x + 1" },
        .{ .extra = "I(a, b) == b", .nxt = "I(1, x)' = x" },
        .{ .extra = "I(a) == a", .nxt = "I(x') = x" },
        .{ .extra = "I(a) == a", .nxt = "UNCHANGED I(x)" },
        .{ .extra = "I(a) == a", .inv = "ENABLED (I(x)' = x)" },
        .{ .extra = "I(a) == a + 0", .nxt = "x < 2 /\\ I(x)' = x + 1" },
        .{
            .extra = "I(a) == a",
            .nxt = "x < 2 /\\ x' = x + 1 /\\ I(x)' = x + 1",
            .st = .ok,
            .exit = 0,
        },
        .{ .extra = "Assign(v) == v' = v + 1", .nxt = "x < 2 /\\ Assign(x)", .st = .ok, .exit = 0 },
        .{ .extra = "U(v) == UNCHANGED v", .nxt = "U(x)", .st = .ok, .exit = 0 },
        .{ .extra = "V == x", .nxt = "x < 2 /\\ V' = x + 1", .st = .ok, .exit = 0 },
        .{ .extra = "P == x'", .nxt = "x < 2 /\\ P = x + 1", .st = .ok, .exit = 0 },
        .{ .extra = "V == x", .nxt = "UNCHANGED V", .st = .ok, .exit = 0 },
    });
}

test "ttla-031 (#717) & ttla-032 (#718): tuple vs record comparison and record field eagerness" {
    const tiers = [_]types.TierMode{ .auto, .force_general };
    try run_tier_cases(&tiers, &.{
        .{ .inv = "<<1>> # [a |-> 1]" },
        .{ .inv = "<<1>> = [a |-> 1]" },
        .{ .inv = "<<1>> # [i \\in {\"a\"} |-> 1]" },
        .{ .inv = "[i \\in {2} |-> 1] # [a |-> 1]" },
        .{ .nxt = "x < 2 /\\ <<1>> # [a |-> 1] /\\ x' = x + 1" },
        .{ .inv = "{<<1>>, [a |-> 1]} # {}" },
        .{ .inv = "<<1>> # [i \\in {2} |-> 1]", .st = .ok, .exit = 0 },
        .{ .inv = "[a |-> [i \\in {1} |-> <<1>>[2]], b |-> 5].b = 5" },
        .{ .inv = "[b |-> 5, a |-> [i \\in {1} |-> <<1>>[2]]].b = 5" },
        .{ .inv = "[a |-> DOMAIN [i \\in {1} |-> <<1>>[2]], b |-> 5].b = 5" },
        .{ .inv = "[a |-> {[i \\in {1} |-> <<1>>[2]]}, b |-> 5].b = 5" },
        .{
            .extra = "G(r) == r.b",
            .inv = "G([a |-> [i \\in {1} |-> <<1>>[2]], b |-> 5]) = 5",
        },
        .{ .nxt = "x < 2 /\\ x' = x + [a |-> [i \\in {1} |-> <<1>>[2]], b |-> 1].b" },
        .{ .inv = "[a |-> <<1>>[2], b |-> 5].b = 5" },
        .{
            .inv = "[a |-> [i \\in {1, 2} |-> <<1>>[i]], b |-> 5].a[1] = 1",
            .st = .ok,
            .exit = 0,
        },
        .{ .inv = "<<[i \\in {1} |-> <<1>>[2]], 5>>[2] = 5", .st = .ok, .exit = 0 },
        .{
            .extra = "F == [i \\in {1} |-> <<1>>[2]]",
            .inv = "Cardinality({{<<F>>}}) = 1",
        },
    });
}

test "ttla-034 (#720) & ttla-011 & tlx-028: empty-bound fold and tableau short-circuit" {
    const tiers = [_]types.TierMode{ .auto, .force_general };
    try run_tier_cases(&tiers, &.{
        .{ .prop = "(\\E q \\in {} : x = q) ~> (Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{
            .extra = "E == {}",
            .prop = "(\\E q \\in E : x = q) ~> (Head(<<>>) = x)",
            .st = .ok,
            .exit = 0,
        },
        .{ .prop = "(\\E q \\in {1} \\ {1} : x = q) ~> (Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{
            .prop = "(\\E q \\in {} : x = q) ~> (x = 1 /\\ Head(<<>>) = x)",
            .st = .ok,
            .exit = 0,
        },
        .{ .prop = "(\\E q \\in {} : <>(x = q)) ~> (Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{
            .prop = "(IF 1 = 2 THEN x = 1 ELSE FALSE) ~> (Head(<<>>) = x)",
            .st = .ok,
            .exit = 0,
        },
        .{
            .prop = "(\\E q \\in {} : x = q) => <>(Head(<<>>) = x)",
            .st = .tautology,
            .exit = 77,
        },
        .{ .prop = "(\\E q \\in {} : TRUE) ~> (Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{ .prop = "(\\E q \\in {} : x = q) ~> (x = 5)", .st = .ok, .exit = 0 },
        .{
            .extra = "P == Head(<<>>) = x\nQ == x >= 0",
            .prop = "(\\A q \\in {1, 2, 3} : <>P ~> Q) ~> Q",
            .st = .ok,
            .exit = 0,
        },
        .{
            .extra = "P == Head(<<>>) = x\nQ == x >= 0",
            .prop = "((<>[]<>[]<>P ~> Q) ~> FALSE) ~> Q",
            .st = .ok,
            .exit = 0,
        },
        .{ .extra = "P == Head(<<>>) = x\nQ == x >= 0", .prop = "<>P ~> Q", .st = .ok, .exit = 0 },
        .{
            .extra = "P == Head(<<>>) = x\nQ == x >= 0",
            .prop = "(P ~> FALSE) ~> Q",
            .st = .ok,
            .exit = 0,
        },
        .{ .extra = "P == Head(<<>>) = x\nQ == x >= 0", .prop = "P ~> Q" },
    });
    try run_box_leads_cases();
    try run_ttla_011_cases();
}

fn run_box_leads_cases() !void {
    const cases = [_]struct { prop: []const u8, st: Status, exit: u8 }{
        .{ .prop = "[]b ~> (Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{ .prop = "[]b ~> [](Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{ .prop = "[]b ~> <>(Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{ .prop = "[](x > x) ~> (Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{ .prop = "TRUE ~> ([]b ~> (Head(<<>>) = x))", .st = .ok, .exit = 0 },
        .{ .prop = "[]b => [](Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{ .prop = "[]b => <>(Head(<<>>) = x)", .st = .ok, .exit = 0 },
        .{ .prop = "[](b => (Head(<<>>) = x))", .st = .ok, .exit = 0 },
        .{ .prop = "[](b /\\ (Head(<<>>) = x)) ~> FALSE", .st = .ok, .exit = 0 },
        .{ .prop = "b ~> (Head(<<>>) = x)", .st = .runtime_error, .exit = 75 },
        .{ .prop = "<>b ~> (Head(<<>>) = x)", .st = .runtime_error, .exit = 75 },
        .{ .prop = "[](b => <>(Head(<<>>) = x))", .st = .runtime_error, .exit = 75 },
        .{ .prop = "[](x < 1) ~> (Head(<<>>) = x)", .st = .runtime_error, .exit = 75 },
        .{ .prop = "<>[]b => <>(Head(<<>>) = x)", .st = .runtime_error, .exit = 75 },
    };
    assert(cases.len == 14);
    assert(prop_cfg.len > 0);
    inline for (cases) |c| {
        const tla = "---- MODULE HBox ----\nEXTENDS Integers, Sequences\nVARIABLES x, b\n" ++
            "Init == x = 0 /\\ b = FALSE\nNext == x < 2 /\\ x' = x + 1 /\\ b' = FALSE\n" ++
            "Spec == Init /\\ [][Next]_<<x, b>>\nProp == " ++ c.prop ++ "\n====\n";
        try expect_text_exit(tla, prop_cfg, default_opts, c.st, c.exit);
    }
}

fn run_ttla_011_cases() !void {
    const cases = [_]struct { prop: []const u8, has_inv: bool, st: Status, exit: u8 }{
        .{ .prop = "FALSE ~> (P ~> FALSE)", .has_inv = false, .st = .ok, .exit = 0 },
        .{ .prop = "<>[]P", .has_inv = true, .st = .invariant, .exit = 12 },
        .{ .prop = "[]<>P", .has_inv = true, .st = .invariant, .exit = 12 },
        .{ .prop = "<>P", .has_inv = true, .st = .runtime_error, .exit = 75 },
    };
    assert(cases.len == 4);
    assert(prop_cfg.len > 0);
    inline for (cases) |c| {
        const tla = "---- MODULE H011 ----\nEXTENDS Integers\nVARIABLES x, y\n" ++
            "Init == x = 0 /\\ y = 0\nNext == x < 3 /\\ x' = x + 1 /\\ y' = <<x>>\n" ++
            "Spec == Init /\\ [][Next]_<<x, y>>\nInv == x > 0\nP == <<1, 2, 3>>[x] > 0\n" ++
            "Prop == " ++ c.prop ++ "\n====\n";
        const cfg = if (c.has_inv) prop_cfg ++ "INVARIANT Inv\n" else prop_cfg;
        try expect_text_exit(tla, cfg, default_opts, c.st, c.exit);
    }
}

test "ttla-035 (#721) & ttla-036 (#722): UNION order, mixed cup, and bounded Next split" {
    const tiers = [_]types.TierMode{ .auto, .force_general };
    try run_tier_cases(&tiers, &.{
        .{ .nxt = "UNCHANGED x", .inv = "<<1, UNION {Int, {1}}>>[1] = 1", .st = .ok, .exit = 0 },
        .{ .nxt = "UNCHANGED x", .inv = "<<1, UNION {{1}, Nat}>>[1] = 1", .st = .ok, .exit = 0 },
        .{ .nxt = "UNCHANGED x", .inv = "<<UNION {Int, {1}}>> # <<>>", .st = .ok, .exit = 0 },
        .{ .nxt = "UNCHANGED x", .inv = "<<1, UNION {{Int, {1}}}>>[1] = 1" },
        .{ .nxt = "UNCHANGED x", .inv = "[a |-> 1, b |-> UNION {{Int, {1}}}].a = 1" },
        .{ .nxt = "UNCHANGED x", .inv = "UNION {Int, {1}} # {}" },
        .{ .nxt = "UNCHANGED x", .inv = "1 \\in UNION {Int, {1}}" },
        .{ .nxt = "UNCHANGED x", .inv = "<<1, UNION {Int, Nat}>>[1] = 1", .st = .ok, .exit = 0 },
        .{ .nxt = "UNCHANGED x", .inv = "<<1, {Int, {1}}>>[1] = 1", .st = .ok, .exit = 0 },
        .{ .nxt = "UNCHANGED x", .inv = "LET U == UNION {Int, {1}} IN TRUE", .st = .ok, .exit = 0 },
        .{ .nxt = "UNCHANGED x", .inv = "({1} \\cup {\"a\"}) # {}" },
    });
    const pow = "RECURSIVE Pow(_)\n" ++
        "Pow(S) == IF S = {} THEN {{}}\n" ++
        "  ELSE LET e == CHOOSE y \\in S : TRUE\n" ++
        "           P == Pow(S \\ {e})\n" ++
        "       IN P \\cup {T \\cup {e} : T \\in P}";
    const tiers_all = [_]types.TierMode{ .auto, .force_general, .compare_tiers };
    try run_tier_cases(&tiers_all, &.{
        .{
            .extra = pow,
            .init = "x \\in {}",
            .nxt = "\\E p \\in Pow(1..22) : x' = Cardinality(p)",
            .use_spec = false,
            .st = .ok,
            .exit = 0,
        },
        .{
            .extra = pow,
            .init = "x = CHOOSE y \\in {1} : FALSE",
            .nxt = "\\E p \\in Pow(1..22) : x' = 1",
            .use_spec = false,
        },
        .{
            .extra = pow,
            .init = "x = 0",
            .nxt = "x > 5 /\\ \\E p \\in Pow(1..22) : x' = 1",
            .use_spec = false,
            .st = .ok,
            .exit = 0,
        },
        .{
            .extra = pow,
            .init = "x = 0",
            .nxt = "x > 5 /\\ x' \\in Pow(1..22)",
            .use_spec = false,
            .st = .ok,
            .exit = 0,
        },
        .{
            .extra = pow,
            .init = "x = 0",
            .nxt = "x > 5 /\\ x' = Cardinality(Pow(1..22))",
            .use_spec = false,
            .st = .ok,
            .exit = 0,
        },
        .{
            .extra = pow,
            .init = "x = 0",
            .nxt = "x > 5 /\\ \\E p \\in Pow(1..4) : x' = 1",
            .use_spec = false,
            .st = .ok,
            .exit = 0,
        },
        .{
            .extra = pow,
            .init = "x = 0",
            .nxt = "x > 5 /\\ \\E p \\in Pow(1..x + 17) : x' = 1",
            .use_spec = false,
            .st = .ok,
            .exit = 0,
        },
        .{
            .extra = pow,
            .init = "x = 0",
            .nxt = "x > 5 /\\ \\E p \\in SUBSET (1..22) : x' = 1",
            .use_spec = false,
            .st = .ok,
            .exit = 0,
        },
    });
}
