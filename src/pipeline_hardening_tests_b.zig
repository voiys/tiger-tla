//! Pipeline regression tests for model-checker-hardening issues #647/#648/#649/#684/#685/#688/#689
//! (ttla-020..ttla-028).
const std = @import("std");
const assert = std.debug.assert;
const core_tests = @import("pipeline_core_tests.zig");
const types = @import("types.zig");

const expect_text_exit = core_tests.expect_text_exit;
const Status = types.CheckStatus;
const default_opts: types.CheckOptions = .{ .workers = 1, .check_deadlock = false };
const prop_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
const inv_cfg = "SPECIFICATION Spec\nINVARIANT Inv\n";

fn prop_mod(comptime nxt: []const u8, comptime prop: []const u8) []const u8 {
    assert(nxt.len > 0);
    assert(prop.len > 0);
    return "---- MODULE HProp ----\nEXTENDS Integers\nVARIABLE x\n" ++
        "Init == x = 0\nNext == " ++ nxt ++ "\nSpec == Init /\\ [][Next]_x\n" ++
        "Prop == " ++ prop ++ "\n====\n";
}

fn inv_mod(
    comptime ext: []const u8,
    comptime init: []const u8,
    comptime inv: []const u8,
) []const u8 {
    assert(init.len > 0);
    assert(inv.len > 0);
    return "---- MODULE HInv ----\nEXTENDS " ++ ext ++ "\nVARIABLE x\n" ++
        "Init == " ++ init ++ "\nNext == UNCHANGED x\nSpec == Init /\\ [][Next]_x\n" ++
        "Inv == " ++ inv ++ "\n====\n";
}

const PropCase = struct { nxt: []const u8, prop: []const u8, st: Status, exit: u8 };
const InvCase = struct {
    ext: []const u8 = "Integers",
    init: []const u8 = "x = 0",
    inv: []const u8 = "TRUE",
    st: Status = .runtime_error,
    exit: u8 = 75,
};

fn run_prop_cases(comptime cases: []const PropCase) !void {
    assert(cases.len > 0);
    assert(prop_cfg.len > 0);
    inline for (cases) |c| {
        try expect_text_exit(prop_mod(c.nxt, c.prop), prop_cfg, default_opts, c.st, c.exit);
    }
}

fn run_inv_tier_cases(comptime cases: []const InvCase) !void {
    assert(cases.len > 0);
    assert(inv_cfg.len > 0);
    inline for ([_]types.TierMode{ .auto, .force_general }) |tm| {
        const o: types.CheckOptions = .{ .workers = 1, .check_deadlock = false, .tier_mode = tm };
        inline for (cases) |c| {
            try expect_text_exit(inv_mod(c.ext, c.init, c.inv), inv_cfg, o, c.st, c.exit);
        }
    }
}

test "ttla-020 (#647): initial tableau violation stops before successors with exit 12" {
    const n3 = "x < 3 /\\ x' = x + 1";
    const n_err = "x < 3 /\\ x' = <<1, 2>>[x + 1]";
    const iv = Status.invariant;
    try run_prop_cases(&.{
        .{ .nxt = n3, .prop = "IF x = 1 THEN <>(x = 5) ELSE FALSE", .st = iv, .exit = 12 },
        .{
            .nxt = n3,
            .prop = "IF x = 1 THEN <>(x > 0 /\\ <<>>[x] = 1) ELSE FALSE",
            .st = iv,
            .exit = 12,
        },
        .{
            .nxt = n3,
            .prop = "IF x = 1 THEN []<>(x > 0 /\\ <<>>[x] = 1) ELSE FALSE",
            .st = iv,
            .exit = 12,
        },
        .{
            .nxt = n3,
            .prop = "IF x = 1 THEN <>[](x < 2 \\/ <<>>[x] = 1) ELSE FALSE",
            .st = iv,
            .exit = 12,
        },
        .{ .nxt = n_err, .prop = "IF x = 1 THEN <>(x = 5) ELSE FALSE", .st = iv, .exit = 12 },
        .{
            .nxt = n3,
            .prop = "IF x = 0 THEN <>(x = 9) /\\ [](x < 2 \\/ <<1>>[x] = 1) ELSE FALSE",
            .st = .runtime_error,
            .exit = 75,
        },
    });
}

test "ttla-021 (#648) & ttla-022 (#649) & ttla-028 (#689): set comparison, fp, and filter errors" {
    try run_inv_tier_cases(&.{
        .{ .inv = "{1} \\in {Nat, {1}}" },
        .{ .inv = "[e \\in {Nat, {1}} |-> TRUE][{1}]" },
        .{ .inv = "[e \\in {Nat, {1}} |-> TRUE][Nat]", .st = .ok, .exit = 0 },
        .{ .inv = "1 \\in UNION {Int, {1}}" },
        .{ .inv = "-1 \\in UNION {Nat, {1}}" },
        .{ .inv = "UNION {Int, {1}} = Int" },
        .{ .init = "x = {[Int -> {3}]}" },
        .{ .init = "x = {Int}" },
        .{ .init = "x = {{Int}}" },
        .{ .init = "x = {Int, Nat}" },
        .{ .ext = "Integers, Sequences", .init = "x = {Seq({1})}" },
        .{ .init = "x = {STRING}" },
        .{ .inv = "x \\notin {y \\in {5} : <<1>>[2] = y}" },
        .{ .inv = "5 \\in {y \\in {5, 6} : y = 5 \\/ <<1>>[2] = y}" },
        .{ .inv = "LET S == {y \\in {5} : <<1>>[2] = y} IN x \\notin S" },
        .{ .inv = "x \\notin {y \\in Nat : y > 3 /\\ <<1>>[2] = y}", .st = .ok, .exit = 0 },
    });
}

test "ttla-023 (#684) & ttla-024 (#685): constant IF tautology and liveness atom precheck" {
    const n2 = "x < 2 /\\ x' = x + 1";
    const n_err = "x < 2 /\\ x' = <<1>>[x + 1]";
    const tt = Status.tautology;
    const re = Status.runtime_error;
    try run_prop_cases(&.{
        .{ .nxt = n2, .prop = "IF TRUE THEN TRUE ELSE <>(x = 1)", .st = tt, .exit = 77 },
        .{ .nxt = n2, .prop = "IF 1 = 1 THEN TRUE ELSE <>(x = 1)", .st = tt, .exit = 77 },
        .{ .nxt = n2, .prop = "IF FALSE THEN [](x < 1) ELSE TRUE", .st = tt, .exit = 77 },
        .{
            .nxt = n2,
            .prop = "(IF TRUE THEN TRUE ELSE <>(x = 1)) \\/ [](x = 1)",
            .st = tt,
            .exit = 77,
        },
        .{ .nxt = n_err, .prop = "IF TRUE THEN TRUE ELSE <>(x = 1)", .st = tt, .exit = 77 },
        .{ .nxt = n2, .prop = "IF TRUE THEN x = 0 \\/ x # 0 ELSE <>(x = 1)", .st = .ok, .exit = 0 },
        .{ .nxt = n2, .prop = "<>[][x' = x]_(<<1>>[2])", .st = re, .exit = 75 },
        .{ .nxt = n2, .prop = "<>[][x' = x]_(<<1>>[x + 1])", .st = re, .exit = 75 },
        .{ .nxt = n2, .prop = "<>(x = 0 \\/ <<1>>[x + 1] = 7)", .st = re, .exit = 75 },
        .{ .nxt = n2, .prop = "<>(x = 0) \\/ <>(<<1>>[x + 1] = 7)", .st = re, .exit = 75 },
        .{ .nxt = n2, .prop = "[]<>(x = 5) /\\ <>(<<1>>[x + 1] = 7)", .st = re, .exit = 75 },
        .{ .nxt = n2, .prop = "[]<><<x' = <<1>>[x + 1]>>_x", .st = re, .exit = 75 },
    });
    const wf_tla = "---- MODULE H24WF ----\nEXTENDS Integers\nVARIABLE x\n" ++
        "Init == x = 0\nNext == x < 2 /\\ x' = x + 1\n" ++
        "Spec == Init /\\ [][Next]_x /\\ WF_x(<<1>>[x + 1] = 1 /\\ x' = x + 1)\n" ++
        "Prop == <>(x = 0)\n====\n";
    try expect_text_exit(wf_tla, prop_cfg, default_opts, .runtime_error, 75);
}

test "ttla-027 (#688): earlier tableau predicate errors precede later invariant violations" {
    const cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\n";
    const re = Status.runtime_error;
    const iv = Status.invariant;
    const cases = [_]struct { inv: []const u8, prop: []const u8, st: Status, exit: u8 }{
        .{ .inv = "x < 2", .prop = "<>(<<1>>[x + 1] = 2)", .st = re, .exit = 75 },
        .{ .inv = "x < 2", .prop = "(x = 0) ~> (<<1>>[x + 1] = 2)", .st = re, .exit = 75 },
        .{ .inv = "x < 2", .prop = "(<<1>>[x + 1] = 1) ~> (x = 7)", .st = re, .exit = 75 },
        .{ .inv = "x < 2", .prop = "<>(x = 7) /\\ <>(<<1>>[x + 1] = 2)", .st = re, .exit = 75 },
        .{ .inv = "x < 2", .prop = "<>(x = 2) => <>(<<1>>[x + 1] = 2)", .st = re, .exit = 75 },
        .{ .inv = "x < 2", .prop = "[]<>(<<1>>[x + 1] = 2)", .st = iv, .exit = 12 },
        .{ .inv = "x < 1", .prop = "<>(<<1>>[x + 1] = 2)", .st = iv, .exit = 12 },
    };
    inline for (cases) |c| {
        const tla = "---- MODULE H27 ----\nEXTENDS Integers\nVARIABLE x\n" ++
            "Init == x = 0\nNext == x < 2 /\\ x' = x + 1\nSpec == Init /\\ [][Next]_x\n" ++
            "Inv == " ++ c.inv ++ "\nProp == " ++ c.prop ++ "\n====\n";
        try expect_text_exit(tla, cfg, default_opts, c.st, c.exit);
    }
}
