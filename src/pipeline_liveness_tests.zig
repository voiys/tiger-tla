//! End-to-end pipeline tests for quantifiers, temporal ops, INSTANCE, CommunityModules, VIEW,
//! and Wave 11A.
const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");
const testing = std.testing;
const core_tests = @import("pipeline_core_tests.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const check_path = core_tests.check_path;
const check_text = core_tests.check_text;
const expect_counts = core_tests.expect_counts;
const expect_text = core_tests.expect_text;
const expect_text_exit = core_tests.expect_text_exit;

test "pipeline: TLCGet(\"config\").deadlock follows CHECK_DEADLOCK (invariant and ASSUME)" {
    const tla =
        \\---- MODULE M ----
        \\EXTENDS TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\NoDeadlockCheck == TLCGet("config").deadlock = FALSE
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT NoDeadlockCheck\n";
    inline for (.{ types.TierMode.auto, types.TierMode.force_general }) |mode| {
        var off = check_text(tla, cfg ++ "CHECK_DEADLOCK FALSE\n", .{ .tier_mode = mode });
        defer off.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, off.status);
        try expect_counts(&off, 2, 1, 1);
        try expect_text(tla, cfg, .{ .tier_mode = mode }, .{ .status = .invariant });
    }
    const assume = "---- MODULE M ----\nEXTENDS TLC\n" ++
        "ASSUME TLCGet(\"config\").deadlock = FALSE /\\ TLCGet(\"config\").worker = 1\n====\n";
    var a_off = check_text(assume, "CHECK_DEADLOCK FALSE\n", .{});
    defer a_off.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, a_off.status);
    try expect_text_exit(assume, "\n", .{}, null, 10);
}

const quant_spec =
    \\---- MODULE Q ----
    \\EXTENDS Naturals
    \\VARIABLE pc
    \\vars == pc
    \\Procs == {1, 2}
    \\N == 2
    \\Init == pc = [p \in Procs |-> 0]
    \\Step(p) == pc[p] = 0 /\ pc' = [pc EXCEPT ![p] = 1]
    \\Fin == (\A p \in Procs : pc[p] = 1) /\ UNCHANGED vars
    \\Next == (\E p \in Procs : Step(p)) \/ Fin
    \\Done(p) == pc[p] = 1
    \\Spec == Init /\ [][Next]_vars /\ \A p \in Procs : WF_vars(Step(p))
    \\NoFair == Init /\ [][Next]_vars
    \\Live(p) == <>Done(p)
    \\Ev(F) == <>F
    \\AllDone == \A p \in Procs : <>Done(p)
    \\SomeDone == \E p \in Procs : <>Done(p)
    \\EmptyAll == (\A p \in {} : <>FALSE) => <>Done(1)
    \\EmptyEx == \E p \in {} : <>Done(p)
    \\Pairs == \A <<a, b>> \in {<<1, 2>>, <<2, 1>>} : <>(Done(a) /\ Done(b))
    \\Multi == \A a \in Procs, b \in Procs : <>(Done(a) /\ Done(b))
    \\BadTuple == \A <<a, b>> \in {<<1, 2, 3>>} : <>Done(a)
    \\IfProp == IF N = 2 THEN \A p \in Procs : Live(p) ELSE <>FALSE
    \\CaseProp == CASE N = 1 -> <>FALSE [] N = 2 -> Live(1) /\ Live(2)
    \\CaseOther == CASE N = 1 -> <>FALSE [] OTHER -> <>Done(1)
    \\LetProp == FALSE \/ (LET Q(p) == <>Done(p) IN \A p \in Procs : Q(p))
    \\LetBare == LET Q == <>Done(1) IN Q
    \\LetOr == LET Q == <>Done(1) IN FALSE \/ Q
    \\Wrap(F) == F
    \\WrapOr(F) == FALSE \/ F
    \\WrapProp == Wrap(<>Done(2))
    \\WrapOrProp == WrapOr(<>Done(2))
    \\ParamProp == Ev(Done(1)) /\ []Ev(Done(2))
    \\====
;

/// Checks `quant_spec` under `spec` with `props` on both tiers and expects `status`, with the
/// counts TLC v1.8.0 reports (6 / 4 / depth 3).
fn expect_quant(spec: []const u8, props: []const u8, status: types.CheckStatus) !void {
    assert(spec.len > 0);
    assert(props.len > 0);
    var buf: [256]u8 = undefined;
    const cfg = try std.fmt.bufPrint(&buf, "SPECIFICATION {s}\nPROPERTY {s}\n", .{ spec, props });
    for ([_]types.TierMode{ .auto, .force_general }) |mode| {
        var r = check_text(quant_spec, cfg, .{ .tier_mode = mode });
        defer r.deinit(testing.allocator);
        if (r.status != status) {
            std.debug.print("{s} ({t}): {?s}\n", .{ props, mode, r.message });
        }
        try testing.expectEqual(status, r.status);
        if (status != .runtime_error) try expect_counts(&r, 6, 4, 3);
    }
}

test "pipeline: bounded quantifiers around temporal formulas (\\A, \\E, empty, tuples)" {
    try expect_quant("Spec", "AllDone SomeDone Pairs Multi EmptyAll", .ok);
    try expect_quant("NoFair", "AllDone", .property);
    try expect_quant("NoFair", "SomeDone", .property);
    try expect_quant("NoFair", "EmptyAll", .property);
    try expect_quant("Spec", "EmptyEx", .property);
    try expect_quant("Spec", "BadTuple", .runtime_error);
    var r = check_text(quant_spec, "SPECIFICATION Spec\nPROPERTY BadTuple\n", .{});
    defer r.deinit(testing.allocator);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "tuple pattern") != null);
    try testing.expect(std.mem.indexOf(u8, r.message.?, "<<1, 2, 3>>") != null);
}

test "pipeline: IF, bare LET, temporal-arg ops pass; CASE around temporal fails like TLC" {
    try expect_quant("Spec", "IfProp LetProp LetBare LetOr WrapProp WrapOrProp ParamProp", .ok);
    try expect_quant("NoFair", "IfProp", .property);
    try expect_quant("NoFair", "LetProp", .property);
    try expect_quant("NoFair", "LetBare", .property);
    try expect_quant("NoFair", "LetOr", .property);
    try expect_quant("NoFair", "WrapProp", .property);
    try expect_quant("NoFair", "WrapOrProp", .property);
    try expect_quant("NoFair", "ParamProp", .property);
    for ([_][]const u8{ "CaseProp", "CaseOther" }) |prop| {
        try expect_quant("Spec", prop, .runtime_error);
        var buf: [96]u8 = undefined;
        const cfg = try std.fmt.bufPrint(&buf, "SPECIFICATION Spec\nPROPERTY {s}\n", .{prop});
        var r = check_text(quant_spec, cfg, .{});
        defer r.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 255), r.exit_code());
        try testing.expect(
            std.mem.indexOf(u8, r.message.?, "TLC cannot handle the temporal formula") != null,
        );
    }
}

test "pipeline: action property violation exits 13 (matching Java TLC EC 2112)" {
    const tla =
        \\---- MODULE ActProp ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Prop == [][x' = x]_x
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n";
    for ([_]types.TierMode{ .auto, .force_general }) |mode| {
        var r = check_text(tla, cfg, .{ .tier_mode = mode });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.action_property, r.status);
        try testing.expectEqual(@as(u8, 13), r.exit_code());
        try expect_counts(&r, 2, 2, 2);
    }
}

test "pipeline: ENABLED and WF under INSTANCE expression substitutions (c \\div 2, vrootBar)" {
    const gpa = testing.allocator;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("AbsExpr.tla",
        \\---- MODULE AbsExpr ----
        \\EXTENDS Naturals
        \\VARIABLE n, vroot
        \\Init == n = 0 /\ vroot = 1
        \\Inc == n < 2 /\ n' = n + 1 /\ UNCHANGED vroot
        \\Swap == n' = vroot /\ vroot' = n
        \\SelfRead == n < 2 /\ n' = n + 1 /\ n' > 0 /\ UNCHANGED vroot
        \\Spec == Init /\ [][Inc]_<<n, vroot>> /\ WF_<<n, vroot>>(Inc)
        \\EnInc == ENABLED <<Inc>>_<<n, vroot>>
        \\EnSwap == ENABLED <<Swap>>_<<n, vroot>>
        \\EnSelf == ENABLED SelfRead
        \\====
    );
    try tio.write_file("ImplExpr.tla",
        \\---- MODULE ImplExpr ----
        \\EXTENDS Naturals
        \\VARIABLE c, d
        \\vrootBar == d - 1
        \\Init == c = 0 /\ d = 2
        \\Up == c < 4 /\ c' = c + 1 /\ d' = d
        \\Next == Up \/ (c = 4 /\ UNCHANGED <<c, d>>)
        \\Spec == Init /\ [][Next]_<<c, d>> /\ WF_<<c, d>>(Up)
        \\Lazy == Init /\ [][Next]_<<c, d>>
        \\M == INSTANCE AbsExpr WITH n <- c \div 2, vroot <- vrootBar
        \\Refinement == M!Spec
        \\Inv == /\ M!EnInc <=> (c \div 2 < 2)
        \\       /\ M!EnSwap <=> (c \div 2 # d - 1)
        \\       /\ M!EnSelf <=> (c \div 2 < 2)
        \\BadOut == ENABLED M!Inc
        \\====
    );
    const path = try tio.join(gpa, "ImplExpr.tla");
    defer gpa.free(path);
    const cases = [_]struct { cfg: []const u8, status: types.CheckStatus }{
        .{ .cfg = "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Refinement\n", .status = .ok },
        .{ .cfg = "SPECIFICATION Lazy\nPROPERTY Refinement\n", .status = .property },
        .{ .cfg = "SPECIFICATION Spec\nINVARIANT BadOut\n", .status = .runtime_error },
    };
    for (cases) |tc| {
        try tio.write_file("ImplExpr.cfg", tc.cfg);
        for ([_]types.TierMode{ .auto, .force_general }) |mode| {
            var r = check_path(path, .{ .tier_mode = mode });
            defer r.deinit(gpa);
            try testing.expectEqual(tc.status, r.status);
            if (tc.status != .runtime_error) try expect_counts(&r, 6, 5, 5);
        }
    }
}

test "pipeline: a named INSTANCE refinement property (Refinement == M!Spec)" {
    const gpa = testing.allocator;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("Abs.tla",
        \\---- MODULE Abs ----
        \\EXTENDS Naturals
        \\VARIABLE n
        \\Init == n = 0
        \\Next == n < 3 /\ n' = n + 1
        \\Spec == Init /\ [][Next]_n /\ WF_n(Next)
        \\====
    );
    try tio.write_file("Impl.tla",
        \\---- MODULE Impl ----
        \\EXTENDS Naturals
        \\VARIABLE c
        \\Init == c = 0
        \\Up == c < 3 /\ c' = c + 1
        \\Next == Up \/ (c = 3 /\ UNCHANGED c)
        \\Spec == Init /\ [][Next]_c /\ WF_c(Up)
        \\Lazy == Init /\ [][Next]_c
        \\M == INSTANCE Abs WITH n <- c
        \\Refinement == M!Spec
        \\====
    );
    const path = try tio.join(gpa, "Impl.tla");
    defer gpa.free(path);
    const specs = [_][]const u8{ "Spec", "Lazy" };
    const want = [_]types.CheckStatus{ .ok, .property };
    for (specs, want) |spec, status| {
        var buf: [64]u8 = undefined;
        const cfg = try std.fmt.bufPrint(&buf, "SPECIFICATION {s}\nPROPERTY Refinement\n", .{spec});
        try tio.write_file("Impl.cfg", cfg);
        for ([_]types.TierMode{ .auto, .force_general }) |mode| {
            var r = check_path(path, .{ .tier_mode = mode });
            defer r.deinit(gpa);
            try testing.expectEqual(status, r.status);
            try expect_counts(&r, 5, 4, 4);
        }
    }
}

test "pipeline: nested lazy set_filter membership and SequencesExt!BoundedSeq" {
    const tla =
        \\---- MODULE NestedFilter ----
        \\EXTENDS Naturals, Sequences, SequencesExt, FiniteSets
        \\Pos == {n \in Nat : n > 0}
        \\Small == {n \in Nat : n < 5}
        \\SmallPos == {n \in Pos : n < 5}
        \\BigOrSmall == {n \in Nat : n > 10} \cup {n \in Nat : n < 3}
        \\PosNoThree == Pos \ {n \in Nat : n = 3}
        \\NestPred == {f \in [{1} -> Nat] : f \in [{1} -> Pos]}
        \\FPos == [x \in Pos |-> x + 10]
        \\ASSUME [j \in {1, 2} |-> j] \in [{1, 2} -> Pos]
        \\ASSUME ~([j \in {1, 2} |-> j - 1] \in [{1, 2} -> Pos])
        \\ASSUME {1, 2, 3} \in SUBSET Pos
        \\ASSUME ~({0, 1} \in SUBSET Pos)
        \\ASSUME [a |-> 2] \in [a : Pos]
        \\ASSUME ~([a |-> 0] \in [a : Pos])
        \\ASSUME <<2, 3>> \in Pos \X Small
        \\ASSUME ~(<<0, 3>> \in Pos \X Small)
        \\ASSUME <<1, 2, 3>> \in Seq(Pos)
        \\ASSUME ~(<<1, 0>> \in Seq(Pos))
        \\ASSUME 3 \in SmallPos /\ ~(0 \in SmallPos) /\ ~(5 \in SmallPos)
        \\ASSUME 2 \in BigOrSmall /\ 12 \in BigOrSmall /\ ~(5 \in BigOrSmall)
        \\ASSUME 2 \in PosNoThree /\ ~(3 \in PosNoThree) /\ ~(0 \in PosNoThree)
        \\ASSUME [k \in {1} |-> 2] \in NestPred /\ ~([k \in {1} |-> 0] \in NestPred)
        \\ASSUME {1, 2} \subseteq Pos /\ ~({0, 1} \subseteq Pos)
        \\ASSUME {[k \in {1} |-> 2]} \subseteq [{1} -> Pos]
        \\ASSUME FPos[5] = 15
        \\ASSUME BoundedSeq({1, 2}, 2) =
        \\  {<<>>, <<1>>, <<2>>, <<1, 1>>, <<1, 2>>, <<2, 1>>, <<2, 2>>}
        \\====
    ;
    var ok = check_text(tla, "\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    try expect_counts(&ok, 0, 0, 0);
    const bad = "---- MODULE BadDom ----\nEXTENDS Naturals\n" ++
        "F == [x \\in {n \\in Nat : n > 0} |-> x + 1]\nASSUME F[0] = 1\n====\n";
    try expect_text_exit(bad, "\n", .{}, .assumption, 10);
}

test "pipeline: bundled CommunityModules and their native overrides agree with TLC" {
    // Every ASSUME below also holds in TLC 1.8.0 with CommunityModules-deps.jar.
    const graphs =
        \\---- MODULE W7 ----
        \\EXTENDS Naturals, Sequences, TLC, Bitwise, IOUtils, SVG, Graphs, DyadicRationals, Json
        \\G == [node |-> {1, 2, 3}, edge |-> {<<1, 2>>, <<2, 3>>, <<3, 1>>}]
        \\H == [node |-> {1, 2, 3}, edge |-> {<<1, 2>>, <<2, 2>>, <<4, 1>>}]
        \\ASSUME Not(5) = 2 /\ Not(0) = 0 /\ Not(8) = 7 /\ (6 & 3) = 2 /\ (6 | 3) = 7
        \\ASSUME (6 ^^ 3) = 5 /\ shiftR(8, 2) = 2 /\ shiftR(8, 32) = 8
        \\ASSUME atoi("42") = 42 /\ atoi("-7") = -7 /\ atoi("+3") = 3
        \\ASSUME IsStronglyConnected(G) /\ ~IsStronglyConnected(H)
        \\ASSUME ~AreConnectedIn(1, 3, H) /\ AreConnectedIn(1, 2, H) /\ AreConnectedIn(3, 2, G)
        \\ASSUME ~AreConnectedIn(4, 1, H) /\ AreConnectedIn(2, 2, H)
        \\ASSUME SimplePath(H) = {<<1>>, <<2>>, <<3>>, <<1, 2>>}
        \\ASSUME Half(One) = [num |-> 1, den |-> 2] /\ Add(Half(One), Half(One)) = One
        \\ASSUME SVGElemToString(Group(<<>>, ("stroke_width" :> "2"))) = "<g stroke-width='2'></g>"
        \\ASSUME SVGElemToString(Group(<<Text(0, 1, "<<a>>", <<>>)>>, <<>>))
        \\       = "<g><text x='0' y='1'>&lt;&lt;a&gt;&gt;</text></g>"
        \\ASSUME PointOnLine([x |-> 0, y |-> 0], [x |-> 10, y |-> 5], 2) = [x |-> 5, y |-> 2]
        \\ASSUME NodeOfRingNetwork(10, 10, 5, 0, 4) = [x |-> 15, y |-> 10]
        \\ASSUME NodeOfRingNetwork(10, 10, 5, 1, 4) = [x |-> 10, y |-> 15]
        \\ASSUME ToJson([a |-> <<1, "b">>, c |-> TRUE]) = "{\"a\":[1,\"b\"],\"c\":true}"
        \\ASSUME zeroPadN(7, 3) = "007"
        \\====
    ;
    var a = check_text(graphs, "CHECK_DEADLOCK FALSE\n", .{});
    defer a.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, a.status);
    const undirected =
        \\---- MODULE U7 ----
        \\EXTENDS UndirectedGraphs, TLCExt, Randomization, FiniteSets
        \\U == [node |-> {1, 2, 3, 4}, edge |-> {{1, 2}, {3}, {2, 5}}]
        \\ASSUME ConnectedComponents(U) = {{1, 2}, {3}, {4}}
        \\ASSUME AreConnectedIn(2, 1, U) /\ ~AreConnectedIn(1, 3, U)
        \\ASSUME SimplePath(U) = {<<1>>, <<2>>, <<3>>, <<4>>, <<1, 2>>, <<2, 1>>}
        \\ASSUME ~IsStronglyConnected(U)
        \\ASSUME TLCNoOp(3) = 3 /\ TLCDefer(TRUE)
        \\ASSUME TLCGetOrDefault(42, "d") = "d"
        \\ASSUME AssertEq(1, 1)
        \\ASSUME Cardinality(RandomSubset(2, {1, 2, 3})) = 2
        \\ASSUME RandomSubset(2, {1, 2, 3}) \subseteq {1, 2, 3}
        \\ASSUME ToTrace(CounterExample) = <<>>
        \\====
    ;
    var b = check_text(undirected, "CHECK_DEADLOCK FALSE\n", .{});
    defer b.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, b.status);
    try expect_text("---- MODULE M ----\nEXTENDS NoSuchModule\n====\n", "\n", .{}, .{
        .status = .parse_error,
    });
}

test "pipeline: IOUtils, CSV and Json read and write files as TLC does" {
    if (!builtin.os.tag.isDarwin() and builtin.os.tag != .linux) {
        return error.SkipZigTest;
    }
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const dir = try tio.dir_path(testing.allocator);
    defer testing.allocator.free(dir);
    const spec = try std.fmt.allocPrint(testing.allocator,
        \\---- MODULE IO7 ----
        \\EXTENDS TLC, IOUtils, CSV, Json, Sequences
        \\D == "{s}"
        \\F == D \o "/w7.txt"
        \\Txt == [format |-> "TXT", charset |-> "UTF-8"]
        \\ASSUME Serialize("hello", F, [format |-> "TXT", charset |-> "UTF-8",
        \\           openOptions |-> <<"WRITE", "CREATE", "TRUNCATE_EXISTING">>]).exitValue = 0
        \\ASSUME Deserialize(F, Txt) = [exitValue |-> 0, stdout |-> "hello", stderr |-> ""]
        \\ASSUME Serialize("!", F, [format |-> "TXT", charset |-> "UTF-8",
        \\           openOptions |-> <<"APPEND">>]).exitValue = 0
        \\ASSUME Deserialize(F, Txt).stdout = "hello!"
        \\ASSUME Deserialize(D \o "/missing.txt", Txt).exitValue = 1
        \\C == D \o "/w7.csv"
        \\ASSUME CSVRecords(C) = 0
        \\ASSUME CSVWrite("%1$s#%2$s", <<"a", 3>>, C) /\ CSVWrite("x%%", <<>>, C)
        \\ASSUME CSVRecords(C) = 2
        \\ASSUME CSVRead(<<"c">>, "#", D \o "/none.csv") = <<>>
        \\J == D \o "/w7.json"
        \\ASSUME JsonSerialize(J, [a |-> <<1, 2>>, b |-> "s\n"])
        \\ASSUME JsonDeserialize(J) = [a |-> <<1, 2>>, b |-> "s\n"]
        \\ASSUME ndJsonSerialize(J, <<1, [k |-> TRUE], <<>>>>)
        \\ASSUME ndJsonDeserialize(J) = <<1, [k |-> TRUE], <<>>>>
        \\ASSUME IOExec(<<"/bin/sh", "-c", "printf hi; exit 3">>) =
        \\       [exitValue |-> 3, stdout |-> "hi", stderr |-> ""]
        \\ASSUME IOExecTemplate(<<"/bin/sh", "-c", "printf %s-%1$s">>, <<"yo">>).stdout = "yo-yo"
        \\ASSUME IOEnvExec([W7VAR |-> "v"], <<"/bin/sh", "-c", "printf $W7VAR">>).stdout = "v"
        \\ASSUME "PATH" \in DOMAIN IOEnv
        \\====
    , .{dir});
    defer testing.allocator.free(spec);
    var r = check_text(spec, "CHECK_DEADLOCK FALSE\n", .{});
    defer r.deinit(testing.allocator);
    if (r.status != .ok) std.debug.print("{s}\n", .{r.message orelse ""});
    try testing.expectEqual(types.CheckStatus.ok, r.status);
}

test "pipeline: liveness under VIEW checks actions on the successor TLC keeps" {
    // TLC: no violation for either property (state predicates hold on the state that first
    // reached a VIEW class, actions are checked on the actual successor).
    const tla =
        \\---- MODULE VL ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\vars == <<x, y>>
        \\Init == x = 0 /\ y = 0
        \\Next == x' = (x + 1) % 3 /\ y' = y + 1
        \\Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
        \\View == x
        \\Grows == <>[][y' > y]_y
        \\Back == []<>(y = 0)
        \\Stuck == <>[](x = 0)
        \\====
    ;
    const cfgs = [_][]const u8{
        "SPECIFICATION Spec\nVIEW View\nPROPERTY Grows\n",
        "SPECIFICATION Spec\nVIEW View\nPROPERTY Back\n",
    };
    for (cfgs) |cfg| {
        try expect_text(tla, cfg, .{}, .{ .generated = 4, .distinct = 3, .depth = 3 });
    }
    // TLC: "Temporal property Stuck was violated." (exit 13).
    try expect_text_exit(
        tla,
        "SPECIFICATION Spec\nVIEW View\nPROPERTY Stuck\n",
        .{},
        .property,
        13,
    );
}

test "pipeline: Wave 11A K1/K2/K3/K4/K12 overrides, op tables, TLCCache and TLCGet" {
    const tla =
        \\---- MODULE K1234 ----
        \\EXTENDS Naturals, TLC, TLCExt
        \\CONSTANT F(_)
        \\VARIABLE x
        \\BaseInit == x = 0
        \\OverInit == x = F(1)
        \\Next == x < 3 /\ x' = x + 1
        \\C == TLCCache(x + 10, {})
        \\Inv == C = x + 10 /\ TLCGet("level") >= 1 /\ TLCGet("distinct") >= 1
        \\P1 == TLCGet("diameter") = 3
        \\P2 == TLCGet("stats").distinct = 3
        \\====
    ;
    const cfg =
        \\INIT BaseInit
        \\NEXT Next
        \\CONSTANT BaseInit <- OverInit
        \\CONSTANT F(0) = 0 F(1) = 1
        \\INVARIANT Inv
        \\POSTCONDITIONS P1 P2
        \\CHECK_DEADLOCK FALSE
    ;
    try expect_text(tla, cfg, .{}, .{ .generated = 3, .distinct = 3, .depth = 3 });
}

test "pipeline: Wave 11A K7/K8/K9 typed model values, JSON 1..n, tautology and exit codes" {
    const tla =
        \\---- MODULE K789 ----
        \\EXTENDS Naturals, Sequences, TLC, Json
        \\CONSTANTS A_1, B_1
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 1 /\ x' = x + 1
        \\Spec == Init /\ [][Next]_x
        \\InvJson == ToJsonObject([i \in 1..2 |-> i * 10]) = "[10,20]"
        \\InvAssert == Assert(x = 0, "boom")
        \\InvType == A_1 = B_1
        \\TautDirect == TRUE \/ [](x = 0)
        \\TautTemp == <>TRUE => <>[]TRUE
        \\====
    ;
    var ok = check_text(tla, "SPECIFICATION Spec\nCONSTANT A_1=A_1 B_1=B_1\nINVARIANT InvJson\n" ++
        "PROPERTY TautTemp\nCHECK_DEADLOCK FALSE\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    var asrt = check_text(tla, "INIT Init\nNEXT Next\nCONSTANT A_1=A_1 B_1=B_1\n" ++
        "INVARIANT InvAssert\nCHECK_DEADLOCK FALSE\n", .{});
    defer asrt.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 14), asrt.exit_code());
    var taut = check_text(tla, "SPECIFICATION Spec\nCONSTANT A_1=A_1 B_1=B_1\n" ++
        "PROPERTY TautDirect\nCHECK_DEADLOCK FALSE\n", .{});
    defer taut.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 77), taut.exit_code());
    try expect_text_exit(tla, "INIT Init\nNEXT Next\nCONSTANT A_1=A_1 B_1=B_1\n" ++
        "INVARIANT InvType\nCHECK_DEADLOCK FALSE\n", .{}, null, 75);
}

test "pipeline: Wave 11A K10/K13 lexer, subexpr selectors, safety temporal and symmetry liveness" {
    const tla =
        \\---- MODULE K1013 ----
        \\EXTENDS Naturals, TLC, FiniteSets
        \\CONSTANT S
        \\VARIABLE x
        \\a \odot b == a + b
        \\DefCase == CASE 1 -> 10 [] OTHER -> 20
        \\DefRec == [k |-> 5].k
        \\DefEE == \EE u, v : u = 1 /\ v = 2
        \\THEOREM Thm == \A y \in {1, 2} : y > 0
        \\ASSUME (2 \odot 3) = 5 /\ DefCase!1!<< = 1 /\ DefCase!2!>> = 20
        \\ASSUME DefRec!2 = "k" /\ DefEE!(7, 8)!1!1 = 7 /\ Thm!:
        \\Init == x \inS
        \\Next == x' \in S
        \\Spec == Init /\ [][Next]_x
        \\Sym == Permutations(S)
        \\Safe == [](x \in S)
        \\LeadFalse == <>(x = "c")
        \\====
    ;
    const cfg_ok = "SPECIFICATION Spec\nCONSTANT S = {a, b}\nSYMMETRY Sym\nPROPERTY Safe\n";
    var ok = check_text(tla, cfg_ok, .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ok.status);
    const cfg_bad = "SPECIFICATION Spec\nCONSTANT S = {a, b}\nPROPERTY LeadFalse\n";
    var bad = check_text(tla, cfg_bad, .{});
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 13), bad.exit_code());
    try expect_counts(&bad, 6, 2, 1);
}

test "pipeline: Wave 11A K14 raw sets, lazy kSubset, VIEW lazy values and IODeserialize VOS" {
    const tla =
        \\---- MODULE K14 ----
        \\EXTENDS Naturals, FiniteSets, FiniteSetsExt, TLC, IOUtils
        \\VARIABLES w, v, i
        \\ASSUME 1 \in {1, "a"} /\ IsFiniteSet({1, "a"}) /\ Cardinality([Nat -> {0}]) = 1
        \\ASSUME Cardinality(kSubset(999999, 1..1000000)) = 1000000
        \\ASSUME kSubset(31, 1..64) # SUBSET (1..64)
        \\Init == w = SUBSET {0, 1} /\ v = {x \in w : 0 \notin x} /\ i = 0
        \\        /\ TLCSet(1, [y \in {1} |-> {1, "a"}])
        \\Next == i < 2 /\ i' = i + 1 /\ UNCHANGED <<w, v>>
        \\View == <<w, i>>
        \\Inv == \A x \in v : 0 \notin x
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_text(tla, cfg, .{}, .{ .generated = 3, .distinct = 3, .depth = 3 });
}

fn expect_safety_par_parity(tla: []const u8, cfg: []const u8, want: types.CheckStatus) !void {
    var r1 = check_text(tla, cfg, .{ .workers = 1, .tier_mode = .force_general });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(want, r1.status);
    for ([_]u32{ 4, 8 }) |w| {
        var rw = check_text(tla, cfg, .{ .workers = w, .tier_mode = .force_general });
        defer rw.deinit(testing.allocator);
        try testing.expectEqual(r1.status, rw.status);
        try testing.expectEqual(r1.exit_code(), rw.exit_code());
        try testing.expectEqual(r1.safety_temporal, rw.safety_temporal);
        try testing.expectEqual(r1.initial_violation, rw.initial_violation);
        if (r1.violated_name) |vn| {
            try testing.expectEqualStrings(vn, rw.violated_name.?);
        } else {
            try testing.expect(rw.violated_name == null);
        }
        if (want == .ok) {
            try testing.expectEqual(r1.distinct, rw.distinct);
            try testing.expectEqual(r1.depth, rw.depth);
        } else if (want == .invariant) {
            try testing.expectEqual(r1.trace_text != null, rw.trace_text != null);
            const c1 = std.mem.count(u8, r1.trace_text.?, "\nState ");
            const cw = std.mem.count(u8, rw.trace_text.?, "\nState ");
            try testing.expectEqual(c1, cw);
        } else if (r1.message) |m1| {
            try testing.expectEqualStrings(m1, rw.message.?);
        }
    }
}

test "T437: parallel online safety monitor 1w == 4w == 8w (pass, mid-BFS fail, eval fail, impure)" {
    const base_tla =
        \\---- MODULE ParSafety ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, s
        \\Init == x \in 0..255 /\ s = 0
        \\Next == s < 3 /\ s' = s + 1 /\ x' = x
        \\OkSafe == [](s = 0 => [](x < 300))
        \\BadSafe == [](s = 0 => [](~(x = 123 /\ s = 2)))
        \\EvalFailSafe == [](s = 0 => [](IF x = 77 /\ s = 2 THEN 1 \div 0 = 0 ELSE TRUE))
        \\ImpureSafe == [](s = 0 => [](TLCGet("distinct") >= 0))
        \\====
    ;
    const base_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    try expect_safety_par_parity(base_tla, base_cfg ++ "PROPERTY OkSafe\n", .ok);
    try expect_safety_par_parity(base_tla, base_cfg ++ "PROPERTY BadSafe\n", .invariant);
    try expect_safety_par_parity(base_tla, base_cfg ++ "PROPERTY EvalFailSafe\n", .runtime_error);
    try expect_safety_par_parity(base_tla, base_cfg ++ "PROPERTY ImpureSafe\n", .ok);

    // Verify BadSafe reports safety_temporal = true and exact 3-state shortest trace across 1/4/8w.
    for ([_]u32{ 1, 4, 8 }) |w| {
        var r = check_text(
            base_tla,
            base_cfg ++ "PROPERTY BadSafe\n",
            .{ .workers = w, .tier_mode = .force_general },
        );
        defer r.deinit(testing.allocator);
        try testing.expect(r.safety_temporal);
        try testing.expect(!r.initial_violation);
        try testing.expectEqualStrings("BadSafe", r.violated_name.?);
        try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 3:") != null);
        try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 4:") == null);
    }
}

test "T437: parallel online safety monitor skips post-BFS SafetyMonitor on pure pass" {
    const tla =
        \\---- MODULE ParSafetySkip ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..127 /\ s = 0
        \\Next == s < 3 /\ s' = s + 1 /\ x' = x
        \\OkSafe == [](s = 0 => [](x < 200))
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nPROPERTY OkSafe\n";
    const pipe_base = @import("pipeline_base.zig");
    const pipe_load = @import("pipeline_load.zig");
    const pipe_lowered = @import("pipeline_lowered.zig");
    const pipe_live_hooks = @import("pipeline_live_hooks.zig");
    const general_bfs = @import("general_bfs.zig");
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("ParSafetySkip.tla", tla);
    try tio.write_file("ParSafetySkip.cfg", cfg);
    const path = try tio.join(testing.allocator, "ParSafetySkip.tla");
    defer testing.allocator.free(path);
    var m = try pipe_base.Model.create(testing.allocator);
    defer m.destroy(testing.allocator);
    const opts: types.CheckOptions = .{
        .workers = 4,
        .record_graph = true,
        .check_deadlock = false,
        .tier_mode = .force_general,
    };
    const prep = try pipe_load.prepare_file_env(
        testing.allocator,
        testing.io,
        m,
        path,
        null,
        opts,
        false,
    );
    try testing.expect(prep == null);
    const run: pipe_lowered.Run = .{
        .gpa = testing.allocator,
        .io = testing.io,
        .env = &m.env,
        .enabled = &m.enabled,
        .opts = opts,
    };
    var low: pipe_lowered.Lowered = undefined;
    var has_low = false;
    defer if (has_low) low.deinit(testing.allocator);
    const pre = try pipe_lowered.prepare_lowered(run, &low, &has_low);
    try testing.expect(pre == null and has_low and low.norm.branch_count() == 0);
    var hctx: pipe_live_hooks.LiveHooksCtx = .{ .run = run, .low = &low };
    defer hctx.deinit();
    try hctx.init_par_safety();
    try testing.expect(hctx.par_safety != null);
    const hooks = hctx.hooks();
    try testing.expect(hooks.on_step_fn == null);
    try testing.expect(hooks.on_level_commit_fn != null);
    try testing.expect(hooks.periodic_live_fn == null);
    var graph = types.CsrGraph.init_empty();
    defer graph.deinit(testing.allocator);
    var rows: std.ArrayList(u32) = .empty;
    defer rows.deinit(testing.allocator);
    var pg: general_bfs.PackedGraph = .empty;
    defer pg.deinit(testing.allocator);
    var r = try general_bfs.run_general_bfs_packed(
        testing.allocator,
        &m.env,
        opts,
        &graph,
        &rows,
        &pg,
        hooks,
    );
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expect(pg.active());
    try testing.expect(hctx.safety_mon_done());
}

test "T437-2: StaleLiveJit schema demotion preserves 1w == 4w on SafeBad and SafeP" {
    const tla =
        \\---- MODULE StaleLiveJit ----
        \\EXTENDS Naturals
        \\VARIABLES m, y, x, s
        \\Init == m = [a |-> 0, b |-> 0] /\ y = [p |-> 0, q |-> 0] /\ x \in 3..514 /\ s = 0
        \\Next ==
        \\  \/ (s = 0 /\ s' = 1 /\ m' = m /\ y' = y /\ x' = x)
        \\  \/ (s = 1 /\ s' = 2 /\ m' = [a |-> 0, b |-> 0, c |-> 1] /\ y' = y /\ x' = x)
        \\SafeBad == [](s = 0 => [](~(x = 123 /\ s = 2)))
        \\SafeP == [](s = 0 => [](s = 2 => x /= 2))
        \\====
    ;
    const base_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    try expect_safety_par_parity(tla, base_cfg ++ "PROPERTY SafeBad\n", .invariant);
    try expect_safety_par_parity(tla, base_cfg ++ "PROPERTY SafeP\n", .ok);
}

test "T437-2: deferred ParSafetyMonitor hits match 1w priority over lvl+1 failures" {
    const tla =
        \\---- MODULE DeferPrio ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\InitSingle == x = 0 /\ s = 0
        \\Next1 == s < 1 /\ s' = s + 1 /\ x' = x
        \\Next2 == s < 2 /\ s' = s + 1 /\ x' = x
        \\NextFan == s = 0 /\ x' \in 0..63 /\ s' = 1
        \\NextErr ==
        \\  \/ (s = 0 /\ s' = 1 /\ x' = x)
        \\  \/ (s = 1 /\ (1 \div 0 = 0) /\ s' = 2 /\ x' = x)
        \\Inv == s < 2
        \\SafeL1 == [](s = 0 => [](s < 1))
        \\SafeInit == [](s = 0 => [](s > 0))
        \\====
    ;
    const base = "INIT Init\n";
    try expect_safety_par_parity(
        tla,
        base ++ "NEXT Next1\nCHECK_DEADLOCK TRUE\nPROPERTY SafeL1\n",
        .deadlock,
    );
    try expect_safety_par_parity(
        tla,
        base ++ "NEXT Next2\nCHECK_DEADLOCK FALSE\nINVARIANT Inv\nPROPERTY SafeL1\n",
        .invariant,
    );
    var r_inv = check_text(
        tla,
        base ++ "NEXT Next2\nCHECK_DEADLOCK FALSE\nINVARIANT Inv\nPROPERTY SafeL1\n",
        .{ .workers = 4, .tier_mode = .force_general },
    );
    defer r_inv.deinit(testing.allocator);
    try testing.expectEqualStrings("Inv", r_inv.violated_name.?);
    try testing.expectEqual(@as(u32, 3), r_inv.depth);
    try expect_safety_par_parity(
        tla,
        base ++ "NEXT NextErr\nCHECK_DEADLOCK FALSE\nPROPERTY SafeL1\n",
        .runtime_error,
    );
    try expect_safety_par_parity(
        tla,
        "INIT InitSingle\nNEXT NextFan\nCHECK_DEADLOCK TRUE\nPROPERTY SafeInit\n",
        .deadlock,
    );
}

test "T437-2: prefix EvalFailed beats lvl+1 Inv; unreachable EvalFailed passes" {
    const tla =
        \\---- MODULE EvalFailPrio ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\Next == s < 2 /\ s' = s + 1 /\ x' = x
        \\Inv == s < 2
        \\ReachFail == [](s = 0 => [](IF s = 1 /\ x = 10 THEN 1 \div 0 = 0 ELSE TRUE))
        \\UnreachFail == [](s = 99 => [](IF s = 1 /\ x = 10 THEN 1 \div 0 = 0 ELSE TRUE))
        \\====
    ;
    const base = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    try expect_safety_par_parity(
        tla,
        base ++ "INVARIANT Inv\nPROPERTY ReachFail\n",
        .runtime_error,
    );
    try expect_safety_par_parity(tla, base ++ "PROPERTY UnreachFail\n", .ok);
}

test "T437-2: same-wave multi-property tie-break matches 1w order (PropA before PropB)" {
    const tla =
        \\---- MODULE MultiPropTie ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\Next == s < 2 /\ s' = s + 1 /\ x' = x
        \\PropA == [](s = 0 => [](~(x = 50 /\ s = 1)))
        \\PropB == [](s = 0 => [](~(x = 50 /\ s = 1)))
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nPROPERTY PropA\nPROPERTY PropB\n";
    try expect_safety_par_parity(tla, cfg, .invariant);
    for ([_]u32{ 1, 4, 8 }) |w| {
        var r = check_text(tla, cfg, .{ .workers = w, .tier_mode = .force_general });
        defer r.deinit(testing.allocator);
        try testing.expectEqualStrings("PropA", r.violated_name.?);
    }
}

test "T437-2: safety temporal stack overflow keeps eval_code 0 (exit 255)" {
    const tla =
        \\---- MODULE SafeStackOvf ----
        \\EXTENDS Naturals
        \\RECURSIVE Loop(_)
        \\Loop(n) == 1 + Loop(n)
        \\VARIABLES x, s
        \\Init == x \in 0..63 /\ s = 0
        \\Next == s < 2 /\ s' = s + 1 /\ x' = x
        \\StackProp == [](s = 0 => [](IF s = 1 /\ x = 5 THEN Loop(0) = 0 ELSE TRUE))
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nPROPERTY StackProp\n";
    for ([_]u32{ 1, 4, 8 }) |w| {
        var r = check_text(tla, cfg, .{ .workers = w, .tier_mode = .force_general });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
        try testing.expectEqual(@as(u16, 0), r.eval_code);
        try testing.expectEqual(@as(u8, 255), r.exit_code());
    }
}
