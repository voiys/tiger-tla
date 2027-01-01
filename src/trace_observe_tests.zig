//! Unit and differential parity tests for `trace_observe.zig` + `trace_observe_dag.zig`.

const std = @import("std");
const assert = std.debug.assert;
const trace_observe = @import("trace_observe.zig");

const testing = std.testing;
const ObserveOptions = trace_observe.ObserveOptions;
const ObserveStatus = trace_observe.ObserveStatus;
const analyze_buffers = trace_observe.analyze_buffers;
const analyze_buffers_naive = trace_observe.analyze_buffers_naive;
const format_json = trace_observe.format_json;

fn expect_dag_matches_naive(
    spec: []const u8,
    cfg: []const u8,
    bad: []const []const u8,
    legal: []const []const u8,
    opts: ObserveOptions,
) !void {
    assert(spec.len > 0);
    assert(bad.len > 0);
    const gpa = testing.allocator;
    var fast = try analyze_buffers(gpa, testing.io, spec, cfg, bad, legal, opts);
    defer fast.deinit(gpa);
    var naive = try analyze_buffers_naive(gpa, testing.io, spec, cfg, bad, legal, opts);
    defer naive.deinit(gpa);
    const jf = try format_json(gpa, &fast);
    defer gpa.free(jf);
    const jn = try format_json(gpa, &naive);
    defer gpa.free(jn);
    try testing.expectEqualStrings(jn, jf);
}

test "trace_observe: size-1, size-2, ghost allowlist, and unfixable scenarios" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE ObsUnit ----
        \\EXTENDS Naturals
        \\VARIABLES writes, epoch, owner, ghost
        \\Init == writes = 0 /\ epoch = 0 /\ owner = "none" /\ ghost = 0
        \\Write(w, e) ==
        \\  /\ w \in {"w1", "w2"}
        \\  /\ e \in 1..3
        \\  /\ e >= epoch
        \\  /\ writes < 3
        \\  /\ writes' = writes + 1
        \\  /\ epoch' = e
        \\  /\ owner' = w
        \\  /\ ghost' = e
        \\Next == \E w \in {"w1", "w2"}, e \in 1..3 : Write(w, e)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    const bad =
        \\{"writes":0,"epoch":0,"owner":"none","ghost":0}
        \\{"writes":1,"epoch":2,"owner":"w2","ghost":2}
        \\{"writes":2,"epoch":1,"owner":"w1","ghost":2}
        \\
    ;
    const legal =
        \\{"writes":0,"epoch":0,"owner":"none","ghost":0}
        \\{"writes":1,"epoch":2,"owner":"w2","ghost":2}
        \\{"writes":2,"epoch":3,"owner":"w1","ghost":3}
        \\
    ;

    {
        const opts: ObserveOptions = .{
            .base_schema = &.{ "writes", "owner" },
            .loggable_fields = &.{ "writes", "owner", "epoch" },
        };
        try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, opts);
        var res = try analyze_buffers(gpa, testing.io, spec, cfg, &.{bad}, &.{legal}, opts);
        defer res.deinit(gpa);
        try testing.expectEqual(ObserveStatus.ambiguous_fixable, res.status);
        try testing.expect(res.ambiguous);
        try testing.expectEqual(@as(usize, 1), res.masquerading.len);
        try testing.expectEqual(@as(usize, 1), res.minimal_field_sets.len);
        try testing.expectEqual(@as(usize, 1), res.minimal_field_sets[0].len);
        try testing.expectEqualStrings("epoch", res.minimal_field_sets[0][0]);
        const jtxt = try format_json(gpa, &res);
        defer gpa.free(jtxt);
        try testing.expect(std.mem.indexOf(u8, jtxt, "\"ambiguous\":true") != null);
        try testing.expect(std.mem.indexOf(u8, jtxt, "\"epoch\"") != null);
        try testing.expect(std.mem.indexOf(u8, jtxt, "\"ghost\"") == null);
    }

    {
        const opts: ObserveOptions = .{
            .base_schema = &.{"writes"},
            .loggable_fields = &.{ "writes", "owner" },
        };
        try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, opts);
        var res = try analyze_buffers(gpa, testing.io, spec, cfg, &.{bad}, &.{legal}, opts);
        defer res.deinit(gpa);
        try testing.expectEqual(ObserveStatus.ambiguous_unfixable, res.status);
        try testing.expectEqual(@as(usize, 0), res.minimal_field_sets.len);
    }

    {
        const opts: ObserveOptions = .{ .base_schema = &.{ "writes", "epoch" } };
        try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, opts);
        var res = try analyze_buffers(gpa, testing.io, spec, cfg, &.{bad}, &.{legal}, opts);
        defer res.deinit(gpa);
        try testing.expectEqual(ObserveStatus.sufficient, res.status);
        try testing.expect(!res.ambiguous);
        try testing.expectEqual(@as(u8, 0), res.exit_code);
    }
}

test "trace_observe: DAG parity on k=2/k=3, duplicate fail columns, hidden steps, and blank lines" {
    const spec =
        \\---- MODULE ObsEquivK3 ----
        \\EXTENDS Naturals
        \\VARIABLES step, a1, a2, b1, b2, c, noise
        \\Init == step = 0 /\ a1 = 0 /\ a2 = 0 /\ b1 = 0 /\ b2 = 0 /\ c = 0 /\ noise = 0
        \\Act(na, nb, nc) ==
        \\  /\ step < 4
        \\  /\ na \in {0, 1} /\ nb \in {0, 1} /\ nc \in {0, 1}
        \\  /\ ((na = 1 /\ nb = 1) => nc = 1)
        \\  /\ step' = step + 1
        \\  /\ a1' = na /\ a2' = na /\ b1' = nb /\ b2' = nb /\ c' = nc
        \\  /\ UNCHANGED noise
        \\Next == \E na \in {0, 1}, nb \in {0, 1}, nc \in {0, 1} : Act(na, nb, nc)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    // Contains blank lines, envelope wrapper, and an extra non-spec debug field.
    const bad =
        \\{"state":{"step":0,"a1":0,"a2":0,"b1":0,"b2":0,"c":0,"noise":0,"extra":99},"action":123}
        \\
        \\{"state":{"step":1,"a1":1,"a2":1,"b1":1,"b2":1,"c":0,"noise":0}}
        \\
    ;
    const legal =
        \\{"step":0,"a1":0,"a2":0,"b1":0,"b2":0,"c":0,"noise":0}
        \\{"step":1,"a1":1,"a2":1,"b1":1,"b2":1,"c":1,"noise":0}
        \\
    ;
    // Exact minimal sets of size 3: {a1,b1,c}, {a1,b2,c}, {a2,b1,c}, {a2,b2,c} in sorted order!
    try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, .{
        .base_schema = &.{"step"},
        .max_add = 3,
        .trace_opts = .{ .max_hidden_steps = 0 },
    });
    try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, .{
        .base_schema = &.{"step"},
        .max_add = 3,
        .trace_opts = .{ .max_hidden_steps = 1 },
    });
    // Also test with two bad traces where the first is already rejected under base schema.
    const rejected_bad =
        \\{"step":0,"a1":0,"a2":0,"b1":0,"b2":0,"c":0,"noise":0}
        \\{"step":99,"a1":0,"a2":0,"b1":0,"b2":0,"c":0,"noise":0}
        \\
    ;
    try expect_dag_matches_naive(spec, cfg, &.{ rejected_bad, bad }, &.{legal}, .{
        .base_schema = &.{"step"},
        .max_add = 3,
        .trace_opts = .{ .max_hidden_steps = 1 },
    });
}

test "trace_observe: diamond convergent hidden-step paths match naive projection" {
    // Adversarial test for Pass-2 bounded-depth DP:
    // At line 1 (x=1), frontier has u1 (branch=1, flag=0) and u2 (branch=2, flag=1).
    // u1 reaches shared hidden state h (x=10) in 1 hidden step; u2 reaches h in 2 hidden steps
    // (2 -> 20 -> 10). From h, one step reaches x=99 (line 2).
    // With max_hidden_steps=2, observing flag=1 kills u1 and keeps u2, which MUST still reach
    // x=99 via u2 -> 20 -> h -> 99! A naive parent-tree BFS DAG would miss edge u2 -> 99.
    const spec =
        \\---- MODULE ObsDiamond ----
        \\EXTENDS Naturals
        \\VARIABLES x, branch, flag
        \\Init == x = 0 /\ branch = 0 /\ flag = 0
        \\Fork1 == x = 0 /\ x' = 1 /\ branch' = 1 /\ flag' = 0
        \\Fork2 == x = 0 /\ x' = 1 /\ branch' = 2 /\ flag' = 1
        \\Short == x = 1 /\ branch = 1 /\ x' = 10 /\ branch' = 0 /\ flag' = 0
        \\LongA == x = 1 /\ branch = 2 /\ x' = 20 /\ branch' = 2 /\ flag' = 1
        \\LongB == x = 20 /\ x' = 10 /\ branch' = 0 /\ flag' = 0
        \\Finish == x = 10 /\ x' = 99 /\ branch' = 0 /\ flag' = 0
        \\Next == Fork1 \/ Fork2 \/ Short \/ LongA \/ LongB \/ Finish
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    // Bad trace claims branch=1 & flag=1 simultaneously (impossible) then jumps to x=99.
    const bad =
        \\{"x":0,"branch":0,"flag":0}
        \\{"x":1,"branch":1,"flag":1}
        \\{"x":99,"branch":0,"flag":0}
        \\
    ;
    // Legal trace takes the longer hidden branch u2 (branch=2, flag=1) -> 20 -> 10 -> 99!
    const legal =
        \\{"x":0,"branch":0,"flag":0}
        \\{"x":1,"branch":2,"flag":1}
        \\{"x":99,"branch":0,"flag":0}
        \\
    ;
    try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, .{
        .base_schema = &.{"x"},
        .max_add = 2,
        .trace_opts = .{ .max_hidden_steps = 2 },
    });
    var res = try analyze_buffers(testing.allocator, testing.io, spec, cfg, &.{bad}, &.{legal}, .{
        .base_schema = &.{"x"},
        .max_add = 2,
        .trace_opts = .{ .max_hidden_steps = 2 },
    });
    defer res.deinit(testing.allocator);
    // Neither `branch` alone nor `flag` alone rejects `bad`; ONLY `{branch, flag}` (size 2) does!
    try testing.expectEqual(ObserveStatus.ambiguous_fixable, res.status);
    try testing.expectEqual(@as(usize, 1), res.minimal_field_sets.len);
    try testing.expectEqual(@as(usize, 2), res.minimal_field_sets[0].len);
    try testing.expectEqualStrings("branch", res.minimal_field_sets[0][0]);
    try testing.expectEqualStrings("flag", res.minimal_field_sets[0][1]);
}

test "trace_observe: keep_actions and check_invariants=false DAG parity" {
    const spec =
        \\---- MODULE ObsActInv ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Good == x < 2 /\ x' = x + 1 /\ y' = 1
        \\BadAct == x < 2 /\ x' = x + 1 /\ y' = 2
        \\Next == Good \/ BadAct
        \\Safe == y <= 1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    const bad =
        \\{"x":0,"y":0}
        \\{"action":"Good","state":{"x":1,"y":2}}
        \\
    ;
    const legal =
        \\{"x":0,"y":0}
        \\{"action":"Good","state":{"x":1,"y":1}}
        \\
    ;
    try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, .{
        .base_schema = &.{"x"},
        .keep_actions = true,
        .trace_opts = .{ .check_invariants = true },
    });
    try expect_dag_matches_naive(spec, cfg, &.{bad}, &.{legal}, .{
        .base_schema = &.{"x"},
        .keep_actions = false,
        .trace_opts = .{ .check_invariants = false },
    });
}

test "trace_observe: >64 candidates multi-word bitset DAG parity (k=1 and k=2)" {
    const gpa = testing.allocator;
    // Build a 70-variable spec (1 base `step` + 69 candidates: v00..v66 noise, z0 & z1 needed!).
    var spec: std.ArrayList(u8) = .empty;
    defer spec.deinit(gpa);
    try spec.appendSlice(gpa, "---- MODULE ObsMany ----\nEXTENDS Naturals\nVARIABLES step");
    for (0..67) |i| try spec.print(gpa, ", v{d:0>2}", .{i});
    try spec.appendSlice(gpa, ", z0, z1\nInit == step = 0");
    for (0..67) |i| try spec.print(gpa, " /\\ v{d:0>2} = 0", .{i});
    try spec.appendSlice(gpa, " /\\ z0 = 0 /\\ z1 = 0\n");
    try spec.appendSlice(
        gpa,
        "Step(a, b) == step < 2 /\\ a \\in {0, 1} /\\ b \\in {0, 1} /\\ ~(a = 1 /\\ b = 1) " ++
            "/\\ step' = step + 1 /\\ z0' = a /\\ z1' = b /\\ UNCHANGED <<",
    );
    for (0..67) |i| {
        if (i > 0) try spec.appendSlice(gpa, ", ");
        try spec.print(gpa, "v{d:0>2}", .{i});
    }
    try spec.appendSlice(gpa, ">>\nNext == \\E a \\in {0, 1}, b \\in {0, 1} : Step(a, b)\n====\n");

    var bad: std.ArrayList(u8) = .empty;
    defer bad.deinit(gpa);
    var legal: std.ArrayList(u8) = .empty;
    defer legal.deinit(gpa);
    try append_many_line(gpa, &bad, 0, 0, 0);
    try append_many_line(gpa, &bad, 1, 1, 1); // violates ~(z0=1 /\ z1=1) -> needs BOTH z0 & z1!
    try append_many_line(gpa, &legal, 0, 0, 0);
    try append_many_line(gpa, &legal, 1, 1, 0);

    const cfg = "INIT Init\nNEXT Next\n";
    var res = try analyze_buffers(
        gpa,
        testing.io,
        spec.items,
        cfg,
        &.{bad.items},
        &.{legal.items},
        .{ .base_schema = &.{"step"}, .max_add = 2 },
    );
    defer res.deinit(gpa);
    // Candidates: 69 (> 64!), z0 is index 67 and z1 is index 68 (both in word 1!).
    try testing.expectEqual(@as(usize, 69), res.candidate_fields.len);
    try testing.expectEqual(ObserveStatus.ambiguous_fixable, res.status);
    try testing.expectEqual(@as(usize, 1), res.minimal_field_sets.len);
    try testing.expectEqual(@as(usize, 2), res.minimal_field_sets[0].len);
    try testing.expectEqualStrings("z0", res.minimal_field_sets[0][0]);
    try testing.expectEqualStrings("z1", res.minimal_field_sets[0][1]);
}

fn append_many_line(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    step: u32,
    z0: u32,
    z1: u32,
) !void {
    assert(z0 <= 1);
    assert(z1 <= 1);
    try out.print(gpa, "{{\"step\":{d}", .{step});
    for (0..67) |i| try out.print(gpa, ",\"v{d:0>2}\":0", .{i});
    try out.print(gpa, ",\"z0\":{d},\"z1\":{d}}}\n", .{ z0, z1 });
}
