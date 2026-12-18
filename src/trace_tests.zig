//! Unit tests for `trace.zig` (NDJSON trace validator, typed JSON matcher, hidden-step BFS).
const std = @import("std");
const assert = std.debug.assert;
const trace = @import("trace.zig");

const TraceStatus = trace.TraceStatus;
const validate_ndjson = trace.validate_ndjson;
const format_text = trace.format_text;
const format_json = trace.format_json;
const exit_diverged = trace.exit_diverged;
const exit_invariant = trace.exit_invariant;
const exit_parse_error = trace.exit_parse_error;
const exit_spec_error = trace.exit_spec_error;
const exit_coverage_failed = trace.exit_coverage_failed;

const testing = std.testing;

const counter_tla =
    \\---- MODULE Counter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\IncX == x < 3 /\ x' = x + 1 /\ y' = y
    \\IncY == y < 2 /\ y' = y + 1 /\ x' = x
    \\Reset == x = 3 /\ x' = 0 /\ y' = 0
    \\Next == IncX \/ IncY \/ Reset
    \\Safe == x <= 3 /\ y <= 2
    \\Tight == x <= 1
    \\====
;

const counter_cfg =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT Safe
;

const set_rec_tla =
    \\---- MODULE SetRec ----
    \\EXTENDS Naturals, Sequences
    \\CONSTANTS m1, m2
    \\VARIABLES s, r, q
    \\Init == s = {m1} /\ r = [a |-> 1, b |-> "hi"] /\ q = <<1, 2>>
    \\Add == s' = s \union {m2} /\ r' = [r EXCEPT !.a = 2] /\ q' = Append(q, 3)
    \\Next == Add
    \\====
;

const set_rec_cfg =
    \\CONSTANTS m1 = m1 m2 = m2
    \\INIT Init
    \\NEXT Next
;

const param_tla =
    \\---- MODULE ParamAct ----
    \\EXTENDS Naturals
    \\VARIABLES bag
    \\Init == bag = {}
    \\Put(p, v) == p \notin bag /\ bag' = bag \union {p} /\ v \in {10, 20}
    \\Next == \E p \in {1, 2}, v \in {10, 20} : Put(p, v)
    \\====
;

const param_cfg =
    \\INIT Init
    \\NEXT Next
;

test "trace: valid full trace with action hints and formatters" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"action": "IncX", "state": {"x": 1, "y": 0}}
        \\{"action": "IncY", "state": {"x": 1, "y": 1}}
        \\{"action": "IncX", "x": 2, "y": 1}
    ;
    var res = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, ndjson, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, res.status);
    try testing.expectEqual(@as(u8, 0), res.exit_code);
    try testing.expectEqual(@as(u32, 4), res.lines_processed);
    try testing.expectEqual(@as(u32, 4), res.states_matched);
    try testing.expectEqual(@as(u32, 0), res.hidden_steps_used);
    try testing.expectEqual(@as(u32, 0), res.stutter_count);
    try testing.expectEqual(@as(u32, 0), res.diverged_line);
    try testing.expectEqual(@as(usize, 2), res.covered_actions.len);
    try testing.expectEqual(@as(usize, 1), res.missing_actions.len);
    try testing.expectEqualStrings("Reset", res.missing_actions[0]);

    const txt = try format_text(gpa, &res);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "Trace validation: ok") != null);

    const js = try format_json(gpa, &res);
    defer gpa.free(js);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, js, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 4), parsed.value.object.get("states_matched").?.integer);
}

test "trace: partial state observations and typed JSON ($set, $model, $type, partial record)" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"s": {"$set": [{"$model": "m1"}]}, "r": {"a": 1, "...": true}}
        \\{"s": {"$type": "set", "value": ["m1", "m2"]}, "q": [1, 2, 3]}
    ;
    var res = validate_ndjson(gpa, .failing, set_rec_tla, set_rec_cfg, ndjson, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, res.status);
    try testing.expectEqual(@as(u32, 2), res.states_matched);
    try testing.expectEqual(@as(usize, 3), res.covered_fields.len);
    try testing.expectEqual(@as(usize, 0), res.missing_fields.len);
}

test "trace: parameterized action args array and object hints" {
    const gpa = testing.allocator;
    const ok_ndjson =
        \\{"bag": {"$set": []}}
        \\{"action": "Put", "args": [1, 10], "state": {"bag": {"$set": [1]}}}
        \\{"action": "Put", "args": {"p": 2, "v": 20}, "state": {"bag": {"$set": [1, 2]}}}
    ;
    var ok = validate_ndjson(gpa, .failing, param_tla, param_cfg, ok_ndjson, .{});
    defer ok.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ok.status);
    try testing.expectEqual(@as(u32, 3), ok.states_matched);

    const bad_ndjson =
        \\{"bag": {"$set": []}}
        \\{"action": "Put", "args": [2, 10], "state": {"bag": {"$set": [1]}}}
    ;
    var bad = validate_ndjson(gpa, .failing, param_tla, param_cfg, bad_ndjson, .{});
    defer bad.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, bad.status);
    try testing.expectEqual(@as(u32, 2), bad.diverged_line);
}

test "trace: diverged trace pinpoints 1-based line, variable diff, and candidate actions" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\
        \\{"x": 1, "y": 0}
        \\{"x": 99, "y": 0}
    ;
    var res = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, ndjson, .{});
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, res.status);
    try testing.expectEqual(exit_diverged, res.exit_code);
    try testing.expectEqual(@as(u32, 4), res.diverged_line);
    try testing.expectEqual(@as(u32, 2), res.states_matched);
    try testing.expect(res.diffs.len >= 1);
    try testing.expectEqualStrings("x", res.diffs[0].variable);
    try testing.expectEqualStrings("99", res.diffs[0].observed);
    try testing.expect(res.candidate_actions.len >= 2);
    try testing.expect(res.matched_prefix != null);

    const txt = try format_text(gpa, &res);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "Diverged at line: 4") != null);
    try testing.expect(std.mem.indexOf(u8, txt, "Variable diffs:") != null);
}

test "trace: hidden-step bridging succeeds within budget and fails when exhausted" {
    const gpa = testing.allocator;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"x": 3, "y": 0}
    ;
    var fail_res = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        ndjson,
        .{ .max_hidden_steps = 1 },
    );
    defer fail_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, fail_res.status);
    try testing.expectEqual(@as(u32, 2), fail_res.diverged_line);

    var ok_res = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        ndjson,
        .{ .max_hidden_steps = 2 },
    );
    defer ok_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ok_res.status);
    try testing.expectEqual(@as(u32, 2), ok_res.states_matched);
    try testing.expectEqual(@as(u32, 2), ok_res.hidden_steps_used);
}

test "trace: invariant checking across matched trace" {
    const gpa = testing.allocator;
    const tight_cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Tight
    ;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"x": 1, "y": 0}
        \\{"x": 2, "y": 0}
    ;
    var viol = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        tight_cfg,
        ndjson,
        .{ .check_invariants = true },
    );
    defer viol.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, viol.status);
    try testing.expectEqual(exit_invariant, viol.exit_code);
    try testing.expectEqual(@as(u32, 3), viol.diverged_line);
    try testing.expectEqualStrings("Tight", viol.violated_invariant.?);

    var skip = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        tight_cfg,
        ndjson,
        .{ .check_invariants = false },
    );
    defer skip.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, skip.status);
}

test "trace: coverage gates (require_all_actions, require_all_fields, max_stutters)" {
    const gpa = testing.allocator;
    const partial_trace =
        \\{"x": 0}
        \\{"x": 1}
    ;
    var act_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        partial_trace,
        .{ .require_all_actions = true },
    );
    defer act_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, act_fail.status);
    try testing.expectEqual(exit_coverage_failed, act_fail.exit_code);
    try testing.expect(act_fail.missing_actions.len > 0);

    var fld_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        partial_trace,
        .{ .require_all_fields = true },
    );
    defer fld_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, fld_fail.status);
    try testing.expectEqual(@as(usize, 1), fld_fail.missing_fields.len);
    try testing.expectEqualStrings("y", fld_fail.missing_fields[0]);

    // Alternating omissions across rows must still fail --require-all-fields.
    const alt_trace =
        \\{"x": 0}
        \\{"y": 0}
    ;
    var alt_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        alt_trace,
        .{ .require_all_fields = true },
    );
    defer alt_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, alt_fail.status);
    try testing.expectEqual(@as(usize, 2), alt_fail.missing_fields.len);
    try testing.expectEqual(@as(usize, 0), alt_fail.covered_fields.len);

    const stutter_trace =
        \\{"x": 0, "y": 0}
        \\{"x": 0, "y": 0}
        \\{"x": 0, "y": 0}
        \\{"x": 1, "y": 0}
    ;
    var stut_fail = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        counter_cfg,
        stutter_trace,
        .{ .max_stutters = 1 },
    );
    defer stut_fail.deinit(gpa);
    try testing.expectEqual(TraceStatus.coverage_failed, stut_fail.status);
    try testing.expectEqual(@as(u32, 2), stut_fail.stutter_count);

    const full =
        \\{"x": 0, "y": 0}
        \\{"action": "IncX", "state": {"x": 1, "y": 0}}
        \\{"action": "IncY", "state": {"x": 1, "y": 1}}
        \\{"action": "IncX", "state": {"x": 2, "y": 1}}
        \\{"action": "IncX", "state": {"x": 3, "y": 1}}
        \\{"action": "Reset", "state": {"x": 0, "y": 0}}
    ;
    var full_ok = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, full, .{
        .require_all_actions = true,
        .require_all_fields = true,
        .max_stutters = 0,
    });
    defer full_ok.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, full_ok.status);
    try testing.expectEqual(@as(usize, 3), full_ok.covered_actions.len);
    try testing.expectEqual(@as(usize, 0), full_ok.missing_actions.len);
    try testing.expectEqual(@as(usize, 2), full_ok.covered_fields.len);
    try testing.expectEqual(@as(usize, 0), full_ok.missing_fields.len);
}

test "trace: malformed JSON and spec errors return clean diagnostics" {
    const gpa = testing.allocator;
    const bad_json =
        \\{"x": 0, "y": 0}
        \\{"x": 1, BAD}
    ;
    var parse_res = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, bad_json, .{});
    defer parse_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.parse_error, parse_res.status);
    try testing.expectEqual(exit_parse_error, parse_res.exit_code);
    try testing.expectEqual(@as(u32, 2), parse_res.diverged_line);

    var spec_res = validate_ndjson(
        gpa,
        .failing,
        "not a tla module",
        counter_cfg,
        "{\"x\": 0}",
        .{},
    );
    defer spec_res.deinit(gpa);
    try testing.expectEqual(TraceStatus.spec_error, spec_res.status);
    try testing.expectEqual(exit_spec_error, spec_res.exit_code);
}

test "trace: JSON failures keep their line-numbered NDJSON diagnostics" {
    const gpa = testing.allocator;
    const deep: [129]u8 = @splat('[');
    const cases = [_]struct { []const u8, u32, []const u8 }{
        .{ "{\"x\": 0}\n{\"x\": 1, BAD}", 2, "expected string key in JSON object" },
        .{ "{\"x\": 0} {}", 1, "unexpected trailing characters on NDJSON line" },
        .{ "{\"x\": \"\\ud800\"}", 1, "invalid UTF-16 surrogate pair in JSON string" },
        .{ "{\"x\": 01}", 1, "expected ',' or closing delimiter" },
        .{ "{\"x\": [1,", 1, "unexpected end of JSON value" },
        .{ "{\"x\": 1", 1, "unterminated JSON array or object" },
        .{ "\n{\"x\" 1}", 2, "expected ':' after JSON object key" },
        .{ "{\"x\": 1.}", 1, "invalid fraction in JSON number" },
        .{ &deep, 1, "JSON nesting depth exceeds limit" },
    };
    for (cases) |c| {
        var res = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, c[0], .{});
        defer res.deinit(gpa);
        const fmt = "NDJSON parse error on line {d}: {s}";
        const want = try std.fmt.allocPrint(gpa, fmt, .{ c[1], c[2] });
        defer gpa.free(want);
        try testing.expectEqual(TraceStatus.parse_error, res.status);
        try testing.expectEqual(c[1], res.diverged_line);
        try testing.expectEqualStrings(want, res.message.?);
    }
}

test "trace: hidden-step invariant violation is caught" {
    const gpa = testing.allocator;
    const tight_cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Tight
    ;
    const ndjson =
        \\{"x": 0, "y": 0}
        \\{"x": 3, "y": 0}
    ;
    var res = validate_ndjson(
        gpa,
        .failing,
        counter_tla,
        tight_cfg,
        ndjson,
        .{ .max_hidden_steps = 2, .check_invariants = true },
    );
    defer res.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, res.status);
    try testing.expectEqual(exit_invariant, res.exit_code);
    try testing.expectEqualStrings("Tight", res.violated_invariant.?);
}

test "trace: $fcn encoding, JSON escapes, unknown variable, and empty trace" {
    const gpa = testing.allocator;
    const fcn_tla =
        \\---- MODULE FcnMod ----
        \\EXTENDS Naturals
        \\VARIABLES f, msg
        \\Init == f = [i \in {1, 2} |-> i * 10] /\ msg = "A"
        \\Next == f' = [f EXCEPT ![1] = 99] /\ msg' = "B"
        \\====
    ;
    const fcn_cfg = "INIT Init\nNEXT Next\n";
    const ok_ndjson =
        \\{"f": {"$fcn": [[1, 10], [2, 20]]}, "msg": "\u0041"}
        \\{"f": {"1": 99, "2": 20}, "msg": "B"}
    ;
    var ok = validate_ndjson(gpa, .failing, fcn_tla, fcn_cfg, ok_ndjson, .{ .diff_trace = false });
    defer ok.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ok.status);
    try testing.expectEqual(@as(u32, 2), ok.states_matched);

    var unk = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, "{\"nope\": 1}", .{});
    defer unk.deinit(gpa);
    try testing.expectEqual(TraceStatus.parse_error, unk.status);
    try testing.expectEqual(@as(u32, 1), unk.diverged_line);

    var empty = validate_ndjson(gpa, .failing, counter_tla, counter_cfg, "   \n\n  ", .{});
    defer empty.deinit(gpa);
    try testing.expectEqual(TraceStatus.parse_error, empty.status);
    try testing.expectEqual(exit_parse_error, empty.exit_code);
}

/// `examples/competitors/tla-next/tests/fixtures/tlc-continue/Continue.tla` and `Continue.cfg`.
const continue_tla =
    \\---- MODULE Continue ----
    \\EXTENDS Naturals
    \\VARIABLES x,y
    \\Init == x = 1 /\ y = 1
    \\Next == /\ x' = x + 1
    \\        /\ \/ /\ x = 1
    \\              /\ y' \in {1,2}
    \\           \/ /\ UNCHANGED y
    \\Inv1 == y < 2
    \\Inv2 == x < 30
    \\Constraint == Inv1 /\ Inv2
    \\====
;

const continue_cfg =
    \\INIT Init
    \\NEXT Next
    \\CONSTRAINT Constraint
    \\INVARIANT Inv1
    \\INVARIANT Inv2
;

/// Renders three observations of `Continue` (`y = 1`, `x` = 1, 3, 5); bit `2*i` of `drop`
/// deletes `x` from observation `i` and bit `2*i + 1` deletes `y`.
fn continue_obs_trace(buf: []u8, drop: u32) []const u8 {
    assert(drop < 64);
    assert(buf.len >= 128);
    const xs = [3]u8{ '1', '3', '5' };
    var w: std.Io.Writer = .fixed(buf);
    for (xs, 0..) |xv, i| {
        const sh: u5 = @intCast(2 * i);
        const keep_x = (drop >> sh) & 1 == 0;
        const keep_y = (drop >> (sh + 1)) & 1 == 0;
        w.writeAll("{") catch unreachable;
        if (keep_x) w.print("\"x\": {c}", .{xv}) catch unreachable;
        if (keep_x and keep_y) w.writeAll(", ") catch unreachable;
        if (keep_y) w.writeAll("\"y\": 1") catch unreachable;
        w.writeAll("}\n") catch unreachable;
    }
    return w.buffered();
}

test "trace: hidden-step matching is monotone under observation field deletion (Continue)" {
    const gpa = testing.allocator;
    var buf: [256]u8 = undefined;
    // Accepted base trace: 1 -> 2 -> 3 -> 4 -> 5 with one hidden step between observations.
    var base = validate_ndjson(gpa, .failing, continue_tla, continue_cfg, continue_obs_trace(
        &buf,
        0,
    ), .{ .max_hidden_steps = 1 });
    defer base.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, base.status);
    try testing.expectEqual(@as(u32, 2), base.hidden_steps_used);
    // Astra's repro: deleting only `x` from observation 2 used to diverge at line 3, because
    // the direct match x = 2 hid the one-hidden-step endpoint x = 3.
    var no_x2 = validate_ndjson(gpa, .failing, continue_tla, continue_cfg, continue_obs_trace(
        &buf,
        1 << 2,
    ), .{ .max_hidden_steps = 1 });
    defer no_x2.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, no_x2.status);
    try testing.expectEqual(@as(u8, 0), no_x2.exit_code);
    try testing.expectEqual(@as(u32, 2), no_x2.hidden_steps_used);
    // Every field-deletion pattern (coverage gates off) must keep the trace accepted.
    var drop: u32 = 0;
    while (drop < 64) : (drop += 1) {
        var res = validate_ndjson(gpa, .failing, continue_tla, continue_cfg, continue_obs_trace(
            &buf,
            drop,
        ), .{ .max_hidden_steps = 1 });
        defer res.deinit(gpa);
        if (res.status != .ok) std.debug.print("field-deletion pattern {d} rejected\n", .{drop});
        try testing.expectEqual(TraceStatus.ok, res.status);
        try testing.expect(res.hidden_steps_used <= 2);
    }
    // The budget still binds: x = 1 -> 5 needs three hidden steps, not one.
    var gap = validate_ndjson(gpa, .failing, continue_tla, continue_cfg,
        \\{"x": 1, "y": 1}
        \\{"x": 5}
    , .{ .max_hidden_steps = 1 });
    defer gap.deinit(gpa);
    try testing.expectEqual(TraceStatus.diverged, gap.status);
}

test "trace: v0123 args hints (#38) and hidden-step clean-path dedup" {
    const gpa = testing.allocator;
    const arg_tla =
        \\---- MODULE ArgHint ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Bump(d) == x < 4 /\ x' = x + d
        \\Next == \E d \in {1, 2} : Bump(d)
        \\====
    ;
    const arg_cfg = "INIT Init\nNEXT Next\n";
    var r1 = validate_ndjson(gpa, .failing, arg_tla, arg_cfg,
        \\{"state":{"x":0}}
        \\{"action":"Bump","args":[2],"state":{"x":2}}
        \\{"action":"Bump","args":{"d":1},"state":{"x":3}}
    , .{});
    defer r1.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, r1.status);
    try testing.expectEqual(@as(u8, 0), r1.exit_code);

    const hid_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const hid_trace =
        \\{"state":{"x":0}}
        \\{"state":{"x":4}}
    ;
    const hid_a =
        \\---- MODULE HidA ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ (x = 0 /\ x' = 2)
        \\  \/ ((x = 1 \/ x = 2) /\ x' = 3) \/ (x = 3 /\ x' = 4)
        \\Inv == x # 1
        \\====
    ;
    const hid_b =
        \\---- MODULE HidB ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 2) \/ (x = 0 /\ x' = 1)
        \\  \/ ((x = 1 \/ x = 2) /\ x' = 3) \/ (x = 3 /\ x' = 4)
        \\Inv == x # 1
        \\====
    ;
    var ra = validate_ndjson(gpa, .failing, hid_a, hid_cfg, hid_trace, .{ .max_hidden_steps = 2 });
    defer ra.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, ra.status);
    var rb = validate_ndjson(gpa, .failing, hid_b, hid_cfg, hid_trace, .{ .max_hidden_steps = 2 });
    defer rb.deinit(gpa);
    try testing.expectEqual(TraceStatus.ok, rb.status);
}
