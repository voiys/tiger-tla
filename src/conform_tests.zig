//! Unit tests for `conform.zig` (trace conformance checker and JSON matcher).
const std = @import("std");
const assert = std.debug.assert;
const conform = @import("conform.zig");
const simulate = @import("simulate.zig");

const testing = std.testing;
const TestModel = simulate.TestModel;

const JsonKind = conform.JsonKind;
const JsonDoc = conform.JsonDoc;
const JsonDiag = conform.JsonDiag;
const Matcher = conform.Matcher;
const ConformKind = conform.ConformKind;
const ConformOptions = conform.ConformOptions;
const ConformResult = conform.ConformResult;
const parse_json = conform.parse_json;
const parse_trace = conform.parse_trace;
const json_to_value = conform.json_to_value;
const check_trace = conform.check_trace;
const exit_mismatch = conform.exit_mismatch;
const exit_trace_error = conform.exit_trace_error;
const exit_limit = conform.exit_limit;

fn conform_text(
    tla: []const u8,
    cfg: []const u8,
    trace: []const u8,
    opts: ConformOptions,
) !ConformResult {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    assert(opts.limit >= 1);
    const m = try TestModel.create(testing.allocator, tla, cfg);
    defer m.destroy(testing.allocator);
    return check_trace(testing.allocator, &m.env, trace, opts);
}

const queue_tla =
    \\---- MODULE Queue ----
    \\EXTENDS Naturals, Sequences
    \\CONSTANT Procs
    \\VARIABLES pc, q, n
    \\Init == pc = [p \in Procs |-> "idle"] /\ q = <<>> /\ n = 0
    \\Send(p) == /\ pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "sent"]
    \\           /\ q' = Append(q, p) /\ n' = n + 1
    \\Recv == /\ q /= <<>> /\ q' = Tail(q) /\ pc' = [pc EXCEPT ![Head(q)] = "idle"]
    \\        /\ n' = n - 1
    \\Next == (\E p \in Procs : Send(p)) \/ Recv
    \\Small == n < 2
    \\Grow == [][n' >= n]_n
    \\====
;
const queue_cfg = "INIT Init\nNEXT Next\nCONSTANT Procs = {p1, p2}\n";

test "conform: JSON parser builds nodes, decodes escapes and numbers" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    const src =
        \\ {"a": [1, -2, 3.0, 1.5, 1e2, true, null],
        \\  "s": "x\"\\\n\u00e9\ud83d\ude00", "o": {}, "e": []}
    ;
    const root = try parse_json(testing.allocator, src, &doc, &diag);
    try testing.expectEqual(@as(u32, 4), doc.entry_count(root));
    const a = doc.items(doc.get(root, "a").?);
    try testing.expectEqual(@as(usize, 7), a.len);
    try testing.expectEqual(@as(i64, -2), doc.node(a[1]).int);
    try testing.expectEqual(JsonKind.int, doc.node(a[2]).kind);
    try testing.expectEqual(@as(i64, 3), doc.node(a[2]).int);
    try testing.expectEqual(JsonKind.num, doc.node(a[3]).kind);
    try testing.expectEqual(@as(i64, 100), doc.node(a[4]).int);
    try testing.expectEqual(JsonKind.bool, doc.node(a[5]).kind);
    try testing.expectEqual(JsonKind.null, doc.node(a[6]).kind);
    const s = doc.str(doc.get(root, "s").?);
    try testing.expectEqualStrings("x\"\\\n\xc3\xa9\xf0\x9f\x98\x80", s);
    try testing.expectEqual(@as(u32, 0), doc.entry_count(doc.get(root, "o").?));
    try testing.expectEqual(@as(usize, 0), doc.items(doc.get(root, "e").?).len);
    try testing.expectEqual(@as(u32, 2), doc.node(doc.get(root, "s").?).line);
    const raw_a = doc.raw(doc.get(root, "a").?);
    try testing.expectEqualStrings("[1, -2, 3.0, 1.5, 1e2, true, null]", raw_a);
}

test "conform: JSON errors carry their line; nesting is bounded without recursion" {
    const bad = [_]struct { src: []const u8, line: u32, msg: []const u8 }{
        .{ .src = "[1,\n2,]", .line = 2, .msg = "invalid JSON value" },
        .{ .src = "{\"a\" 1}", .line = 1, .msg = "expected ':' after a key in a JSON object" },
        .{ .src = "{\"a\": 1,}", .line = 1, .msg = "expected a string key in a JSON object" },
        .{ .src = "[1 2]", .line = 1, .msg = "expected ',' or ']' in a JSON array" },
        .{ .src = "\"\\ud800\"", .line = 1, .msg = "unpaired surrogate in a JSON string" },
        .{ .src = "\n\n-", .line = 3, .msg = "invalid JSON number" },
        .{ .src = "[] x", .line = 1, .msg = "unexpected text after the JSON value" },
    };
    for (bad) |b| {
        var doc: JsonDoc = .{};
        defer doc.deinit(testing.allocator);
        var diag: JsonDiag = .{};
        const got = parse_json(testing.allocator, b.src, &doc, &diag);
        try testing.expectError(error.InvalidJson, got);
        try testing.expectEqualStrings(b.msg, diag.message);
        try testing.expectEqual(b.line, diag.line);
    }
    const deep = @as([300]u8, @splat('[')) ++ @as([300]u8, @splat(']'));
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    try testing.expectError(error.InvalidJson, parse_json(testing.allocator, &deep, &doc, &diag));
    try testing.expectEqualStrings("JSON is nested too deeply", diag.message);
    var ok_doc: JsonDoc = .{};
    defer ok_doc.deinit(testing.allocator);
    const fine = @as([256]u8, @splat('[')) ++ @as([256]u8, @splat(']'));
    _ = try parse_json(testing.allocator, &fine, &ok_doc, &diag);
}

test "conform: traces are JSON Lines (blank lines skipped) or one array" {
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var entries: std.ArrayList(u32) = .empty;
    defer entries.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    try parse_trace(testing.allocator, "{\"x\":1}\n\n  \n{\"x\":2}\n", &doc, &entries, &diag);
    try testing.expectEqual(@as(usize, 2), entries.items.len);
    try testing.expectEqual(@as(u32, 4), doc.node(entries.items[1]).line);
    var doc2: JsonDoc = .{};
    defer doc2.deinit(testing.allocator);
    var e2: std.ArrayList(u32) = .empty;
    defer e2.deinit(testing.allocator);
    const arr = "\xEF\xBB\xBF[\n{\"x\":1},\n\n{\"x\":2}]";
    try parse_trace(testing.allocator, arr, &doc2, &e2, &diag);
    try testing.expectEqual(@as(usize, 2), e2.items.len);
    try testing.expectEqual(@as(u32, 4), doc2.node(e2.items[1]).line);
    var doc3: JsonDoc = .{};
    defer doc3.deinit(testing.allocator);
    var e3: std.ArrayList(u32) = .empty;
    defer e3.deinit(testing.allocator);
    const bad = parse_trace(testing.allocator, "{\"x\":1}\n{\"x\":2} {}\n", &doc3, &e3, &diag);
    try testing.expectError(error.InvalidJson, bad);
    try testing.expectEqual(@as(u32, 2), diag.line);
}

/// Parses `json` and converts it, then reports whether `matches(match_json, value)`.
fn match_case(m: *TestModel, json: []const u8, match_json: []const u8) !bool {
    assert(json.len > 0);
    assert(match_json.len > 0);
    assert(m.env.frozen);
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    const src = try std.mem.concat(testing.allocator, u8, &.{ "[", json, ",", match_json, "]" });
    defer testing.allocator.free(src);
    const root = try parse_json(testing.allocator, src, &doc, &diag);
    const pair_ids = doc.items(root);
    const v = try json_to_value(testing.allocator, &doc, pair_ids[0], &m.env.pool);
    var mt = Matcher.init(testing.allocator, &doc, &m.env.pool);
    defer mt.deinit();
    return mt.matches(pair_ids[1], v);
}

test "conform: JSON matches TLA+ values by the value's own kind" {
    const m = try TestModel.create(testing.allocator, queue_tla, queue_cfg);
    defer m.destroy(testing.allocator);
    try testing.expect(try match_case(m, "{\"$set\": [1, 2, 3]}", "[3, 1, 2]"));
    try testing.expect(!try match_case(m, "{\"$set\": [1, 2, 3]}", "[3, 1, 1]"));
    try testing.expect(!try match_case(m, "{\"$set\": [1, 2, 3]}", "[1, 2]"));
    try testing.expect(try match_case(m, "[1, 2]", "[1, 2]"));
    try testing.expect(!try match_case(m, "[1, 2]", "[2, 1]"));
    try testing.expect(try match_case(m, "[1, 2]", "{\"2\": 2, \"1\": 1}"));
    try testing.expect(try match_case(m, "{\"a\": 1, \"b\": \"x\"}", "{\"b\": \"x\", \"a\": 1.0}"));
    try testing.expect(!try match_case(m, "{\"a\": 1, \"b\": \"x\"}", "{\"a\": 1}"));
    try testing.expect(try match_case(m, "{\"a\": 1, \"b\": \"x\"}", "{\"a\": 1, \"...\": 0}"));
    try testing.expect(!try match_case(m, "{\"a\": 1}", "{\"a\": 1, \"c\": 2, \"...\": 0}"));
    try testing.expect(try match_case(m, "{\"$model\": \"p1\"}", "\"p1\""));
    try testing.expect(!try match_case(m, "{\"$model\": \"p1\"}", "\"p2\""));
    try testing.expect(!try match_case(m, "1", "1.5"));
    try testing.expect(!try match_case(m, "1", "null"));
    const fn_mixed = "{\"$fn\": [[{\"$model\": \"p1\"}, 1], [\"k\", 2]]}";
    try testing.expect(try match_case(m, fn_mixed, "{\"p1\": 1, \"k\": 2}"));
    const fn_ints = "{\"$fn\": [[10, true], [20, false]]}";
    try testing.expect(try match_case(m, fn_ints, "{\"20\": false, \"10\": true}"));
    // nested: a set of records holding sequences and model values
    const nested = "{\"$set\": [{\"a\": [1, 2], \"b\": {\"$model\": \"p1\"}}, " ++
        "{\"a\": [], \"b\": \"p2\"}]}";
    const good = "[{\"a\": [], \"b\": \"p2\"}, {\"b\": \"p1\", \"a\": [1, 2]}]";
    const swapped = "[{\"a\": [], \"b\": \"p2\"}, {\"b\": \"p1\", \"a\": [2, 1]}]";
    try testing.expect(try match_case(m, nested, good));
    try testing.expect(!try match_case(m, nested, swapped));
    // the partial record matches both elements, the full one only the first: an augmenting
    // path moves the partial one
    const recs = "{\"$set\": [{\"a\": 1, \"b\": 2}, {\"a\": 1, \"b\": 3}]}";
    try testing.expect(try match_case(m, recs, "[{\"a\": 1, \"...\": 0}, {\"b\": 2, \"a\": 1}]"));
    try testing.expect(try match_case(m, recs, "[{\"b\": 3, \"a\": 1}, {\"a\": 1, \"...\": 0}]"));
    try testing.expect(!try match_case(m, recs, "[{\"a\": 1, \"...\": 0}, {\"b\": 4, \"a\": 1}]"));
}

test "conform: json_to_value builds sets, records, functions and model values" {
    const m = try TestModel.create(testing.allocator, queue_tla, queue_cfg);
    defer m.destroy(testing.allocator);
    const cases = [_][2][]const u8{
        .{ "{\"$set\": [3, 1, 2, 1]}", "{1, 2, 3}" },
        .{ "[\"a\", true, -4]", "<<\"a\", TRUE, -4>>" },
        .{ "{\"y\": [], \"x\": {\"$model\": \"p2\"}}", "[x |-> p2, y |-> <<>>]" },
        .{ "{\"$fn\": [[2, \"b\"], [1, \"a\"]]}", "<<\"a\", \"b\">>" },
        .{ "{}", "<<>>" },
    };
    for (cases) |c| {
        var doc: JsonDoc = .{};
        defer doc.deinit(testing.allocator);
        var diag: JsonDiag = .{};
        const root = try parse_json(testing.allocator, c[0], &doc, &diag);
        const v = try json_to_value(testing.allocator, &doc, root, &m.env.pool);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(testing.allocator);
        try m.env.pool.format_value(v, &out);
        try testing.expectEqualStrings(c[1], out.items);
    }
    var doc: JsonDoc = .{};
    defer doc.deinit(testing.allocator);
    var diag: JsonDiag = .{};
    const root = try parse_json(testing.allocator, "[1, null]", &doc, &diag);
    const bad = json_to_value(testing.allocator, &doc, root, &m.env.pool);
    try testing.expectError(error.EvalFailed, bad);
    m.env.reset_scratch();
}

test "conform: a valid trace conforms (bare states, observations, array; partial states)" {
    const bare =
        \\{"pc": {"p1": "idle", "p2": "idle"}, "q": [], "n": 0}
        \\{"pc": {"p1": "sent", "p2": "idle"}, "q": ["p1"], "n": 1}
        \\
        \\{"pc": {"p1": "sent", "p2": "sent"}, "q": ["p1", "p2"], "n": 2}
        \\{"pc": {"p1": "idle", "...": 0}, "q": ["p2"]}
    ;
    var r = try conform_text(queue_tla, queue_cfg, bare, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, r.kind);
    try testing.expectEqual(@as(u8, 0), r.exit_code());
    try testing.expectEqual(@as(u32, 4), r.observations);
    try testing.expectEqual(@as(u32, 4), r.matched);
    try testing.expectEqual(@as(u32, 1), r.candidates);
    const wrapped =
        \\[{"state": {"n": 0}, "ts": 1},
        \\ {"action": "Send", "state": {"q": ["p2"]}},
        \\ {"note": "ignored"},
        \\ {"action": "Recv"}]
    ;
    var w = try conform_text(queue_tla, queue_cfg, wrapped, .{});
    defer w.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, w.kind);
    try testing.expectEqual(@as(u32, 3), w.observations);
    try testing.expectEqual(@as(u32, 1), w.ignored);
}

test "conform: a wrong initial state is caught at step 0" {
    const trace = "{\"q\": [], \"n\": 1}\n{\"n\": 2}\n";
    var r = try conform_text(queue_tla, queue_cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.init_mismatch, r.kind);
    try testing.expectEqual(exit_mismatch, r.exit_code());
    try testing.expectEqual(@as(u32, 0), r.step_index);
    try testing.expectEqual(@as(u32, 1), r.line);
    try testing.expectEqualStrings(
        "No initial state of the spec matches the observation at line 1: " ++
            "{\"q\": [], \"n\": 1}\n" ++
            "The spec has 1 initial state(s); the first 1:\n" ++
            "  - initial state: n = 0 (observed 1)",
        r.message.?,
    );
}

test "conform: an impossible transition is caught at its exact step" {
    const trace =
        \\{"n": 0}
        \\{"q": ["p1"], "n": 1}
        \\{"q": ["p1", "p1"], "n": 2}
    ;
    var r = try conform_text(queue_tla, queue_cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, r.kind);
    try testing.expectEqual(@as(u32, 2), r.step_index);
    try testing.expectEqual(@as(u32, 3), r.line);
    try testing.expectEqual(@as(u32, 2), r.matched);
    const msg = r.message.?;
    try testing.expect(std.mem.startsWith(u8, msg, "No step from the 1 spec state(s) " ++
        "consistent with the trace up to line 2 matches the observation at line 3"));
    try testing.expect(std.mem.indexOf(u8, msg, "The spec allows 2 step(s) from there") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "q = <<p1, p2>> (observed [\"p1\", \"p1\"])") !=
        null);
    const tt = r.trace_text.?;
    try testing.expect(std.mem.startsWith(u8, tt, "State 1: <Initial predicate>\n"));
    try testing.expect(std.mem.indexOf(u8, tt, "State 2: <Send(p1) ") != null or
        std.mem.indexOf(u8, tt, "State 2: <Send ") != null);
    const named = "{\"state\": {\"n\": 0}}\n{\"action\": \"Recv\"}\n";
    var r2 = try conform_text(queue_tla, queue_cfg, named, .{});
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, r2.kind);
    try testing.expectEqual(@as(u32, 1), r2.step_index);
    try testing.expectEqual(@as(u32, 2), r2.line);
    try testing.expect(std.mem.indexOf(u8, r2.message.?, "Action Recv has no step") != null);
}

test "conform: invariant violations are verdicts only when every match violates" {
    const cfg = queue_cfg ++ "INVARIANT Small\n";
    const trace = "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n";
    var r = try conform_text(queue_tla, cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.invariant_violation, r.kind);
    try testing.expectEqual(@as(u8, 12), r.exit_code());
    try testing.expectEqual(@as(u32, 2), r.step_index);
    try testing.expectEqual(@as(u32, 3), r.line);
    try testing.expectEqualStrings("Small", r.violated_name.?);
    try testing.expectEqualStrings(
        "Invariant Small is violated by the recorded behaviour at line 3.",
        r.message.?,
    );
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 3: <Send") != null);
    const extra = "P1Idle == pc[CHOOSE p \\in Procs : TRUE] = \"idle\"\n====";
    const tla = queue_tla[0 .. queue_tla.len - "====".len] ++ extra;
    const two = "{\"n\": 0}\n{\"n\": 1}\n";
    var n = try conform_text(tla, queue_cfg ++ "INVARIANT P1Idle\n", two, .{});
    defer n.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, n.kind);
    try testing.expectEqual(@as(u32, 2), n.candidates);
    try testing.expectEqualStrings("Invariant P1Idle is violated in 1 of the 2 spec states " ++
        "consistent with the trace at line 2. The trace does not say which state the system " ++
        "was in; model-check the spec.\n", n.notes.?);
}

test "conform: action properties are checked on every step of the run" {
    const cfg = queue_cfg ++ "PROPERTY Grow\n";
    const trace = "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n{\"n\": 1}\n";
    var r = try conform_text(queue_tla, cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.action_property_violation, r.kind);
    try testing.expectEqual(@as(u8, 13), r.exit_code());
    try testing.expectEqual(@as(u32, 3), r.step_index);
    try testing.expectEqual(@as(u32, 4), r.line);
    try testing.expectEqualStrings("Grow", r.violated_name.?);
    try testing.expectEqualStrings(
        "Action property Grow is violated by the recorded behaviour at line 4.",
        r.message.?,
    );
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "State 4: <Recv") != null);
    var ok = try conform_text(queue_tla, cfg, "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n", .{});
    defer ok.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, ok.kind);
    try testing.expect(ok.notes != null);
    try testing.expect(std.mem.indexOf(u8, ok.notes.?, "ambiguous") != null);
    try testing.expect(std.mem.indexOf(u8, ok.notes.?, "violated") == null);
}

test "conform: nested sets, sequences, records and model values in states" {
    const tla =
        \\---- MODULE Nest ----
        \\CONSTANTS A, B
        \\VARIABLE s
        \\Init == s = {[k |-> <<1, 2>>, m |-> A]}
        \\Next == s' = s \cup {[k |-> <<>>, m |-> B]}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTANTS A = a B = b\n";
    const trace =
        \\{"s": [{"k": [1, 2], "m": "a"}]}
        \\{"s": [{"m": "b", "k": []}, {"k": {"1": 1, "2": 2}, "m": "a"}]}
        \\{"s": [{"k": [1, 2], "...": 0}, {"m": "b", "...": 0}]}
    ;
    var r = try conform_text(tla, cfg, trace, .{ .strict = true });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, r.kind);
    try testing.expectEqual(@as(u32, 3), r.matched);
    const wrong = "{\"s\": [{\"k\": [2, 1], \"m\": \"a\"}]}\n";
    var w = try conform_text(tla, cfg, wrong, .{});
    defer w.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.init_mismatch, w.kind);
    try testing.expect(std.mem.endsWith(u8, w.message.?, "s = {[k |-> <<1, 2>>, m |-> a]} " ++
        "(observed [{\"k\": [2, 1], \"m\": \"a\"}])"));
}

test "conform: limit, stuttering and constraints" {
    const two = "{\"state\": {\"n\": 0}}\n{\"action\": \"Send\"}\n";
    var lim = try conform_text(queue_tla, queue_cfg, two, .{ .limit = 1 });
    defer lim.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.limit, lim.kind);
    try testing.expectEqual(exit_limit, lim.exit_code());
    const same = "{\"n\": 0}\n{\"n\": 0}\n";
    var no = try conform_text(queue_tla, queue_cfg, same, .{});
    defer no.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, no.kind);
    var st = try conform_text(queue_tla, queue_cfg, same, .{ .stutter = true });
    defer st.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, st.kind);
    const cfg = queue_cfg ++ "CONSTRAINT Small\n";
    const up = "{\"n\": 0}\n{\"n\": 1}\n{\"n\": 2}\n";
    var cut = try conform_text(queue_tla, cfg, up, .{});
    defer cut.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.step_mismatch, cut.kind);
    try testing.expect(std.mem.indexOf(u8, cut.message.?, "2 matching state(s) were " ++
        "excluded by a CONSTRAINT") != null);
    var free = try conform_text(queue_tla, cfg, up, .{ .constraints = false });
    defer free.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, free.kind);
}

test "conform: malformed traces are parse errors with their line" {
    const cases = [_]struct { trace: []const u8, line: u32, msg: []const u8 }{
        .{ .trace = "{\"n\": 0}\n{\"n\": }\n", .line = 2, .msg = "The trace at line 2: not " ++
            "valid JSON: invalid JSON value" },
        .{ .trace = "{\"n\": 0}\n{\"m\": 1}\n", .line = 2, .msg = "The trace at line 2: " ++
            "\"m\" is not a variable of the spec. Its variables are: n, pc, q." },
        .{ .trace = "[1]", .line = 1, .msg = "The trace at line 1: an observation must be " ++
            "a JSON object" },
        .{ .trace = "{\"n\": 0, \"n\": 1}", .line = 1, .msg = "The trace at line 1: " ++
            "variable \"n\" is given twice in one observation" },
        .{ .trace = "{\"action\": \"Fly\"}", .line = 1, .msg = "The trace at line 1: \"Fly\" " ++
            "is not an action of the spec. Its actions are: " },
        .{ .trace = "{\"action\": \"Send\", \"params\": [\"p1\"]}", .line = 1, .msg = "The " ++
            "trace at line 1: \"params\" is not supported" },
        .{ .trace = "{\"action\": 3}", .line = 1, .msg = "The trace at line 1: \"action\" must " ++
            "be a string" },
    };
    for (cases) |c| {
        var r = try conform_text(queue_tla, queue_cfg, c.trace, .{});
        defer r.deinit(testing.allocator);
        try testing.expectEqual(ConformKind.parse_error, r.kind);
        try testing.expectEqual(exit_trace_error, r.exit_code());
        try testing.expectEqual(c.line, r.line);
        try testing.expect(std.mem.startsWith(u8, r.message.?, c.msg));
    }
    const part = "{\"n\": 0, \"q\": []}";
    var strict = try conform_text(queue_tla, queue_cfg, part, .{ .strict = true });
    defer strict.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.parse_error, strict.kind);
    try testing.expect(std.mem.indexOf(u8, strict.message.?, "\"pc\" is missing") != null);
}

test "conform: empty trace on multi-init spec is rejected and zero-init mismatch works" {
    const multi_tla =
        "---- MODULE Multi ----\nVARIABLE x\nInit == x \\in {1, 2}\nNext == x' = x\n====\n";
    const multi_cfg = "INIT Init\nNEXT Next\n";
    // Empty/whitespace/ignored-only traces must fail closed (never .ok), matching --trace.
    for ([_][]const u8{ "", "   \n\n", "[]", "{}" }) |blank| {
        var empty = try conform_text(multi_tla, multi_cfg, blank, .{});
        defer empty.deinit(testing.allocator);
        try testing.expectEqual(ConformKind.parse_error, empty.kind);
        try testing.expectEqual(exit_trace_error, empty.exit_code());
        try testing.expectEqual(@as(u32, 0), empty.observations);
        try testing.expectEqual(@as(u32, 0), empty.matched);
        try testing.expect(empty.message != null);
    }
    var only_ign = try conform_text(
        multi_tla,
        multi_cfg,
        "[{\"action\": null, \"state\": null}]\n",
        .{},
    );
    defer only_ign.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.parse_error, only_ign.kind);
    try testing.expectEqual(@as(u32, 1), only_ign.ignored);

    const zero_tla = "---- MODULE Zero ----\nVARIABLE x\nInit == FALSE\nNext == x' = x\n====\n";
    var z = try conform_text(zero_tla, multi_cfg, "{\"x\": 1}\n", .{});
    defer z.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.init_mismatch, z.kind);
    try testing.expect(std.mem.indexOf(u8, z.message.?, "0 initial states") != null);

    const step_tla =
        "---- MODULE StepLim ----\nEXTENDS Naturals\nVARIABLES x, y\n" ++
        "Init == x \\in {1, 2} /\\ y = 0\nNext == x' = x + 1 /\\ y' = 0\n====\n";
    var lim = try conform_text(step_tla, multi_cfg, "{\"y\": 0}\n{\"y\": 0}\n", .{
        .stutter = true,
        .limit = 2,
    });
    defer lim.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.limit, lim.kind);
}

test "conform: ambiguous trace and ignored records reliably populate notes and ignored" {
    const trace =
        \\[{"state": {"n": 0}, "ts": 1},
        \\ {"note": "ignored-1"},
        \\ {"action": "Send", "state": {"n": 1}},
        \\ {"note": "ignored-2"}]
    ;
    var r = try conform_text(queue_tla, queue_cfg, trace, .{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(ConformKind.ok, r.kind);
    try testing.expectEqual(@as(u32, 2), r.observations);
    try testing.expectEqual(@as(u32, 2), r.matched);
    try testing.expectEqual(@as(u32, 2), r.ignored);
    try testing.expectEqual(@as(u32, 2), r.candidates);
    try testing.expect(r.notes != null);
    try testing.expect(std.mem.indexOf(u8, r.notes.?, "Ignored 2") != null);
    try testing.expect(std.mem.indexOf(u8, r.notes.?, "ambiguous: 2 spec states") != null);
}
