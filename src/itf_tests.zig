//! Unit tests for `itf.zig`.
const intern = @import("intern.zig");
const itf = @import("itf.zig");
const std = @import("std");
const value = @import("value.zig");

const testing = std.testing;
const ValuePool = value.ValuePool;
const VarBinding = itf.VarBinding;
const TraceState = itf.TraceState;
const DecodeError = itf.DecodeError;
const encode_trace = itf.encode_trace;
const encode_from_trace_text = itf.encode_from_trace_text;
const is_itf_json = itf.is_itf_json;
const decode_to_ndjson = itf.decode_to_ndjson;

test "itf: encode full ADR-015 trace with bigint, set, tup, map, record, loop; convert it" {
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    const s_set = try pool.mk_set(&.{ try pool.mk_int(1), try pool.mk_int(2) });
    const s_tup = try pool.mk_tuple(&.{ try pool.mk_int(7), try pool.mk_str_text("ok") });
    const s_seq = try pool.mk_tuple(&.{ try pool.mk_int(10), try pool.mk_int(20) });
    const s_map = try pool.mk_fcn_pairs(
        &.{ try pool.mk_int(0), try pool.mk_int(1) },
        &.{ try pool.mk_str_text("zero"), try pool.mk_str_text("one") },
    );
    const f_a = try strings.intern(gpa, "a");
    const f_b = try strings.intern(gpa, "b");
    const s_rec = try pool.mk_record(&.{ f_a, f_b }, &.{ value.true_id, try pool.mk_int(-3) });

    const b0 = [_]VarBinding{
        .{ .name = "s", .value = s_set },
        .{ .name = "t", .value = s_tup },
        .{ .name = "q", .value = s_seq },
        .{ .name = "m", .value = s_map },
        .{ .name = "r", .value = s_rec },
    };
    const states = [_]TraceState{.{ .index = 0, .action = "Init", .vars = &b0 }};
    const vars = [_][]const u8{ "s", "t", "q", "m", "r" };
    const encoded = try encode_trace(gpa, &pool, &vars, &states, .{
        .source = "Demo.tla",
        .status = "invariant",
        .violated = "Inv",
        .loop_to = 0,
    }, .{ .pretty = false });
    defer gpa.free(encoded);

    try testing.expect(is_itf_json(encoded));
    try testing.expect(std.mem.indexOf(u8, encoded, "\"#bigint\":\"-3\"") != null);
    try testing.expect(std.mem.indexOf(u8, encoded, "\"#set\":[{\"#bigint\":\"1\"}") != null);
    const tup_pat = "\"#tup\":[{\"#bigint\":\"7\"},\"ok\"]";
    try testing.expect(std.mem.indexOf(u8, encoded, tup_pat) != null);
    try testing.expect(std.mem.indexOf(u8, encoded, "\"#map\":[[{\"#bigint\":\"0\"}") != null);
    try testing.expect(std.mem.indexOf(u8, encoded, "\"loop\":0") != null);
    try testing.expect(std.mem.indexOf(u8, encoded, "\"source\":\"Demo.tla\"") != null);
    const vars_pat = "\"vars\":[\"s\",\"t\",\"q\",\"m\",\"r\"]";
    try testing.expect(std.mem.indexOf(u8, encoded, vars_pat) != null);

    const nd = try decode_to_ndjson(gpa, encoded, .trace);
    defer gpa.free(nd);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, nd, "\n"));
    const head = "{\"s\":{\"$set\":[1,2]},\"t\":[7,\"ok\"],\"q\":[10,20],";
    try testing.expect(std.mem.startsWith(u8, nd, head));
    const map_pat = "\"m\":{\"$fcn\":[[0,\"zero\"],[1,\"one\"]]}";
    try testing.expect(std.mem.indexOf(u8, nd, map_pat) != null);
    try testing.expect(std.mem.indexOf(u8, nd, "\"a\":true") != null);
    try testing.expect(std.mem.indexOf(u8, nd, "\"b\":-3") != null);
    try testing.expect(std.mem.indexOf(u8, nd, "action") == null);
}

test "itf: encode_from_trace_text handles TLC diff-trace, functions, records, and lasso" {
    const gpa = testing.allocator;
    const tlc_trace =
        \\State 1: <Initial predicate>
        \\/\ x = 0
        \\/\ m = (0 :> "zero")
        \\/\ s = {1, 2}
        \\
        \\State 2: <Step line 10, col 1 to line 12, col 10 of module Demo>
        \\/\ x = 1
        \\/\ m = (0 :> "zero" @@ 1 :> "one")
        \\
        \\Back to state 1: <Loop line 15 of module Demo>
        \\
    ;
    const itf_json = try encode_from_trace_text(gpa, tlc_trace, .{ .source = "Demo.tla" }, .{});
    defer gpa.free(itf_json);

    try testing.expect(is_itf_json(itf_json));
    try testing.expect(std.mem.indexOf(u8, itf_json, "\"loop\": 0") != null);
    const nd = try decode_to_ndjson(gpa, itf_json, .trace);
    defer gpa.free(nd);
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, nd, "\n"), '\n');
    const l1 = lines.next().?;
    const l2 = lines.next().?;
    try testing.expect(lines.next() == null);
    try testing.expect(std.mem.indexOf(u8, l1, "\"x\":0") != null);
    try testing.expect(std.mem.indexOf(u8, l2, "\"x\":1") != null);
    try testing.expect(std.mem.indexOf(u8, l2, "\"$fcn\":[[0,\"zero\"],[1,\"one\"]]") != null);
    // Unchanged `s` from State 1 is preserved in State 2, after `x` and `m`.
    const ix = std.mem.indexOf(u8, l2, "\"x\":").?;
    const im = std.mem.indexOf(u8, l2, "\"m\":").?;
    const is = std.mem.indexOf(u8, l2, "\"s\":{\"$set\":[1,2]}").?;
    try testing.expect(ix < im and im < is);
}

test "itf: decode real Quint 0.35.0 ITF JSON into ValuePool and NDJSON" {
    const gpa = testing.allocator;
    const quint_itf =
        \\{"#meta":{"format":"ITF",
        \\"format-description":"https://apalache-mc.org/docs/adr/015adr-trace.html",
        \\"source":"counter.qnt"},
        \\"vars":["history","m","n","seen","st"],
        \\"states":[
        \\{"#meta":{"index":0},"history":[{"#bigint":"0"}],
        \\"m":{"#map":[[{"#bigint":"0"},"zero"]]},
        \\"n":{"#bigint":"0"},"seen":{"#set":[{"#bigint":"0"}]},
        \\"st":{"tag":"Idle","value":{"#tup":[]}}},
        \\{"#meta":{"index":1,"action":"Step"},
        \\"history":[{"#bigint":"0"},{"#bigint":"1"}],
        \\"m":{"#map":[[{"#bigint":"0"},"zero"],[{"#bigint":"1"},"ok"]]},
        \\"n":{"#bigint":"1"},
        \\"seen":{"#set":[{"#bigint":"0"},{"#bigint":"1"}]},
        \\"st":{"tag":"Running","value":{"#bigint":"1"}}}
        \\]}
    ;
    try testing.expect(is_itf_json(quint_itf));

    const nd_trace = try decode_to_ndjson(gpa, quint_itf, .trace);
    defer gpa.free(nd_trace);
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, nd_trace, "\n"));
    try testing.expect(std.mem.startsWith(u8, nd_trace, "{\"history\":[0],"));
    const st_pat = "\"st\":{\"tag\":\"Idle\",\"value\":[]}";
    try testing.expect(std.mem.indexOf(u8, nd_trace, st_pat) != null);
    try testing.expect(std.mem.indexOf(u8, nd_trace, "\n{\"action\":\"Step\",\"state\":{") != null);
    try testing.expect(std.mem.indexOf(u8, nd_trace, "\"$set\":[0,1]") != null);
    try testing.expect(std.mem.indexOf(u8, nd_trace, "\"$fcn\":[[0,\"zero\"],[1,\"ok\"]]") != null);
    try testing.expect(std.mem.indexOf(u8, nd_trace, "\"action\":\"Step\"") != null);

    const nd_conf = try decode_to_ndjson(gpa, quint_itf, .conform);
    defer gpa.free(nd_conf);
    try testing.expect(std.mem.indexOf(u8, nd_conf, "\"seen\":[0,1]") != null);
    try testing.expect(std.mem.indexOf(u8, nd_conf, "\"m\":{\"0\":\"zero\",\"1\":\"ok\"}") != null);
}

test "itf: JSON failures map to decode errors; escapes and surrogate pairs decode" {
    const gpa = testing.allocator;
    const deep: [129]u8 = @splat('[');
    const bad = [_]struct { []const u8, DecodeError }{
        .{ "", error.InvalidJson },
        .{ "{\"states\":[]", error.InvalidJson },
        .{ "{\"states\":[]} x", error.InvalidJson },
        .{ "{\"states\":[{\"x\":01}]}", error.InvalidJson },
        .{ "{\"states\":[{\"x\":\"\\ud800\"}]}", error.InvalidJson },
        .{ "{\"states\":[{\"x\":9223372036854775808}]}", error.InvalidBigInt },
        .{ "{\"states\":[{\"x\":1.0}]}", error.InvalidItf },
        .{ &deep, error.DepthExceeded },
    };
    for (bad) |c| {
        try testing.expectError(c[1], decode_to_ndjson(gpa, c[0], .trace));
    }
    const pair = "{\"states\":[{\"x\":\"a\\u00e9\\ud83d\\ude00\"}]}";
    const nd = try decode_to_ndjson(gpa, pair, .trace);
    defer gpa.free(nd);
    try testing.expectEqualStrings("{\"x\":\"a\xc3\xa9\xf0\x9f\x98\x80\"}\n", nd);
}
