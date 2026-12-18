//! Unit tests for `suite.zig` (JSON/TOML suite runner, verdicts, quality gates).
const std = @import("std");
const testing = std.testing;
const suite = @import("suite.zig");
const test_support = @import("test_support.zig");

const SuiteStatus = suite.SuiteStatus;
const run_cli = suite.run_cli;
const run_manifest_source = suite.run_manifest_source;
const exit_gate_failed = suite.exit_gate_failed;

test "suite runs JSON manifest with ok, invariant, conform, vacuity, obs, mutation" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("Counter.tla",
        \\---- MODULE Counter ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Reset == x = 3 /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x \in 0..3 /\ (x > 0 => x <= 3)
        \\Broken == x < 2
        \\AtMax == x = 3
        \\====
    );
    try tmp.write_file("Good.cfg", "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n");
    try tmp.write_file("Bad.cfg", "INIT Init\nNEXT Next\nINVARIANT Broken\nCHECK_DEADLOCK FALSE\n");
    try tmp.write_file("good.ndjson", "{\"x\":0}\n{\"x\":1}\n");
    try tmp.write_file("bad.ndjson", "{\"x\":0}\n{\"x\":3}\n");
    try tmp.write_file("suite.json",
        \\{
        \\  "name": "Counter Verification Suite",
        \\  "cases": [
        \\    {
        \\      "name": "counter-quality",
        \\      "spec": "Counter.tla",
        \\      "config": "Good.cfg",
        \\      "expect": "ok",
        \\      "vacuity": true,
        \\      "observations": ["AtMax"],
        \\      "min_mutation_score": 20,
        \\      "max_mutants": 16
        \\    },
        \\    {
        \\      "name": "counter-broken-inv",
        \\      "spec": "Counter.tla",
        \\      "config": "Bad.cfg",
        \\      "expect": "invariant",
        \\      "expect_violated": "Broken"
        \\    },
        \\    {
        \\      "name": "trace-ok",
        \\      "spec": "Counter.tla",
        \\      "config": "Good.cfg",
        \\      "trace": "good.ndjson",
        \\      "expect": "conform_ok"
        \\    },
        \\    {
        \\      "name": "trace-diverge",
        \\      "spec": "Counter.tla",
        \\      "config": "Good.cfg",
        \\      "trace": "bad.ndjson",
        \\      "expect": "conform_divergence"
        \\    }
        \\  ]
        \\}
    );
    const suite_p = try tmp.join(gpa, "suite.json");
    defer gpa.free(suite_p);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try run_cli(gpa, io, 2, &.{}, &.{suite_p}, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "4/4 passed, 0 failed") != null);

    aw.clearRetainingCapacity();
    const jcode = try run_cli(gpa, io, 2, &.{}, &.{ "-json", suite_p }, &aw.writer);
    try testing.expectEqual(@as(u8, 0), jcode);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"passed\":4") != null);
}

test "suite supports TOML manifest and fails with exit 24 on verdict mismatch" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("S.tla",
        \\---- MODULE S ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 0
        \\Inv == x = 0
        \\====
    );
    try tmp.write_file("S.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n");
    try tmp.write_file("suite.toml",
        \\name = "TOML Suite"
        \\
        \\[[cases]]
        \\name = "ok-case"
        \\spec = "S.tla"
        \\expect = "ok"
        \\
        \\[[cases]]
        \\name = "wrong-expect"
        \\spec = "S.tla"
        \\expect = "deadlock"
    );
    const suite_p = try tmp.join(gpa, "suite.toml");
    defer gpa.free(suite_p);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try run_cli(gpa, io, 2, &.{}, &.{suite_p}, &aw.writer);
    try testing.expectEqual(exit_gate_failed, code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "1/2 passed, 1 failed") != null);
}

test "suite verifies deadlock, assumption, parse_error, config_error, filter and fail-fast" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("DL.tla",
        \\---- MODULE DL ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == FALSE
        \\====
    );
    try tmp.write_file("DL.cfg", "INIT Init\nNEXT Next\n");
    try tmp.write_file("Asm.tla",
        \\---- MODULE Asm ----
        \\ASSUME FALSE
        \\====
    );
    try tmp.write_file("Asm.cfg", "\n");
    try tmp.write_file("Bad.tla", "not a tla module");
    try tmp.write_file("Bad.cfg", "INIT Init\n");
    try tmp.write_file("BadCfg.cfg", "BOGUS_DIRECTIVE X\n");
    try tmp.write_file("all.json",
        \\[
        \\  {"name":"dl","spec":"DL.tla","expect":"deadlock"},
        \\  {"name":"asm","spec":"Asm.tla","expect":"assumption"},
        \\  {"name":"parse","spec":"Bad.tla","expect":"parse_error"},
        \\  {"name":"cfg","spec":"DL.tla","config":"BadCfg.cfg","expect":"config_error"}
        \\]
    );
    const suite_p = try tmp.join(gpa, "all.json");
    defer gpa.free(suite_p);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try run_cli(gpa, io, 2, &.{}, &.{suite_p}, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "4/4 passed, 0 failed") != null);

    aw.clearRetainingCapacity();
    const fcode = try run_cli(gpa, io, 2, &.{}, &.{ "--filter", "dl", suite_p }, &aw.writer);
    try testing.expectEqual(@as(u8, 0), fcode);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "1/1 passed, 0 failed") != null);
}

test "suite fails closed on empty-match filter, malformed observations, and trace quality gates" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("T.tla",
        \\---- MODULE T ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
        \\Safe == x >= 0 => x \in 0..2
        \\====
    );
    try tmp.write_file("T.cfg", "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n");
    try tmp.write_file("ok.ndjson", "{\"x\":0}\n{\"x\":1}\n");
    const base = try tmp.dir_path(gpa);
    defer gpa.free(base);

    // 1. Empty-match --filter must fail closed (never ok / 0).
    const ok_manifest =
        \\{"name":"F","cases":[{"name":"t","spec":"T.tla","expect":"ok"}]}
    ;
    var flt_res = try run_manifest_source(gpa, io, ok_manifest, base, "f.json", .{
        .filter = "no-such-case",
    });
    defer flt_res.deinit(gpa);
    try testing.expectEqual(SuiteStatus.fail, flt_res.status);
    try testing.expectEqual(exit_gate_failed, flt_res.exit_code());
    try testing.expect(std.mem.indexOf(u8, flt_res.message.?, "matched 0") != null);

    // 2. Malformed observation entries in JSON and TOML must fail with manifest_error.
    const bad_obs_json =
        \\{"cases":[{"name":"bad-obs","spec":"T.tla","observations":[123]}]}
    ;
    var bad_j = try run_manifest_source(gpa, io, bad_obs_json, base, "bad.json", .{});
    defer bad_j.deinit(gpa);
    try testing.expectEqual(SuiteStatus.manifest_error, bad_j.status);

    const bad_obs_toml =
        \\[[cases]]
        \\name = "bad-toml-obs"
        \\spec = "T.tla"
        \\observations = ["Ok", ""]
    ;
    var bad_t = try run_manifest_source(gpa, io, bad_obs_toml, base, "bad.toml", .{});
    defer bad_t.deinit(gpa);
    try testing.expectEqual(SuiteStatus.manifest_error, bad_t.status);

    // 3. Trace case with failing model quality gate (unreachable observation) must fail!
    const trace_gate_manifest =
        \\{
        \\  "cases": [{
        \\    "name": "trace-gate",
        \\    "spec": "T.tla",
        \\    "trace": "ok.ndjson",
        \\    "expect": "conform_ok",
        \\    "observations": ["x = 99"]
        \\  }]
        \\}
    ;
    var tg = try run_manifest_source(gpa, io, trace_gate_manifest, base, "tg.json", .{});
    defer tg.deinit(gpa);
    try testing.expectEqual(SuiteStatus.fail, tg.status);
    try testing.expectEqual(@as(u32, 1), tg.failed);
    try testing.expect(!tg.results.items[0].passed);

    // 4. oracle_only rejects deadlock-only kills under min_mutation_score.
    try tmp.write_file("Taut.tla",
        \\---- MODULE Taut ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ x' = 0)
        \\TrueInv == x = x
        \\====
    );
    try tmp.write_file(
        "Taut.cfg",
        "INIT Init\nNEXT Next\nINVARIANT TrueInv\nCHECK_DEADLOCK TRUE\n",
    );
    const oo_manifest =
        \\{
        \\  "cases": [{
        \\    "name": "oracle-gate",
        \\    "spec": "Taut.tla",
        \\    "expect": "ok",
        \\    "min_mutation_score": 50,
        \\    "oracle_only": true
        \\  }]
        \\}
    ;
    var oo = try run_manifest_source(gpa, io, oo_manifest, base, "oo.json", .{});
    defer oo.deinit(gpa);
    try testing.expectEqual(SuiteStatus.fail, oo.status);
    try testing.expectEqual(@as(u32, 1), oo.failed);
    try testing.expect(!oo.results.items[0].passed);
    try testing.expect(std.mem.indexOf(
        u8,
        oo.results.items[0].failure_reason.?,
        "Oracle mutation score",
    ) != null);
}
