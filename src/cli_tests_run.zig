//! CLI unit tests: `run_cli` end to end, agent shell and trace flags.

const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const version = build_options.version;

const testing = std.testing;
const cli_env = @import("cli_env.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_run = @import("cli_run.zig");
const cli_test_util = @import("cli_test_util.zig");
const main = @import("main.zig");

const pipeline_runner = cli_env.pipeline_runner;
const Diagnostic = cli_opts.Diagnostic;
const exit_usage = cli_opts.exit_usage;
const parse_args = cli_parse.parse_args;
const parse_command_line = cli_parse.parse_command_line;
const fast_info_text = cli_run.fast_info_text;
const needs_cpu_count = cli_run.needs_cpu_count;
const run_cli = cli_run.run_cli;
const FakeEngine = cli_test_util.FakeEngine;
const has = cli_test_util.has;
const parse_fails = cli_test_util.parse_fails;
const parse_ok = cli_test_util.parse_ok;
const test_env = main.test_env;
const usage = main.usage;

test "run_cli: exit codes and end-to-end output through the engine hook" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const env = test_env(io_threaded.io());
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    var engine: FakeEngine = .{
        .result = .{ .status = .invariant, .generated = 9, .distinct = 8 },
    };
    const code = try run_cli(gpa, env, &.{ "-workers", "1", "Spec" }, engine.runner(), &aw.writer);
    try testing.expectEqual(@as(u8, 12), code);
    const text = aw.written();
    try testing.expect(std.mem.startsWith(u8, text, "TLC2 Version 2.19"));
    try testing.expect(has(text, "Error: Invariant Inv is violated.\n"));
    try testing.expect(has(text, "\nFinished in 00s at ("));

    aw.clearRetainingCapacity();
    const real = pipeline_runner;
    const missing = try run_cli(gpa, env, &.{ "-json", "NoSuchSpec" }, real, &aw.writer);
    try testing.expectEqual(@as(u8, 150), missing);
    try testing.expect(std.mem.startsWith(u8, aw.written(), "{\"status\":\"parse_error\""));

    aw.clearRetainingCapacity();
    const usage_code = try run_cli(gpa, env, &.{ "-workers", "0", "S" }, real, &aw.writer);
    try testing.expectEqual(exit_usage, usage_code);
    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_cli(gpa, env, &.{"--help"}, real, &aw.writer));
    try testing.expect(has(aw.written(), "--tier auto|general|bitpack|compare"));
}

test "run_cli: the real pipeline on Store.tla reports the lost update (exit 12)" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const env = test_env(io_threaded.io());
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const spec = "../formal-verification/models/Store/Store";
    std.Io.Dir.cwd().access(io_threaded.io(), spec ++ ".tla", .{}) catch {
        return error.SkipZigTest;
    };
    const code = try run_cli(gpa, env, &.{ "-workers", "1", spec }, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 12), code);
    const text = aw.written();
    try testing.expect(has(text, "Error: Invariant NoLostUpdates is violated.\n"));
    try testing.expect(has(text, "13 states generated, 12 distinct states found, 3 states left"));
    try testing.expect(has(text, "The depth of the complete state graph search is 5.\n"));
    aw.clearRetainingCapacity();
    const json = try run_cli(gpa, env, &.{ "-json", spec }, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 12), json);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(i64, 12), parsed.value.object.get("distinct").?.integer);
}

test "fast_info_text matches run_cli for version and help and RunEnv defaults skip_teardown false" {
    try testing.expectEqualStrings(
        "ttla " ++ version ++ " (tiger-tla)\n",
        fast_info_text(&.{"--version"}).?,
    );
    try testing.expectEqualStrings(
        "ttla " ++ version ++ " (tiger-tla)\n",
        fast_info_text(&.{"-version"}).?,
    );
    var diag: Diagnostic = .{};
    const ttla_java = try parse_command_line(
        "ttla-java",
        &.{ "-cp", "tla2tools.jar", "tlc2.TLC", "S.tla" },
        4,
        &diag,
    );
    try testing.expect(ttla_java.java_shim);
    try testing.expectEqualStrings("S.tla", ttla_java.spec.?);
    const legacy_java = try parse_command_line(
        "tiger-tla-java",
        &.{ "-cp", "tla2tools.jar", "tlc2.TLC", "S.tla" },
        4,
        &diag,
    );
    try testing.expect(legacy_java.java_shim);
    try testing.expectEqualStrings("S.tla", legacy_java.spec.?);
    try testing.expectEqualStrings(usage, fast_info_text(&.{"--help"}).?);
    try testing.expectEqualStrings(usage, fast_info_text(&.{"-help"}).?);
    try testing.expectEqualStrings(usage, fast_info_text(&.{"-h"}).?);
    try testing.expect(fast_info_text(&.{}) == null);
    try testing.expect(fast_info_text(&.{ "-workers", "1", "Spec.tla" }) == null);
    try testing.expect(!needs_cpu_count(&.{"pcal"}));
    try testing.expect(!needs_cpu_count(&.{"conform"}));
    try testing.expect(needs_cpu_count(&.{"Spec.tla"}));
    const env = test_env(testing.io);
    try testing.expect(!env.skip_teardown);
    const defaults: types.CheckOptions = .{};
    try testing.expect(!defaults.skip_teardown);
}

test "CLI v0.4.0 flags: -DTLA-Library, --prove, --trace, and --cache" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};
    const lib_list = if (comptime builtin.target.os.tag == .windows)
        "-DTLA-Library=a;b"
    else
        "-DTLA-Library=a:b";
    const java_opts = try parse_command_line(
        "java",
        &.{ lib_list, "tlc2.TLC", "-DTLA-Library=c", "S.tla" },
        4,
        &diag,
    );
    try testing.expectEqual(@as(usize, 3), java_opts.library_dirs().len);
    try testing.expectEqualStrings("c", java_opts.library_dirs()[0]);
    try testing.expectEqualStrings("a", java_opts.library_dirs()[1]);
    try testing.expectEqualStrings("b", java_opts.library_dirs()[2]);

    const prove_opts = try parse_ok(&.{ "--prove", "--triage-depth", "12", "S.tla" });
    try testing.expect(prove_opts.prove);
    try testing.expectEqual(@as(u32, 12), prove_opts.triage_depth);
    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "--triage-depth", "9999", "S" }, 4, &diag),
    );

    const tr_opts = try parse_ok(&.{
        "--trace",
        "t.ndjson",
        "--max-hidden-steps",
        "2",
        "--require-all-actions",
        "--require-all-fields",
        "--max-stutters",
        "3",
        "S.tla",
    });
    try testing.expectEqualStrings("t.ndjson", tr_opts.trace_path.?);
    const to = tr_opts.trace_options();
    try testing.expectEqual(@as(u32, 2), to.max_hidden_steps);
    try testing.expect(to.require_all_actions);
    try testing.expect(to.require_all_fields);
    try testing.expectEqual(@as(?u32, 3), to.max_stutters);

    const c_opts = try parse_ok(&.{ "--cache-dir", "/tmp/c", "S.tla" });
    try testing.expect(c_opts.use_cache);
    try testing.expectEqualStrings("/tmp/c", c_opts.cache_dir);
    try testing.expectError(error.MissingValue, parse_args(&.{ "--cache-dir", "", "S" }, 4, &diag));

    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const io = testing.io;
    try tio.tmp.dir.createDirPath(io, "lib");
    try tio.write_file("lib/C.tla", "---- MODULE C ----\nK == 3\n====\n");
    try tio.write_file("P.tla",
        \\---- MODULE P ----
        \\EXTENDS Naturals, C
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < K /\ x' = x + 1
        \\Inv == x \in 0..K
        \\====
    );
    try tio.write_file("P.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    try tio.write_file("tr.ndjson", "{\"x\":0}\n{\"x\":1}\n");

    const spec_p = try tio.join(gpa, "P.tla");
    defer gpa.free(spec_p);
    const lib_p = try tio.join(gpa, "lib");
    defer gpa.free(lib_p);
    const tr_p = try tio.join(gpa, "tr.ndjson");
    defer gpa.free(tr_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    var env = test_env(io);
    env.env_library_dirs = &.{lib_p};
    const p_argv = &.{ "--prove", "-json", spec_p };
    const p_code = try run_cli(gpa, env, p_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), p_code);
    try testing.expect(has(aw.written(), "\"proved\":true"));

    aw.clearRetainingCapacity();
    const t_argv = &.{ "--trace", tr_p, "-json", spec_p };
    const t_code = try run_cli(gpa, env, t_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), t_code);
    try testing.expect(has(aw.written(), "\"status\":\"ok\""));
}

test "wave25: -difftrace, -dumpTrace formats, and -loadTrace CLI round-trip" {
    const gpa = testing.allocator;
    const opts = try parse_ok(&.{
        "-difftrace",
        "-dumpTrace",
        "json",
        "a.json",
        "-dumpTrace",
        "tla",
        "a.tla",
        "-dumpTrace",
        "cbor",
        "a.cbor",
        "-dumpTrace",
        "dot",
        "a.dot",
        "-dumpTrace",
        "tlcaction",
        "a_act.tla",
        "-loadTrace",
        "json",
        "a.json",
        "S.tla",
    });
    try testing.expect(opts.diff_trace);
    try testing.expectEqual(@as(u8, 5), opts.dump_trace_count);
    try testing.expectEqual(types.LoadTraceFormat.json, opts.load_trace_format.?);
    _ = try parse_fails(&.{ "-dumpTrace", "xml", "x.xml", "S" }, error.BadTraceFormat);
    _ = try parse_fails(&.{ "-loadTrace", "dot", "x.dot", "S" }, error.BadTraceFormat);

    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const io = testing.io;
    try tio.write_file("C.tla",
        \\---- MODULE C ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 1
        \\Next == (x' = x + 1 /\ y' = y) \/ (x' = x + 2 /\ y' = y + 1)
        \\Inv == x < 3
        \\====
    );
    try tio.write_file("C.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    const spec_p = try tio.join(gpa, "C.tla");
    defer gpa.free(spec_p);
    const json_p = try tio.join(gpa, "tr.json");
    defer gpa.free(json_p);
    const dot_p = try tio.join(gpa, "tr.dot");
    defer gpa.free(dot_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const env = test_env(io);
    const dump_argv = &.{
        "-difftrace", "-dumpTrace", "json", json_p, "-dumpTrace", "dot", dot_p, spec_p,
    };
    const c1 = try run_cli(gpa, env, dump_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 12), c1);
    const json_txt = try tio.tmp.dir.readFileAlloc(io, "tr.json", gpa, .limited(1 << 16));
    defer gpa.free(json_txt);
    try testing.expect(has(json_txt, "\"counterexample\""));

    aw.clearRetainingCapacity();
    const load_argv = &.{ "-loadTrace", "json", json_p, spec_p };
    const c2 = try run_cli(gpa, env, load_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 12), c2);
}

test "cli: Wave 26A agent shell (skill, explain, fix, mcp --help, --unicode, --auto-cfg)" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    const env = test_env(io);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    const sk_rc = try run_cli(gpa, env, &.{"skill"}, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), sk_rc);
    try testing.expect(has(aw.written(), "ttla mcp"));

    aw.clearRetainingCapacity();
    const ex_args = &.{ "explain", "E4200", "-json" };
    const ex_rc = try run_cli(gpa, env, ex_args, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), ex_rc);
    try testing.expect(has(aw.written(), "\"undefined-symbol\""));

    aw.clearRetainingCapacity();
    const mcp_rc = try run_cli(gpa, env, &.{ "mcp", "--help" }, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), mcp_rc);
    try testing.expect(has(aw.written(), "Usage: ttla mcp"));

    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.tmp.dir.writeFile(io, .{
        .sub_path = "Uni.tla",
        .data = "---- MODULE Uni ----\nEXTENDS Naturals\nVARIABLE x\n" ++
            "Init ≜ x = 0\nNext ≜ x < 2 ∧ x′ = x + 1\nTypeOK ≜ x ∈ 0..2\n====\n",
    });
    const uni_p = try tio.join(gpa, "Uni.tla");
    defer gpa.free(uni_p);

    aw.clearRetainingCapacity();
    const u_rc = try run_cli(
        gpa,
        env,
        &.{ "--unicode", "--auto-cfg", "-deadlock", "-json", uni_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), u_rc);
    try testing.expect(has(aw.written(), "\"status\":\"ok\""));
    try testing.expect(has(aw.written(), "\"distinct\":3"));

    aw.clearRetainingCapacity();
    const f_rc = try run_cli(
        gpa,
        env,
        &.{ "fix", "--auto-cfg", "-json", uni_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), f_rc);
    try testing.expect(has(aw.written(), "\"changed\":true"));
    try testing.expect(has(aw.written(), "\"inferred_cfg_ready\":true"));
}

test "CLI Wave 26B: mutate, quality, suite, --vacuity, and repeatable --observation" {
    const gpa = testing.allocator;
    const obs_opts = try parse_ok(&.{
        "--vacuity", "--observation", "A", "--observation", "B", "S.tla",
    });
    try testing.expect(obs_opts.vacuity);
    try testing.expectEqual(@as(usize, 2), obs_opts.observations().len);
    try testing.expectEqualStrings("A", obs_opts.observations()[0]);
    try testing.expectEqualStrings("B", obs_opts.observations()[1]);

    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const io = testing.io;
    try tio.write_file("Q.tla",
        \\---- MODULE Q ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 2 /\ x' = x + 1
        \\Reset == x = 2 /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x >= 0 => x \in 0..2
        \\AtTwo == x = 2
        \\====
    );
    try tio.write_file("Q.cfg", "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n");
    try tio.write_file("q_suite.json",
        \\{"name":"QSuite","cases":[{"name":"q","spec":"Q.tla","expect":"ok","vacuity":true}]}
    );
    const spec_p = try tio.join(gpa, "Q.tla");
    defer gpa.free(spec_p);
    const suite_p = try tio.join(gpa, "q_suite.json");
    defer gpa.free(suite_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const env = test_env(io);

    const v_code = try run_cli(
        gpa,
        env,
        &.{ "--vacuity", "--observation", "AtTwo", "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), v_code);
    try testing.expect(has(aw.written(), "\"status\":\"ok\""));
    try testing.expect(has(aw.written(), "\"reached\""));

    aw.clearRetainingCapacity();
    const m_code = try run_cli(
        gpa,
        env,
        &.{ "mutate", "--max-mutants", "12", "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), m_code);
    try testing.expect(has(aw.written(), "\"score_pct\":"));

    aw.clearRetainingCapacity();
    const s_code = try run_cli(
        gpa,
        env,
        &.{ "suite", "-json", suite_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), s_code);
    try testing.expect(has(aw.written(), "\"passed\":1"));
}
