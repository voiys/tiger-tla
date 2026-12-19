//! CLI unit tests: argument parsing, reports and JSON output.

const std = @import("std");
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;

const testing = std.testing;
const cli_env = @import("cli_env.zig");
const cli_json = @import("cli_json.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_report = @import("cli_report.zig");
const cli_run = @import("cli_run.zig");
const cli_test_util = @import("cli_test_util.zig");
const main = @import("main.zig");

const format_timestamp = cli_env.format_timestamp;
const pipeline_runner = cli_env.pipeline_runner;
const write_commas = cli_env.write_commas;
const write_duration = cli_env.write_duration;
const write_probability = cli_env.write_probability;
const write_json = cli_json.write_json;
const Diagnostic = cli_opts.Diagnostic;
const exit_usage = cli_opts.exit_usage;
const resolve_paths = cli_opts.resolve_paths;
const parse_args = cli_parse.parse_args;
const parse_command_line = cli_parse.parse_command_line;
const Reporter = cli_report.Reporter;
const write_auto_sym_notice = cli_report.write_auto_sym_notice;
const write_report = cli_report.write_report;
const write_symbolic_notice = cli_report.write_symbolic_notice;
const run_cli = cli_run.run_cli;
const write_parse_error = cli_run.write_parse_error;
const has = cli_test_util.has;
const parse_fails = cli_test_util.parse_fails;
const parse_ok = cli_test_util.parse_ok;
const render_report = cli_test_util.render_report;
const test_env = main.test_env;

test "cli: TLC flags as the bench harness passes them" {
    const opts = try parse_ok(&.{
        "-workers", "1",     "-cleanup", "-noGenerateSpecTE", "-metadir", "/tmp/meta",
        "-config",  "M.cfg", "M.tla",
    });
    try testing.expectEqualStrings("M.tla", opts.spec.?);
    try testing.expectEqualStrings("M.cfg", opts.config.?);
    try testing.expectEqualStrings("/tmp/meta", opts.metadir.?);
    try testing.expectEqual(@as(u32, 1), opts.workers);
    try testing.expect(opts.cleanup);
    try testing.expect(opts.no_generate_spec_te);
    try testing.expect(opts.check_deadlock);
    try testing.expect(!opts.json);
    try testing.expect(!opts.java_shim);
}

test "cli: -workers auto, -deadlock, -json, -tool, -terse, -nowarning and --tier" {
    const opts = try parse_ok(&.{
        "-json",   "-workers", "auto", "-deadlock", "-tool", "-terse", "-nowarning", "--tier",
        "bitpack", "Spec",
    });
    try testing.expectEqual(@as(u32, 8), opts.workers);
    try testing.expect(opts.auto_workers);
    try testing.expect(!opts.check_deadlock);
    try testing.expect(opts.json);
    try testing.expect(opts.tool);
    try testing.expect(opts.no_warning);
    try testing.expectEqual(types.TierMode.force_bitpack, opts.tier_mode);
    const por_opts = try parse_ok(&.{ "--por", "--exact-keys", "Spec" });
    try testing.expect(por_opts.por);
    try testing.expect(por_opts.exact_keys);
    try testing.expect(por_opts.check_options().por);
    try testing.expect(por_opts.check_options().exact_keys);
    const check = opts.check_options();
    try testing.expect(check.auto_workers);
    try testing.expect(!check.check_deadlock);
    try testing.expect(check.quiet);
    for ([_][]const u8{ "auto", "general", "compare" }, [_]types.TierMode{
        .auto, .force_general, .compare_tiers,
    }) |name, mode| {
        try testing.expectEqual(mode, (try parse_ok(&.{ "--tier", name, "S" })).tier_mode);
    }
}

test "cli: java -cp tla2tools.jar tlc2.TLC shim" {
    const argv = [_][]const u8{
        "java", "-Xmx4g",  "-cp",   "tla2tools.jar", "-DTLA-Library=/lib", "tlc2.TLC", "-workers",
        "4",    "-config", "A.cfg", "A",
    };
    const opts = try parse_ok(&argv);
    try testing.expect(opts.java_shim);
    try testing.expectEqual(@as(u32, 4), opts.workers);
    try testing.expectEqualStrings("A", opts.spec.?);
    var diag: Diagnostic = .{};
    const via_name = try parse_command_line("/usr/bin/java", argv[1..], 2, &diag);
    try testing.expect(via_name.java_shim);
    const repl = [_][]const u8{ "java", "-cp", "x.jar", "tlc2.REPL" };
    const bad = try parse_fails(&repl, error.UnsupportedMainClass);
    try testing.expectEqualStrings("tlc2.REPL", bad.arg);
    _ = try parse_fails(&.{ "java", "-cp", "x.jar" }, error.UnsupportedMainClass);
}

test "cli: invalid arguments fail loudly" {
    const zero = try parse_fails(&.{ "-workers", "0", "S" }, error.ZeroWorkers);
    try testing.expectEqualStrings("-workers", zero.arg);
    const bad = try parse_fails(&.{ "-workers", "many", "S" }, error.BadWorkers);
    try testing.expectEqualStrings("many", bad.other);
    _ = try parse_fails(&.{ "S", "-workers" }, error.MissingValue);
    _ = try parse_fails(&.{ "--tier", "fast", "S" }, error.BadTier);
    _ = try parse_fails(&.{ "-notAFlag", "S" }, error.UnknownOption);
    const sim = try parse_ok(&.{
        "-simulate", "num=5,stats=basic", "-depth", "20", "-seed", "-7", "-aril", "3",
        "-dump",     "dot",               "g.dot",  "S",
    });
    try testing.expect(sim.simulate);
    try testing.expectEqual(@as(u64, 5), sim.sim_num);
    try testing.expect(sim.sim_stats);
    try testing.expectEqual(@as(u32, 20), sim.sim_depth);
    try testing.expectEqual(@as(u64, @bitCast(@as(i64, -7))), sim.sim_seed);
    try testing.expectEqual(@as(u64, 3), sim.sim_aril);
    try testing.expect(sim.dump_dot);
    try testing.expectEqualStrings("g.dot", sim.dump_path.?);
    const two = try parse_fails(&.{ "A.tla", "B.tla" }, error.MultipleSpecs);
    try testing.expectEqualStrings("A.tla", two.arg);
    try testing.expectEqualStrings("B.tla", two.other);
    _ = try parse_fails(&.{"-json"}, error.MissingSpec);
    try testing.expect((try parse_ok(&.{"--help"})).help);
    const ignored = try parse_ok(&.{ "-fp", "3", "-lncheck", "final", "-gzip", "S" });
    try testing.expectEqualStrings("S", ignored.spec.?);
    var aw: std.Io.Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try write_parse_error(&aw.writer, error.BadWorkers, bad);
    try testing.expectEqualStrings(
        "Error: Error: worker number or 'auto' required. But encountered many\n",
        aw.written(),
    );
}

test "cli: spec and config path resolution" {
    const gpa = testing.allocator;
    var a = try resolve_paths(gpa, "dir/Spec", null);
    defer a.deinit(gpa);
    try testing.expectEqualStrings("dir/Spec.tla", a.spec_path);
    try testing.expectEqualStrings("dir/Spec.cfg", a.config_path);
    try testing.expectEqualStrings("Spec", a.module_name);
    var b = try resolve_paths(gpa, "Spec.tla", "Other");
    defer b.deinit(gpa);
    try testing.expectEqualStrings("Spec.tla", b.spec_path);
    try testing.expectEqualStrings("Other.cfg", b.config_path);
}

test "report: success output matches the harness regexes" {
    const gpa = testing.allocator;
    const res: types.CheckResult = .{
        .status = .ok,
        .generated = 1234567,
        .distinct = 1000,
        .depth = 17,
        .outdegree = .{ .min = 0, .avg = 1, .p95 = 3, .max = 4 },
    };
    const out = try render_report(gpa, &res, false);
    defer gpa.free(out);
    try testing.expect(has(out, "Model checking completed. No error has been found."));
    try testing.expect(has(out, "\n1234567 states generated, 1000 distinct states found, " ++
        "0 states left on queue.\n"));
    try testing.expect(has(out, "The depth of the complete state graph search is 17.\n"));
    try testing.expect(has(out, "val = 6.7E-11"));
    try testing.expect(has(out, "maximum 4 and the 95th percentile is 3)."));
}

test "report: invariant, deadlock and liveness violations" {
    const gpa = testing.allocator;
    const inv: types.CheckResult = .{
        .status = .invariant,
        .violated_name = "TypeOK",
        .trace_text = "State 1: <Initial predicate>\nx = 0\n\n",
        .generated = 5,
        .distinct = 4,
        .queue = 1,
        .depth = 2,
    };
    const a = try render_report(gpa, &inv, false);
    defer gpa.free(a);
    try testing.expect(std.mem.startsWith(u8, a, "Error: Invariant TypeOK is violated.\n"));
    try testing.expect(has(a, "Error: The behavior up to this point is:\nState 1:"));
    try testing.expect(!has(a, "outdegree"));
    const dead: types.CheckResult = .{
        .status = .deadlock,
        .generated = 3,
        .distinct = 3,
        .depth = 3,
    };
    const b = try render_report(gpa, &dead, false);
    defer gpa.free(b);
    try testing.expect(std.mem.startsWith(u8, b, "Error: Deadlock reached.\n"));
    const live: types.CheckResult = .{
        .status = .property,
        .generated = 2500,
        .distinct = 7,
        .depth = 4,
    };
    const c = try render_report(gpa, &live, false);
    defer gpa.free(c);
    const progress = "Progress(4) at 2026-12-01 10:00:00: 2,500 states generated";
    try testing.expect(std.mem.startsWith(u8, c, progress));
    try testing.expect(has(c, "Error: Temporal properties were violated.\n"));
    try testing.expect(has(c, "2500 states generated, 7 distinct states found, " ++
        "0 states left on queue.\n"));
    try testing.expect(std.mem.endsWith(
        u8,
        c,
        "The depth of the complete state graph search is 4.\n",
    ));
}

test "report: -tool framing and runtime errors" {
    const gpa = testing.allocator;
    const dead: types.CheckResult = .{ .status = .deadlock, .generated = 3, .distinct = 3 };
    const out = try render_report(gpa, &dead, true);
    defer gpa.free(out);
    const framed = "@!@!@STARTMSG 2114:1 @!@!@\nDeadlock reached.\n@!@!@ENDMSG 2114 @!@!@\n";
    try testing.expect(std.mem.startsWith(u8, out, framed));
    const err: types.CheckResult = .{ .status = .runtime_error, .message = "boom" };
    const e = try render_report(gpa, &err, false);
    defer gpa.free(e);
    try testing.expect(std.mem.startsWith(u8, e, "Error: TLC threw an unexpected exception."));
    try testing.expect(std.mem.endsWith(u8, e, ": boom\n"));
}

test "json: keys, escaping and loop_to" {
    const gpa = testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const res: types.CheckResult = .{
        .status = .property,
        .violated_name = "Live",
        .message = "a \"b\"\n",
        .generated = 10,
        .distinct = 9,
        .queue = 0,
        .depth = 3,
        .init_generated = 2,
        .init_distinct = 1,
        .loop_to = 1,
        .outdegree = .{ .min = 1, .avg = 1, .p95 = 2, .max = 2 },
    };
    try write_json(&aw.writer, &res);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try testing.expectEqualStrings("property", obj.get("status").?.string);
    try testing.expectEqualStrings("Live", obj.get("name").?.string);
    try testing.expectEqualStrings("a \"b\"\n", obj.get("message").?.string);
    try testing.expectEqual(@as(i64, 10), obj.get("generated").?.integer);
    try testing.expectEqual(@as(i64, 9), obj.get("distinct").?.integer);
    try testing.expectEqual(@as(i64, 1), obj.get("loop_to").?.integer);
    try testing.expectEqual(@as(i64, 1), obj.get("loopTo").?.integer);
    try testing.expectEqualStrings("E5004", obj.get("error_code").?.string);
    try testing.expect(obj.get("hints").?.array.items.len >= 1);
}

test "format helpers: commas, probability, timestamp, duration" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try write_commas(&w, 1234567);
    try w.writeByte(' ');
    try write_commas(&w, 12);
    try w.writeByte(' ');
    try write_probability(&w, 0);
    try w.writeByte(' ');
    try write_probability(&w, 9.96e-5);
    try testing.expectEqualStrings("1,234,567 12 0.0 1.0E-4", w.buffered());
    var ts: [19]u8 = undefined;
    try testing.expectEqualStrings("2024-08-08 12:00:00", format_timestamp(&ts, 1723118400));
    var w2: std.Io.Writer = .fixed(&buf);
    try write_duration(&w2, 5_400, false);
    try w2.writeByte('|');
    try write_duration(&w2, 125_000, false);
    try w2.writeByte('|');
    try write_duration(&w2, 7_300_000, false);
    try w2.writeByte('|');
    try write_duration(&w2, 42, true);
    try testing.expectEqualStrings("05s|02min 05s|02h 01min|42ms", w2.buffered());
}

test "CLI validation: rejects -depth 0, conform -limit 0, handles stats=none and sim summary" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const env = test_env(io_threaded.io());
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    var diag: Diagnostic = .{};
    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "-simulate", "-depth", "0", "S" }, 1, &diag),
    );
    const none_opts = try parse_args(&.{ "-simulate", "stats=none", "S" }, 1, &diag);
    try testing.expect(!none_opts.sim_stats);

    const bad_lim = try run_cli(
        gpa,
        env,
        &.{ "conform", "-limit", "0", "S", "T" },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(exit_usage, bad_lim);
    try testing.expect(has(aw.written(), "Error: -limit"));

    aw.clearRetainingCapacity();
    const sim_res: types.CheckResult = .{
        .status = .ok,
        .generated = 42,
        .depth = 7,
        .simulated = true,
        .sim_traces = 5,
        .sim_avg_depth = 6,
        .sim_seed = 9,
    };
    const rep: Reporter = .{ .w = &aw.writer, .tool = false };
    try write_report(rep, &sim_res, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "traces: 5, max depth: 7, avg depth: 6, seed: 9"));
}

test "CLI issue #1: -fp option and summary lines on eval/assumption/config errors" {
    const gpa = testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    var diag: Diagnostic = .{};
    const fp_opts = try parse_args(&.{ "-fp", "1", "S" }, 1, &diag);
    try testing.expectEqual(@as(u8, 1), fp_opts.fp_index);
    try testing.expectEqual(@as(u8, 1), fp_opts.check_options().fp_index);
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fp", "131", "S" }, 1, &diag));

    const rep: Reporter = .{ .w = &aw.writer, .tool = false };
    const zero_eval: types.CheckResult = .{
        .status = .runtime_error,
        .eval_code = types.eval_code_spec,
        .message = "Init eval failed.",
    };
    try write_report(rep, &zero_eval, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "0 states generated, 0 distinct states found"));

    aw.clearRetainingCapacity();
    const post_fail: types.CheckResult = .{
        .status = .assumption,
        .generated = 4,
        .distinct = 3,
        .depth = 3,
        .message = "PostCondition failed.",
    };
    try write_report(rep, &post_fail, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "4 states generated, 3 distinct states found"));

    aw.clearRetainingCapacity();
    const cfg_live: types.CheckResult = .{
        .status = .config_error,
        .generated = 1,
        .distinct = 1,
        .queue = 1,
        .depth = 1,
        .message = "Liveness init error.",
    };
    try write_report(rep, &cfg_live, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "1 states generated, 1 distinct states found"));
}

test "CLI issue #3: -fpmem and --fp-mem parse MiB integers, TLC fractions, and reject bad input" {
    var diag: Diagnostic = .{};
    const mib = try parse_args(&.{ "-fpmem", "32", "-store", "/tmp/s", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 32), mib.fp_mem_mib);
    try testing.expectEqual(@as(u32, 32), mib.check_options().fp_mem_mib);

    const alias = try parse_args(&.{ "--fp-mem", "128", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 128), alias.fp_mem_mib);
    try testing.expectEqual(@as(u32, 128), alias.check_options().fp_mem_mib);

    const frac_q = try parse_args(&.{ "-fpmem", "0.25", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 1024), frac_q.fp_mem_mib);
    const frac_h = try parse_args(&.{ "-fpmem", "0.5", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 2048), frac_h.fp_mem_mib);
    const frac_tiny = try parse_args(&.{ "-fpmem", "0.0001", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 1), frac_tiny.fp_mem_mib);

    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "0", "S" }, 4, &diag));
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "-4", "S" }, 4, &diag));
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "nan", "S" }, 4, &diag));
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "abc", "S" }, 4, &diag));
    try testing.expectError(error.MissingValue, parse_args(&.{ "S", "-fpmem" }, 4, &diag));
}

test "CLI issue #5: --symbolic and --symbolic-depth parsing, text report, and JSON output" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};

    const def_opts = try parse_args(&.{ "--symbolic", "S" }, 4, &diag);
    try testing.expect(def_opts.symbolic);
    try testing.expectEqual(@as(u32, 32), def_opts.symbolic_depth);
    try testing.expect(def_opts.check_options().symbolic);
    try testing.expectEqual(@as(u32, 32), def_opts.check_options().symbolic_depth);

    const alias_opts = try parse_args(&.{ "-symbolic", "-symbolic-depth", "12", "S" }, 4, &diag);
    try testing.expect(alias_opts.symbolic);
    try testing.expectEqual(@as(u32, 12), alias_opts.symbolic_depth);

    const zero_depth = try parse_args(&.{ "--symbolic", "--symbolic-depth", "0", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 0), zero_depth.symbolic_depth);

    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "--symbolic-depth", "-1", "S" }, 4, &diag),
    );
    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "--symbolic-depth", "abc", "S" }, 4, &diag),
    );
    try testing.expectError(
        error.MissingValue,
        parse_args(&.{ "S", "--symbolic-depth" }, 4, &diag),
    );

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rep: Reporter = .{ .w = &aw.writer, .tool = false };

    const proved: types.CheckResult = .{
        .status = .ok,
        .symbolic_active = true,
        .symbolic_proved = true,
        .symbolic_k = 2,
    };
    try write_symbolic_notice(rep, &proved);
    try testing.expect(has(aw.written(), "Proved safe for all depths via k-induction (k=2)."));

    aw.clearRetainingCapacity();
    try write_json(&aw.writer, &proved);
    try testing.expect(has(aw.written(), "\"symbolic_active\":true"));
    try testing.expect(has(aw.written(), "\"symbolic_proved\":true"));
    try testing.expect(has(aw.written(), "\"symbolic_k\":2"));

    aw.clearRetainingCapacity();
    const bounded: types.CheckResult = .{
        .status = .ok,
        .symbolic_active = true,
        .symbolic_proved = false,
        .symbolic_k = 4,
    };
    try write_symbolic_notice(rep, &bounded);
    try testing.expect(has(aw.written(), "Proved bounded-safe up to k=4; unbounded proof open."));

    aw.clearRetainingCapacity();
    const cex: types.CheckResult = .{
        .status = .invariant,
        .symbolic_active = true,
        .symbolic_proved = false,
        .symbolic_k = 3,
    };
    try write_symbolic_notice(rep, &cex);
    try testing.expect(has(aw.written(), "counterexample found and verified via BMC at k=3."));
}

test "CLI parses --auto-symmetry and formats notice and JSON" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};
    const opts = try parse_args(&.{ "--auto-symmetry", "Spec.tla" }, 4, &diag);
    try testing.expect(opts.auto_symmetry);
    try testing.expect(opts.check_options().auto_symmetry);
    const alias_opts = try parse_args(&.{ "-auto-symmetry", "Spec.tla" }, 4, &diag);
    try testing.expect(alias_opts.auto_symmetry);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rep: Reporter = .{ .w = &aw.writer, .tool = false };
    const active: types.CheckResult = .{
        .status = .ok,
        .auto_sym_active = true,
        .auto_sym_blocks = 1,
        .auto_sym_elems = 7,
    };
    try write_auto_sym_notice(rep, &active);
    try testing.expect(has(aw.written(), "active (1 block(s), 7 model values)."));
    aw.clearRetainingCapacity();
    try write_json(&aw.writer, &active);
    try testing.expect(has(aw.written(), "\"auto_sym_active\":true"));
    try testing.expect(has(aw.written(), "\"auto_sym_elems\":7"));
}
