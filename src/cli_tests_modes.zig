//! CLI unit tests: GPU, typecheck, visualization, perf and exclusive-mode flags.

const std = @import("std");
const builtin = @import("builtin");
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;

const testing = std.testing;
const cli_conform = @import("cli_conform.zig");
const cli_env = @import("cli_env.zig");
const cli_gpu = @import("cli_gpu.zig");
const cli_json = @import("cli_json.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_run = @import("cli_run.zig");
const cli_test_util = @import("cli_test_util.zig");
const main = @import("main.zig");

const write_conform_output = cli_conform.write_conform_output;
const pipeline_runner = cli_env.pipeline_runner;
const gpu_fallback_opts = cli_gpu.gpu_fallback_opts;
const write_json_opts = cli_json.write_json_opts;
const write_perf_report = cli_json.write_perf_report;
const Diagnostic = cli_opts.Diagnostic;
const parse_args = cli_parse.parse_args;
const collect_active_modes = cli_run.collect_active_modes;
const run_cli = cli_run.run_cli;
const has = cli_test_util.has;
const parse_ok = cli_test_util.parse_ok;
const test_env = main.test_env;

test "CLI parses --export-btor2, --symbolic=ic3, --ic3-solver, --portfolio, and --hunters" {
    var diag: Diagnostic = .{};
    const a = try parse_args(&.{ "--export-btor2", "out.btor2", "Spec" }, 4, &diag);
    try testing.expectEqualStrings("out.btor2", a.export_btor2_path.?);
    const b = try parse_args(&.{ "--symbolic=ic3", "--ic3-solver", "/bin/ric3", "Spec" }, 4, &diag);
    try testing.expect(b.symbolic_ic3);
    try testing.expectEqualStrings("/bin/ric3", b.ic3_solver.?);
    const c = try parse_args(
        &.{ "--portfolio", "--hunters", "3", "-workers", "4", "Spec" },
        4,
        &diag,
    );
    try testing.expect(c.portfolio);
    try testing.expectEqual(@as(u32, 3), c.hunters);
    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "--portfolio", "--hunters", "0", "Spec" }, 4, &diag),
    );
}

test "CLI GPU flags: --gpu, --gpu-sim, --dump-gpu-kernel parsing and execution" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};
    const g_opts = try parse_ok(&.{ "--gpu", "S.tla" });
    try testing.expect(g_opts.gpu);
    try testing.expect(!g_opts.workers_explicit);
    const g_fb = gpu_fallback_opts(&g_opts, 12);
    try testing.expectEqual(@as(u32, 12), g_fb.workers);
    try testing.expect(g_fb.auto_workers);
    const g_w1 = try parse_ok(&.{ "--gpu", "-workers", "1", "S.tla" });
    try testing.expect(g_w1.workers_explicit);
    const g_w1_fb = gpu_fallback_opts(&g_w1, 12);
    try testing.expectEqual(@as(u32, 1), g_w1_fb.workers);
    try testing.expect(!g_w1_fb.auto_workers);
    const gs_opts = try parse_ok(&.{ "--gpu-sim", "S.tla" });
    try testing.expect(gs_opts.gpu_sim);
    const gs_fb = gpu_fallback_opts(&gs_opts, 12);
    try testing.expectEqual(@as(u32, 1), gs_fb.workers);
    const dm_stdout = try parse_ok(&.{ "--dump-gpu-kernel", "msl", "S.tla" });
    try testing.expectEqual(tiger_tla.gpu_msl.Target.msl, dm_stdout.dump_gpu_target.?);
    try testing.expect(dm_stdout.dump_gpu_path == null);
    try testing.expectEqualStrings("S.tla", dm_stdout.spec.?);
    const dc_file = try parse_ok(&.{ "--dump-gpu-kernel", "cuda", "out.cu", "S.tla" });
    try testing.expectEqual(tiger_tla.gpu_msl.Target.cuda, dc_file.dump_gpu_target.?);
    try testing.expectEqualStrings("out.cu", dc_file.dump_gpu_path.?);
    try testing.expectEqualStrings("S.tla", dc_file.spec.?);
    const dm_after = try parse_ok(&.{ "S.tla", "--dump-gpu-kernel", "msl", "k.metal" });
    try testing.expectEqualStrings("k.metal", dm_after.dump_gpu_path.?);
    try testing.expectError(
        error.BadGpuTarget,
        parse_args(&.{ "--dump-gpu-kernel", "vulkan", "S.tla" }, 4, &diag),
    );
    try testing.expectError(
        error.MissingValue,
        parse_args(&.{ "S.tla", "--dump-gpu-kernel" }, 4, &diag),
    );

    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const io = testing.io;
    try tio.write_file("G.tla",
        \\---- MODULE G ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x' = (x + 1) % 4
        \\====
    );
    try tio.write_file("G.cfg", "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    const spec_p = try tio.join(gpa, "G.tla");
    defer gpa.free(spec_p);
    const out_p = try tio.join(gpa, "g.metal");
    defer gpa.free(out_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const env = test_env(io);

    const dump_rc = try run_cli(
        gpa,
        env,
        &.{ "--dump-gpu-kernel", "msl", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), dump_rc);
    try testing.expect(has(aw.written(), "kernel void bfs_step("));

    aw.clearRetainingCapacity();
    const file_rc = try run_cli(
        gpa,
        env,
        &.{ "--dump-gpu-kernel", "cuda", out_p, spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), file_rc);
    const saved = try std.Io.Dir.cwd().readFileAlloc(io, out_p, gpa, .limited(4 * 1024 * 1024));
    defer gpa.free(saved);
    try testing.expect(has(saved, "extern \"C\" __global__ void bfs_step("));

    aw.clearRetainingCapacity();
    const sim_rc = try run_cli(
        gpa,
        env,
        &.{ "--gpu-sim", "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), sim_rc);
    try testing.expect(has(aw.written(), "\"distinct\":4"));

    aw.clearRetainingCapacity();
    const gpu_rc = try run_cli(
        gpa,
        env,
        &.{ "--gpu", "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), gpu_rc);
    try testing.expect(has(aw.written(), "\"distinct\":4"));
}

test "CLI Wave 28A: typecheck, --dump-itf, --trace-format itf, and Apalache/Option specs" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();

    try tio.write_file("ApaCounter.tla",
        \\---- MODULE ApaCounter ----
        \\EXTENDS Integers, Apalache, Option
        \\VARIABLES
        \\  \* @type: Int;
        \\  x,
        \\  \* @type: Some(Int) | None(UNIT);
        \\  opt
        \\Init == x := 0 /\ opt := None
        \\Next == x < 3 /\ x' := x + 1 /\ opt' := Some(x + 1)
        \\Inv == x < 2
        \\====
    );
    try tio.write_file("ApaCounter.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\n");

    const spec_p = try tio.join(gpa, "ApaCounter.tla");
    defer gpa.free(spec_p);
    const itf_p = try tio.join(gpa, "cex.itf.json");
    defer gpa.free(itf_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const env = test_env(io);

    // 1. ttla typecheck -json
    const tc_argv = &.{ "typecheck", "-json", spec_p };
    const tc_code = try run_cli(gpa, env, tc_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), tc_code);
    try testing.expect(has(aw.written(), "\"ok\":true"));

    // 2. ttla --dump-itf on invariant violation (with := and Option!)
    aw.clearRetainingCapacity();
    const ck_code = try run_cli(
        gpa,
        env,
        &.{ "--dump-itf", itf_p, "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 12), ck_code);
    const itf_data = try std.Io.Dir.cwd().readFileAlloc(io, itf_p, gpa, .limited(1 << 20));
    defer gpa.free(itf_data);
    try testing.expect(tiger_tla.itf.is_itf_json(itf_data));
    try testing.expect(has(itf_data, "\"#bigint\": \"2\"") or has(itf_data, "\"#bigint\":\"2\""));

    // 3. ttla --trace --trace-format itf validates dumped ITF trace (no invariant failure check)
    try tio.write_file("ApaOk.cfg", "INIT Init\nNEXT Next\n");
    const ok_cfg = try tio.join(gpa, "ApaOk.cfg");
    defer gpa.free(ok_cfg);
    aw.clearRetainingCapacity();
    const tr_code = try run_cli(
        gpa,
        env,
        &.{ "-config", ok_cfg, "--trace", itf_p, "--trace-format", "itf", "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), tr_code);
    try testing.expect(has(aw.written(), "\"status\":\"ok\""));

    // 4. ttla conform --trace-format itf validates the same ITF trace
    aw.clearRetainingCapacity();
    const cf_code = try run_cli(
        gpa,
        env,
        &.{ "conform", "-config", ok_cfg, "--trace-format", "itf", "-json", spec_p, itf_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), cf_code);
    try testing.expect(has(aw.written(), "\"kind\":\"ok\""));
}

test "cli: parses --dump-mermaid, --mermaid-style, --dump-svg, --svg-theme, and debug --help" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};
    const opts = try parse_args(&.{
        "--dump-mermaid",  "trace.mmd",
        "--mermaid-style", "sequence",
        "--dump-svg",      "trace.svg",
        "--svg-theme",     "light",
        "Spec.tla",
    }, 1, &diag);
    try testing.expectEqualStrings("trace.mmd", opts.dump_mermaid.?);
    try testing.expectEqual(tiger_tla.trace_viz.MermaidStyle.sequence, opts.mermaid_style);
    try testing.expectEqualStrings("trace.svg", opts.dump_svg.?);
    try testing.expectEqual(tiger_tla.trace_viz.SvgTheme.light, opts.svg_theme);
    try testing.expectError(
        error.UnknownOption,
        parse_args(&.{ "--mermaid-style", "invalid", "Spec.tla" }, 1, &diag),
    );
    try testing.expectError(
        error.UnknownOption,
        parse_args(&.{ "--svg-theme", "neon", "Spec.tla" }, 1, &diag),
    );

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try run_cli(
        gpa,
        test_env(testing.io),
        &.{ "debug", "--help" },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(has(aw.written(), "Usage: ttla debug"));
}

test "parse_args: --perf-report and the perf report text" {
    var diag: Diagnostic = .{};
    const pr = try parse_args(&.{ "--perf-report", "Spec" }, 4, &diag);
    try testing.expect(pr.perf_report);
    var aw: std.Io.Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    const sample: types.CheckResult = .{
        .status = .ok,
        .generated = 5000,
        .distinct = 1000,
        .depth = 5,
        .used_bitpack = true,
    };
    try write_perf_report(&aw.writer, pr, test_env(testing.io), &sample, 100);
    const out = aw.written();
    try testing.expect(has(out, "0 network calls, 0 spec source"));
    try testing.expect(has(out, "tier=bitpack"));
    try testing.expect(has(out, "states_per_sec=50000"));
    const issue_prefix = "https://github.com/voiys/tiger-tla/issues/new?labels=performance";
    try testing.expect(has(out, issue_prefix));
    try testing.expect(!has(out, "Spec"));

    aw.clearRetainingCapacity();
    try write_perf_report(&aw.writer, pr, test_env(testing.io), &sample, 0);
    try testing.expect(has(aw.written(), "states_per_sec=n/a (<1ms)"));

    aw.clearRetainingCapacity();
    const fan_sample: types.CheckResult = .{
        .status = .ok,
        .generated = 5010,
        .init_generated = 10,
        .distinct = 1000,
        .depth = 5,
        .used_bitpack = true,
    };
    try write_json_opts(&aw.writer, &fan_sample, true, 42);
    try testing.expect(has(aw.written(), "\"elapsed_ms\":42"));
    try testing.expect(has(aw.written(), "\"candidate_fanout\":5.00"));
}

test "cli P0: conflicting exclusive modes exit 151 while compatible modes pass" {
    const gpa = testing.allocator;
    const io = testing.io;
    const env = test_env(io);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    const rc_text = try run_cli(
        gpa,
        env,
        &.{ "--prove", "--trace", "t.ndjson", "--vacuity", "Spec.tla" },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 151), rc_text);
    try testing.expect(has(aw.written(), "--prove"));
    try testing.expect(has(aw.written(), "--trace"));
    try testing.expect(has(aw.written(), "--vacuity"));

    aw.clearRetainingCapacity();
    const rc_json = try run_cli(
        gpa,
        env,
        &.{ "--gpu", "--gpu-sim", "-json", "Spec.tla" },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 151), rc_json);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("config_error", parsed.value.object.get("status").?.string);
    try testing.expectEqualStrings("E2002", parsed.value.object.get("error_code").?.string);
    try testing.expect(has(parsed.value.object.get("message").?.string, "--gpu-sim"));

    // --portfolio + --symbolic=ic3 and --vacuity + --observation are compatible combinations
    var modes: [12][]const u8 = undefined;
    const p_ic3 = try parse_ok(&.{ "--portfolio", "--symbolic=ic3", "Spec.tla" });
    try testing.expectEqual(@as(usize, 1), collect_active_modes(&p_ic3, &modes));
    const vac_obs = try parse_ok(&.{ "--vacuity", "--observation", "Done", "Spec.tla" });
    try testing.expectEqual(@as(usize, 1), collect_active_modes(&vac_obs, &modes));
}

test "cli P0: --gpu and --gpu-sim enforce ASSUME FALSE (exit 10) and CPU liveness (exit 13)" {
    const gpa = testing.allocator;
    const io = testing.io;
    const env = test_env(io);
    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();

    try tio.write_file("AssumeBad.tla",
        \\---- MODULE AssumeBad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\ASSUME FALSE
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Inv == x \in 0..2
        \\====
    );
    try tio.write_file("AssumeBad.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    try tio.write_file("LiveBad.tla",
        \\---- MODULE LiveBad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..2
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Live == <>(x = 5)
        \\====
    );
    try tio.write_file(
        "LiveBad.cfg",
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY Live\nCHECK_DEADLOCK FALSE\n",
    );

    const assume_p = try tio.join(gpa, "AssumeBad.tla");
    defer gpa.free(assume_p);
    const live_p = try tio.join(gpa, "LiveBad.tla");
    defer gpa.free(live_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    for ([_][]const u8{ "--gpu-sim", "--gpu" }) |flag| {
        aw.clearRetainingCapacity();
        const a_argv: []const []const u8 = &.{ flag, "-json", assume_p };
        const a_rc = try run_cli(gpa, env, a_argv, pipeline_runner, &aw.writer);
        try testing.expectEqual(@as(u8, 10), a_rc);
        try testing.expect(has(aw.written(), "\"status\":\"assumption\""));
        try testing.expect(has(aw.written(), "\"error_code\":\"E5001\""));

        aw.clearRetainingCapacity();
        const l_argv: []const []const u8 = &.{ flag, "-json", live_p };
        const l_rc = try run_cli(gpa, env, l_argv, pipeline_runner, &aw.writer);
        try testing.expectEqual(@as(u8, 13), l_rc);
        try testing.expect(has(aw.written(), "\"status\":\"property\""));
    }
}

test "cli P0: conform JSON exposes ignored, ambiguous, and notes; fix propagates unreadable cfg" {
    const gpa = testing.allocator;
    const io = testing.io;
    const env = test_env(io);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    const plain: tiger_tla.conform.ConformResult = .{
        .kind = .ok,
        .matched = 3,
        .observations = 3,
        .ignored = 0,
        .candidates = 1,
    };
    try write_conform_output(&aw.writer, &plain, true);
    const p_plain = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p_plain.deinit();
    try testing.expectEqual(@as(i64, 0), p_plain.value.object.get("ignored").?.integer);
    try testing.expect(p_plain.value.object.get("ambiguous") == null);
    try testing.expect(p_plain.value.object.get("notes") == null);

    aw.clearRetainingCapacity();
    const amb: tiger_tla.conform.ConformResult = .{
        .kind = .ok,
        .matched = 2,
        .observations = 2,
        .ignored = 4,
        .candidates = 2,
        .notes = "Invariant P violated in 1 of 2 states.\n",
    };
    try write_conform_output(&aw.writer, &amb, true);
    const p_amb = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p_amb.deinit();
    try testing.expectEqual(@as(i64, 4), p_amb.value.object.get("ignored").?.integer);
    try testing.expect(p_amb.value.object.get("ambiguous").?.bool);
    try testing.expectEqualStrings(
        "Invariant P violated in 1 of 2 states.\n",
        p_amb.value.object.get("notes").?.string,
    );

    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("FixCfg.tla",
        \\---- MODULE FixCfg ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\====
    );
    // Create a directory at FixCfg.cfg so read_file_path fails with error.IsDir (not FileNotFound).
    try tio.tmp.dir.createDirPath(io, "FixCfg.cfg");
    const spec_p = try tio.join(gpa, "FixCfg.tla");
    defer gpa.free(spec_p);
    aw.clearRetainingCapacity();
    const fix_argv: []const []const u8 = &.{ "fix", "--write", "--auto-cfg", spec_p };
    try testing.expectError(error.IsDir, run_cli(gpa, env, fix_argv, pipeline_runner, &aw.writer));
}

test "cli --perf-json emits additive perf block without breaking plain -json" {
    const gpa = testing.allocator;
    const io = testing.io;
    const env = test_env(io);
    var tio = tiger_tla.test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("PerfMini.tla",
        \\---- MODULE PerfMini ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 4
        \\Inv == x < 4
        \\====
    );
    try tio.write_file("PerfMini.cfg",
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
    );
    const spec_p = try tio.join(gpa, "PerfMini.tla");
    defer gpa.free(spec_p);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    const plain_argv: []const []const u8 = &.{ "-json", "-workers", "1", spec_p };
    const rc1 = try run_cli(gpa, env, plain_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), rc1);
    const p1 = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p1.deinit();
    try testing.expect(p1.value.object.get("perf") == null);

    aw.clearRetainingCapacity();
    const pa = [_][]const u8{ "--perf-json", "--tier", "general", "-workers", "1", spec_p };
    const rc2 = try run_cli(gpa, env, &pa, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), rc2);
    const p2 = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p2.deinit();
    const perf = p2.value.object.get("perf").?.object;
    try testing.expectEqualStrings("general", perf.get("tier").?.string);
    try testing.expectEqualStrings(@tagName(builtin.mode), perf.get("build_mode").?.string);
    try testing.expect(perf.get("ir_actions_total").?.integer >= 1);
    try testing.expect(perf.get("peak_table_bytes").?.integer > 0);
}
