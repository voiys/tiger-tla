//! The `--prove`, `--export-btor2`, `--symbolic=ic3` and `--portfolio` CLI modes.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const cli_env = @import("cli_env.zig");
const cli_json = @import("cli_json.zig");
const cli_opts = @import("cli_opts.zig");
const cli_report = @import("cli_report.zig");

const RunEnv = cli_env.RunEnv;
const elapsed_since = cli_env.elapsed_since;
const now_timestamp = cli_env.now_timestamp;
const write_json_opts = cli_json.write_json_opts;
const CliOptions = cli_opts.CliOptions;
const SpecPaths = cli_opts.SpecPaths;
const Reporter = cli_report.Reporter;
const write_finished = cli_report.write_finished;
const write_report = cli_report.write_report;
const write_starting = cli_report.write_starting;
const write_symbolic_notice = cli_report.write_symbolic_notice;

fn prove_exit_code(triage: tiger_tla.symbolic.CtiTriage) u8 {
    assert(@backingInt(triage) < 5);
    assert(types.CheckStatus.invariant.exit_code() == 12);
    return switch (triage) {
        .proved => 0,
        .init_violated, .reachable_bug, .unreachable_strengthen_inv => blk: {
            break :blk types.CheckStatus.invariant.exit_code();
        },
        .unknown => types.CheckStatus.runtime_error.exit_code(),
    };
}

pub fn run_prove_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.prove);
    assert(paths.spec_path.len > 0);
    const start = std.Io.Timestamp.now(env.io, .awake);
    const rep: Reporter = .{ .w = w, .tool = opts.tool };
    var ts_buf: [19]u8 = undefined;
    try write_starting(env, opts, rep, &ts_buf);
    var check_opts = opts.check_options();
    check_opts.skip_teardown = env.skip_teardown;
    check_opts.library_dirs = library_dirs;
    var res = try tiger_tla.pipeline.prove_file(
        gpa,
        env.io,
        paths.spec_path,
        paths.config_path,
        check_opts,
    );
    defer if (!env.skip_teardown) res.deinit(gpa);
    if (opts.json) {
        const json_text = try res.format_json(gpa);
        defer if (!env.skip_teardown) gpa.free(json_text);
        try w.writeAll(json_text);
        try w.writeByte('\n');
        return prove_exit_code(res.triage);
    }
    const text = try res.format_text(gpa, opts.diff_trace);
    defer if (!env.skip_teardown) gpa.free(text);
    try w.writeAll(text);
    const ts = now_timestamp(env, &ts_buf);
    try write_finished(rep, elapsed_since(env.io, start), opts.tool, ts);
    return prove_exit_code(res.triage);
}

pub fn run_export_btor2_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    const out_path = opts.export_btor2_path.?;
    assert(out_path.len > 0);
    assert(paths.spec_path.len > 0);
    var sum = try tiger_tla.btor2.export_file(
        gpa,
        env.io,
        paths.spec_path,
        paths.config_path,
        library_dirs,
        out_path,
        .{ .check_deadlock = opts.check_deadlock },
    );
    defer if (!env.skip_teardown) sum.deinit(gpa);
    if (opts.json) {
        try w.print(
            "{{\"status\":\"{s}\",\"states\":{d},\"inputs\":{d},\"actions\":{d}," ++
                "\"bad\":{d},\"constraints\":{d},\"nodes\":{d}}}\n",
            .{
                if (sum.ok) "ok" else "runtime_error",
                sum.state_count,
                sum.input_count,
                sum.action_count,
                sum.bad_count,
                sum.constraint_count,
                sum.node_count,
            },
        );
        return if (sum.ok) 0 else types.CheckStatus.runtime_error.exit_code();
    }
    if (!sum.ok) {
        try w.print("Error: {s}\n", .{sum.message orelse "BTOR2 export failed."});
        return types.CheckStatus.runtime_error.exit_code();
    }
    try w.print(
        "Exported BTOR2 to {s} (states={d}, inputs={d}, actions={d}, bad={d}, nodes={d}).\n",
        .{
            out_path,
            sum.state_count,
            sum.input_count,
            sum.action_count,
            sum.bad_count,
            sum.node_count,
        },
    );
    return 0;
}

pub const ic3_fallback_fmt = "IC3 (--symbolic=ic3): {s}; using the explicit engine.\n";

pub fn run_ic3_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.symbolic_ic3);
    assert(paths.spec_path.len > 0);
    const start = std.Io.Timestamp.now(env.io, .awake);
    const rep: Reporter = .{ .w = w, .tool = opts.tool };
    var ts_buf: [19]u8 = undefined;
    try write_starting(env, opts, rep, &ts_buf);
    var res = try tiger_tla.btor2.run_ic3_file(
        gpa,
        env.io,
        paths.spec_path,
        paths.config_path,
        library_dirs,
        .{
            .solver_path = opts.ic3_solver,
            .path_env = env.env_path,
            .check_deadlock = opts.check_deadlock,
            .max_depth = opts.symbolic_depth,
            .diff_trace = opts.diff_trace,
        },
    );
    defer if (!env.skip_teardown) res.deinit(gpa);
    return emit_check_result(env, opts, rep, start, &ts_buf, &res, w);
}

pub fn run_portfolio_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.portfolio);
    assert(paths.spec_path.len > 0);
    const start = std.Io.Timestamp.now(env.io, .awake);
    const rep: Reporter = .{ .w = w, .tool = opts.tool };
    var ts_buf: [19]u8 = undefined;
    try write_starting(env, opts, rep, &ts_buf);
    var check_opts = opts.check_options();
    check_opts.skip_teardown = env.skip_teardown;
    check_opts.library_dirs = library_dirs;
    const p_opts: tiger_tla.portfolio.PortfolioOptions = .{
        .hunters = opts.hunters,
        .check_opts = check_opts,
        .enable_ic3 = opts.symbolic_ic3,
        .ic3_solver = opts.ic3_solver,
        .ic3_path_env = env.env_path,
    };
    var out = try tiger_tla.portfolio.run_file(
        gpa,
        env.io,
        paths.spec_path,
        paths.config_path,
        library_dirs,
        p_opts,
    );
    defer if (!env.skip_teardown) out.deinit(gpa);
    if (!opts.json and !opts.terse) {
        try rep.msg(
            2185,
            Reporter.cls_none,
            "Portfolio: winner={s}, hunters={d}, hunter_states={d}, hunter_traces={d}",
            .{ out.winner.label(), out.hunters_launched, out.hunter_states, out.hunter_traces },
        );
    }
    return emit_check_result(env, opts, rep, start, &ts_buf, &out.result, w);
}

fn emit_check_result(
    env: RunEnv,
    opts: *const CliOptions,
    rep: Reporter,
    start: std.Io.Timestamp,
    ts_buf: *[19]u8,
    result: *const types.CheckResult,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.workers >= 1);
    assert(result.distinct <= result.generated or result.generated == 0);
    if (opts.json) {
        try write_json_opts(w, result, opts.perf_report, elapsed_since(env.io, start));
        return result.exit_code();
    }
    const ts = now_timestamp(env, ts_buf);
    if (result.symbolic_active and !opts.terse) try write_symbolic_notice(rep, result);
    try write_report(rep, result, ts);
    try write_finished(rep, elapsed_since(env.io, start), opts.tool, ts);
    return result.exit_code();
}
