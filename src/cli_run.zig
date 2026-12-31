//! Top-level `run_cli` dispatch: parse-error rendering, exclusive-mode checks and routing.

const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const mcp = @import("mcp.zig");
const skill = @import("skill.zig");
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const version = build_options.version;
const cli_check = @import("cli_check.zig");
const cli_conform = @import("cli_conform.zig");
const cli_env = @import("cli_env.zig");
const cli_gpu = @import("cli_gpu.zig");
const cli_json = @import("cli_json.zig");
const cli_observe = @import("cli_observe.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_prove = @import("cli_prove.zig");
const cli_trace = @import("cli_trace.zig");
const main = @import("main.zig");

const run_check = cli_check.run_check;
const run_conform_cli = cli_conform.run_conform_cli;
const run_debug_cli = cli_conform.run_debug_cli;
const EngineRunner = cli_env.EngineRunner;
const RunEnv = cli_env.RunEnv;
const run_dump_gpu_cli = cli_gpu.run_dump_gpu_cli;
const run_gpu_cli = cli_gpu.run_gpu_cli;
const write_json = cli_json.write_json;
const CliOptions = cli_opts.CliOptions;
const Diagnostic = cli_opts.Diagnostic;
const ParseError = cli_opts.ParseError;
const exit_usage = cli_opts.exit_usage;
const observation_cap = cli_opts.observation_cap;
const resolve_paths = cli_opts.resolve_paths;
const is_one_of = cli_parse.is_one_of;
const merge_library_dirs = cli_parse.merge_library_dirs;
const parse_command_line = cli_parse.parse_command_line;
const ic3_fallback_fmt = cli_prove.ic3_fallback_fmt;
const run_export_btor2_cli = cli_prove.run_export_btor2_cli;
const run_ic3_cli = cli_prove.run_ic3_cli;
const run_portfolio_cli = cli_prove.run_portfolio_cli;
const run_prove_cli = cli_prove.run_prove_cli;
const run_fix_cli = cli_trace.run_fix_cli;
const run_lsp_cli = cli_trace.run_lsp_cli;
const run_pcal_cli = cli_trace.run_pcal_cli;
const run_trace_cli = cli_trace.run_trace_cli;
const run_typecheck_cli = cli_trace.run_typecheck_cli;
const usage = main.usage;

pub fn write_parse_error(
    w: *std.Io.Writer,
    err: ParseError,
    diag: Diagnostic,
) std.Io.Writer.Error!void {
    assert(diag.arg.len < std.math.maxInt(u32));
    assert(diag.other.len < std.math.maxInt(u32));
    switch (err) {
        error.MissingValue => try w.print("Error: missing value for option {s}.\n", .{diag.arg}),
        error.BadWorkers => try w.print(
            "Error: Error: worker number or 'auto' required. But encountered {s}\n",
            .{diag.other},
        ),
        error.ZeroWorkers => try w.writeAll("Error: Error: at least one worker required.\n"),
        error.BadTier => try w.print(
            "Error: --tier expects auto, general, bitpack or compare. But encountered {s}\n",
            .{diag.other},
        ),
        error.BadTraceFormat => try w.print(
            "Error: unsupported trace format for {s}: {s}\n",
            .{ diag.arg, diag.other },
        ),
        error.BadGpuTarget => try w.print(
            "Error: --dump-gpu-kernel expects msl or cuda. But encountered {s}\n",
            .{diag.other},
        ),
        error.BadNumber => try w.print(
            "Error: numeric value required for {s}. But encountered {s}\n",
            .{ diag.arg, diag.other },
        ),
        error.MultipleSpecs => try w.print(
            "Error: more than one input files: {s} and {s}\n",
            .{ diag.arg, diag.other },
        ),
        error.MissingSpec => try w.print("Error: Missing input TLA+ module.\n{s}", .{usage}),
        error.UnknownOption => try w.print(
            "Error: unsupported option {s}\n{s}",
            .{ diag.arg, usage },
        ),
        error.UnsupportedMainClass => try w.print(
            "ttla java shim: unsupported main class {s}\n",
            .{diag.arg},
        ),
    }
}

fn dispatch_subcommand(
    gpa: std.mem.Allocator,
    env: RunEnv,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !?u8 {
    assert(env.cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    if (argv.len == 0) return null;
    const cmd = argv[0];
    if (std.mem.eql(u8, cmd, "pcal")) return try run_pcal_cli(gpa, env.io, argv[1..], w);
    if (std.mem.eql(u8, cmd, "conform")) return try run_conform_cli(gpa, env.io, argv[1..], w);
    if (std.mem.eql(u8, cmd, "typecheck")) return try run_typecheck_cli(gpa, env, argv[1..], w);
    if (std.mem.eql(u8, cmd, "lsp")) return try run_lsp_cli(gpa, env.io, argv[1..], w);
    if (std.mem.eql(u8, cmd, "mcp")) {
        return try mcp.run_mcp_cli(gpa, env.io, argv[1..], w);
    }
    if (std.mem.eql(u8, cmd, "skill")) return try skill.run_skill_cli(argv[1..], w);
    if (std.mem.eql(u8, cmd, "explain")) {
        return try tiger_tla.error_codes.run_explain_cli(argv[1..], w);
    }
    if (std.mem.eql(u8, cmd, "fix")) return try run_fix_cli(gpa, env.io, argv[1..], w);
    if (std.mem.eql(u8, cmd, "observe")) {
        return try cli_observe.run_observe_cli(gpa, env, argv[1..], w);
    }
    if (std.mem.eql(u8, cmd, "debug")) return try run_debug_cli(gpa, env, argv[1..], w);
    return dispatch_quality_subcommand(gpa, env, argv, w);
}

/// Runs the CLI with `argv` (without the program name); returns the process exit code.
pub fn run_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    argv: []const []const u8,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(env.cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    if (try dispatch_subcommand(gpa, env, argv, w)) |code| return code;
    var diag: Diagnostic = .{};
    const opts = parse_command_line(env.prog_name, argv, env.cpu_count, &diag) catch |err| {
        try write_parse_error(w, err, diag);
        return exit_usage;
    };
    if (opts.help) {
        try w.writeAll(usage);
        return 0;
    }
    if (opts.show_version) {
        try w.print("ttla {s} (tiger-tla)\n", .{version});
        return 0;
    }
    if (try check_conflicting_modes(&opts, w)) |rc| return rc;
    var paths = try resolve_paths(gpa, opts.spec.?, opts.config);
    defer if (!env.skip_teardown) paths.deinit(gpa);
    const merged_libs = try merge_library_dirs(gpa, opts.library_dirs(), env.env_library_dirs);
    defer if (!env.skip_teardown) gpa.free(merged_libs);
    if (opts.dump_gpu_target != null) {
        return run_dump_gpu_cli(gpa, env, &opts, &paths, merged_libs, w);
    }
    if (opts.gpu_sim or opts.gpu) {
        return run_gpu_cli(gpa, env, &opts, &paths, merged_libs, runner, w);
    }
    if (opts.prove) return run_prove_cli(gpa, env, &opts, &paths, merged_libs, w);
    if (opts.trace_path != null) return run_trace_cli(gpa, env, &opts, &paths, merged_libs, w);
    if (opts.vacuity or opts.observation_count > 0) {
        return tiger_tla.vacuity.run_flag_cli(gpa, env.io, paths.spec_path, paths.config_path, .{
            .check_vacuity = opts.vacuity,
            .observations = opts.observations(),
            .workers = opts.workers,
            .check_deadlock = opts.check_deadlock,
            .json_output = opts.json,
            .library_dirs = merged_libs,
        }, w);
    }
    if (opts.export_btor2_path != null) {
        return run_export_btor2_cli(gpa, env, &opts, &paths, merged_libs, w);
    }
    if (opts.portfolio) return run_portfolio_cli(gpa, env, &opts, &paths, merged_libs, w);
    if (opts.symbolic_ic3) {
        const p = &paths;
        const dl = opts.check_deadlock;
        const fb = tiger_tla.btor2.ic3_fallback_reason_file;
        if (try fb(gpa, env.io, p.spec_path, p.config_path, merged_libs, dl)) |why| {
            if (!opts.json and !opts.terse) try w.print(ic3_fallback_fmt, .{why});
            return run_check(gpa, env, &opts, &paths, merged_libs, runner, w);
        }
        return run_ic3_cli(gpa, env, &opts, &paths, merged_libs, w);
    }
    return run_check(gpa, env, &opts, &paths, merged_libs, runner, w);
}

fn push_mode(out: *[12][]const u8, count: *usize, flag: []const u8) void {
    assert(flag.len > 0);
    assert(count.* < out.len);
    out[count.*] = flag;
    count.* += 1;
    assert(count.* <= out.len);
}

pub fn collect_active_modes(opts: *const CliOptions, out: *[12][]const u8) usize {
    assert(opts.workers >= 1);
    assert(opts.observation_count <= observation_cap);
    var count: usize = 0;
    if (opts.dump_gpu_target != null) push_mode(out, &count, "--dump-gpu-kernel");
    if (opts.gpu) push_mode(out, &count, "--gpu");
    if (opts.gpu_sim) push_mode(out, &count, "--gpu-sim");
    if (opts.prove) push_mode(out, &count, "--prove");
    if (opts.trace_path != null) push_mode(out, &count, "--trace");
    if (opts.vacuity or opts.observation_count > 0) {
        push_mode(out, &count, if (opts.vacuity) "--vacuity" else "--observation");
    }
    if (opts.export_btor2_path != null) push_mode(out, &count, "--export-btor2");
    if (opts.portfolio) {
        push_mode(out, &count, "--portfolio");
    } else if (opts.symbolic_ic3) {
        push_mode(out, &count, if (opts.ic3_solver != null) "--ic3-solver" else "--symbolic=ic3");
    }
    if (opts.symbolic) push_mode(out, &count, "--symbolic");
    if (opts.simulate) push_mode(out, &count, "-simulate");
    assert(count <= out.len);
    return count;
}

fn check_conflicting_modes(
    opts: *const CliOptions,
    w: *std.Io.Writer,
) std.Io.Writer.Error!?u8 {
    assert(opts.workers >= 1);
    assert(types.CheckStatus.config_error.exit_code() == 151);
    var modes: [12][]const u8 = undefined;
    const count = collect_active_modes(opts, &modes);
    if (count <= 1) return null;
    var buf: [512]u8 = undefined;
    var mw: std.Io.Writer = .fixed(&buf);
    mw.writeAll("Conflicting mode flags: ") catch unreachable;
    for (modes[0..count], 0..) |flag, idx| {
        if (idx > 0) mw.writeAll(", ") catch unreachable;
        mw.writeAll(flag) catch unreachable;
    }
    mw.writeAll(" cannot be combined.") catch unreachable;
    const msg = mw.buffered();
    assert(msg.len > "Conflicting mode flags: ".len);
    if (opts.json) {
        const res: types.CheckResult = .{ .status = .config_error, .message = msg };
        try write_json(w, &res);
    } else {
        try w.print("Error: {s}\n", .{msg});
    }
    return types.CheckStatus.config_error.exit_code();
}

fn dispatch_quality_subcommand(
    gpa: std.mem.Allocator,
    env: RunEnv,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !?u8 {
    assert(env.cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    if (argv.len == 0) return null;
    if (std.mem.eql(u8, argv[0], "mutate")) {
        return try tiger_tla.mutate.run_cli(
            gpa,
            env.io,
            env.cpu_count,
            env.env_library_dirs,
            argv[1..],
            w,
        );
    }
    if (std.mem.eql(u8, argv[0], "quality")) {
        return try tiger_tla.vacuity.run_quality_cli(
            gpa,
            env.io,
            env.cpu_count,
            env.env_library_dirs,
            argv[1..],
            w,
        );
    }
    if (std.mem.eql(u8, argv[0], "suite")) {
        return try tiger_tla.suite.run_cli(
            gpa,
            env.io,
            env.cpu_count,
            env.env_library_dirs,
            argv[1..],
            w,
        );
    }
    return null;
}

pub fn fast_info_text(argv: []const []const u8) ?[]const u8 {
    assert(argv.len < std.math.maxInt(u32));
    if (argv.len != 1) return null;
    assert(argv[0].len < std.math.maxInt(u32));
    if (is_one_of(argv[0], &.{ "-version", "--version" })) {
        return "ttla " ++ version ++ " (tiger-tla)\n";
    }
    if (is_one_of(argv[0], &.{ "--help", "-help", "-h" })) {
        return usage;
    }
    return null;
}

pub fn needs_cpu_count(argv: []const []const u8) bool {
    assert(argv.len < std.math.maxInt(u32));
    if (argv.len == 0) return false;
    assert(argv[0].len < std.math.maxInt(u32));
    return !std.mem.eql(u8, argv[0], "pcal") and
        !std.mem.eql(u8, argv[0], "conform") and
        !std.mem.eql(u8, argv[0], "typecheck") and
        !std.mem.eql(u8, argv[0], "lsp") and
        !std.mem.eql(u8, argv[0], "debug");
}
