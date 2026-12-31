//! The `--gpu`, `--gpu-sim` and `--dump-gpu-kernel` CLI modes.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const cli_check = @import("cli_check.zig");
const cli_env = @import("cli_env.zig");
const cli_json = @import("cli_json.zig");
const cli_opts = @import("cli_opts.zig");
const cli_report = @import("cli_report.zig");

const run_check = cli_check.run_check;
const EngineRunner = cli_env.EngineRunner;
const RunEnv = cli_env.RunEnv;
const elapsed_since = cli_env.elapsed_since;
const now_timestamp = cli_env.now_timestamp;
const write_file_path = cli_env.write_file_path;
const write_json_opts = cli_json.write_json_opts;
const CliOptions = cli_opts.CliOptions;
const SpecPaths = cli_opts.SpecPaths;
const workers_max = cli_opts.workers_max;
const Reporter = cli_report.Reporter;
const write_finished = cli_report.write_finished;
const write_header = cli_report.write_header;
const write_report = cli_report.write_report;

pub fn run_dump_gpu_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    const target = opts.dump_gpu_target.?;
    assert(paths.spec_path.len > 0);
    assert(@backingInt(target) <= 1);
    var loaded: tiger_tla.gpu_ir.LoadedEnv = undefined;
    loaded.load_file(gpa, env.io, paths.spec_path, paths.config_path, library_dirs) catch |err| {
        try w.print("Error: failed to load {s}: {s}\n", .{ paths.spec_path, @errorName(err) });
        return 150;
    };
    defer if (!env.skip_teardown) loaded.deinit(gpa);
    var diag: tiger_tla.gpu_ir.LowerDiag = .{};
    var prog = tiger_tla.gpu_ir.lower_env(
        gpa,
        &loaded.env,
        opts.check_options(),
        &diag,
    ) catch |err| switch (err) {
        error.GpuUnsupported => {
            try w.print("Error: GPU kernel lowering declined: {s}\n", .{diag.reason});
            return types.CheckStatus.runtime_error.exit_code();
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer if (!env.skip_teardown) prog.deinit(gpa);
    const src = try tiger_tla.gpu_msl.emit_kernel(gpa, &prog, target);
    defer if (!env.skip_teardown) gpa.free(src);
    if (opts.dump_gpu_path) |out_path| {
        if (!std.mem.eql(u8, out_path, "-")) {
            try write_file_path(env.io, out_path, src);
            return 0;
        }
    }
    try w.writeAll(src);
    return 0;
}

pub fn gpu_fallback_opts(opts: *const CliOptions, cpu_count: u32) CliOptions {
    assert(opts.workers >= 1);
    assert(cpu_count >= 1);
    var out = opts.*;
    if (!opts.workers_explicit and opts.gpu and !opts.gpu_sim) {
        out.workers = @min(cpu_count, workers_max);
        out.auto_workers = true;
    }
    assert(out.workers >= 1);
    assert(out.workers <= workers_max);
    return out;
}

fn run_gpu_cpu_fallback(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.gpu or opts.gpu_sim);
    assert(paths.spec_path.len > 0);
    const fb = gpu_fallback_opts(opts, env.cpu_count);
    return run_check(gpa, env, &fb, paths, library_dirs, runner, w);
}

fn fallback_gpu_liveness(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.gpu or opts.gpu_sim);
    assert(paths.spec_path.len > 0);
    if (!opts.json and !opts.terse) {
        const flag = if (opts.gpu_sim) "--gpu-sim" else "--gpu";
        try w.print("GPU ({s}): spec has liveness properties; using CPU.\n", .{flag});
    }
    return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
}

fn emit_gpu_check_result(
    env: RunEnv,
    opts: *const CliOptions,
    start: std.Io.Timestamp,
    result: *const types.CheckResult,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.gpu or opts.gpu_sim);
    assert(result.distinct <= result.generated or result.generated == 0);
    assert(env.cpu_count >= 1);
    if (opts.json) {
        try write_json_opts(w, result, opts.perf_report, elapsed_since(env.io, start));
        return result.exit_code();
    }
    const rep: Reporter = .{ .w = w, .tool = opts.tool };
    var ts_buf: [19]u8 = undefined;
    try write_header(rep, opts.workers, env.cpu_count);
    const ts = now_timestamp(env, &ts_buf);
    try write_report(rep, result, ts);
    try write_finished(rep, elapsed_since(env.io, start), opts.tool, ts);
    return result.exit_code();
}

fn gpu_options_supported(opts: *const CliOptions) bool {
    assert(opts.gpu or opts.gpu_sim);
    assert(opts.workers > 0);
    if (tiger_tla.aot.options_decline(opts.check_options()) != null) return false;
    return !opts.exact_keys and opts.fp_mem_mib == 0 and !opts.unicode and !opts.auto_cfg and
        opts.dump_mermaid == null and opts.dump_svg == null and opts.dump_itf == null;
}

pub fn run_gpu_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.gpu or opts.gpu_sim);
    assert(paths.spec_path.len > 0);
    if (!gpu_options_supported(opts)) {
        return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
    }
    if (!opts.gpu_sim and !tiger_tla.gpu_metal.is_available()) {
        if (!opts.json and !opts.terse) {
            try w.writeAll("GPU (--gpu): Metal unavailable on this host; falling back to CPU.\n");
        }
        return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
    }
    var loaded: tiger_tla.gpu_ir.LoadedEnv = undefined;
    loaded.load_file(gpa, env.io, paths.spec_path, paths.config_path, library_dirs) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
    };
    defer if (!env.skip_teardown) loaded.deinit(gpa);
    loaded.env.ctx.echo = !opts.json and !opts.terse;
    loaded.env.ctx.config.deadlock = opts.check_deadlock and loaded.env.check_deadlock;
    loaded.env.ctx.config.workers = opts.workers;
    if (try tiger_tla.simulate.check_assumptions_failure(gpa, &loaded.env)) |af_in| {
        var af = af_in;
        defer if (!env.skip_teardown) af.deinit(gpa);
        return emit_gpu_check_result(env, opts, std.Io.Timestamp.now(env.io, .awake), &af, w);
    }
    if (loaded.env.live_props.items.len > 0) {
        return fallback_gpu_liveness(gpa, env, opts, paths, library_dirs, runner, w);
    }
    var diag: tiger_tla.gpu_ir.LowerDiag = .{};
    var prog = tiger_tla.gpu_ir.lower_env(
        gpa,
        &loaded.env,
        opts.check_options(),
        &diag,
    ) catch |err| switch (err) {
        error.GpuUnsupported => {
            if (!opts.json and !opts.terse) {
                try w.print("GPU lowering declined ({s}). Using CPU.\n", .{diag.reason});
            }
            return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer if (!env.skip_teardown) prog.deinit(gpa);
    return execute_gpu_prog(gpa, env, opts, paths, library_dirs, &loaded.env, &prog, runner, w);
}

fn execute_gpu_prog(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    model_env: *tiger_tla.eval.ModelEnv,
    prog: *const tiger_tla.gpu_ir.GpuProgram,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(prog.vars.len > 0);
    assert(opts.gpu or opts.gpu_sim);
    if (prog.has_liveness) {
        return fallback_gpu_liveness(gpa, env, opts, paths, library_dirs, runner, w);
    }
    const start = std.Io.Timestamp.now(env.io, .awake);
    const gpu_cfg: tiger_tla.gpu_sim.GpuRunConfig = if (opts.gpu_sim)
        .{ .check_deadlock = opts.check_deadlock }
    else
        .{
            .initial_table_pow2 = 22,
            .max_table_pow2 = tiger_tla.gpu_metal.max_metal_table_pow2,
            .check_deadlock = opts.check_deadlock,
        };
    const gpu_res = if (opts.gpu_sim)
        try tiger_tla.gpu_sim.run_sim(gpa, prog, gpu_cfg)
    else
        tiger_tla.gpu_metal.run_metal(gpa, prog, gpu_cfg, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                if (!opts.json and !opts.terse) {
                    try w.print(
                        "GPU (--gpu): Metal fallback ({s}); using CPU.\n",
                        .{@errorName(err)},
                    );
                }
                return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
            },
        };
    if (!opts.gpu_sim and gpu_res.status == .runtime_error) {
        if (!opts.json and !opts.terse) {
            try w.print(
                "GPU (--gpu): Metal fallback ({s}); using CPU.\n",
                .{@tagName(gpu_res.violation)},
            );
        }
        return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
    }
    switch (gpu_res.status) {
        .invariant, .deadlock, .action_property => return handle_gpu_violation(
            gpa,
            env,
            opts,
            paths,
            library_dirs,
            model_env,
            prog,
            gpu_cfg,
            gpu_res,
            start,
            runner,
            w,
        ),
        else => {},
    }
    var result = try gpu_res.to_check_result(gpa);
    defer if (!env.skip_teardown) result.deinit(gpa);
    return emit_gpu_check_result(env, opts, start, &result, w);
}

fn handle_gpu_violation(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    model_env: *tiger_tla.eval.ModelEnv,
    prog: *const tiger_tla.gpu_ir.GpuProgram,
    gpu_cfg: tiger_tla.gpu_sim.GpuRunConfig,
    gpu_res: tiger_tla.gpu_sim.GpuRunResult,
    start: std.Io.Timestamp,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(prog.vars.len > 0);
    assert(gpu_res.status != .ok);
    const wants_export = opts.dump_itf != null or
        opts.dump_mermaid != null or
        opts.dump_svg != null or
        opts.dump_trace_count > 0;
    if (!opts.gpu_sim and gpu_res.used_metal and !wants_export) {
        if (try try_gpu_rerun_trace(gpa, model_env, prog, opts, gpu_cfg, gpu_res)) |r| {
            var res = r;
            defer if (!env.skip_teardown) res.deinit(gpa);
            return emit_gpu_check_result(env, opts, start, &res, w);
        }
    }
    var replay = opts.*;
    replay.workers = 1;
    replay.auto_workers = false;
    replay.tier_mode = .force_general;
    return cli_check.run_checked(
        gpa,
        env,
        &replay,
        paths,
        library_dirs,
        runner,
        w,
        gpu_res.status,
    );
}

fn try_gpu_rerun_trace(
    gpa: std.mem.Allocator,
    model_env: *tiger_tla.eval.ModelEnv,
    prog: *const tiger_tla.gpu_ir.GpuProgram,
    opts: *const CliOptions,
    gpu_cfg: tiger_tla.gpu_sim.GpuRunConfig,
    gpu_res: tiger_tla.gpu_sim.GpuRunResult,
) !?types.CheckResult {
    const words = tiger_tla.gpu_metal_trace.reconstruct_witness_words(
        gpa,
        prog,
        gpu_cfg,
        &gpu_res,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    } orelse return null;
    defer gpa.free(words);
    return tiger_tla.gpu_metal_trace.format_gpu_trace_result(
        gpa,
        model_env,
        prog,
        opts.check_options(),
        gpu_res,
        words,
    );
}
