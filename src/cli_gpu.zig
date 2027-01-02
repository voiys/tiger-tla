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
const write_perf_report = cli_json.write_perf_report;
const CliOptions = cli_opts.CliOptions;
const SpecPaths = cli_opts.SpecPaths;
const workers_max = cli_opts.workers_max;
const Reporter = cli_report.Reporter;
const write_auto_sym_notice = cli_report.write_auto_sym_notice;
const write_finished = cli_report.write_finished;
const write_header = cli_report.write_header;
const write_por_notice = cli_report.write_por_notice;
const write_report = cli_report.write_report;
const write_starting = cli_report.write_starting;
const write_symbolic_notice = cli_report.write_symbolic_notice;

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

fn emit_cpu_result(
    env: RunEnv,
    opts: *const CliOptions,
    start: std.Io.Timestamp,
    result: *const types.CheckResult,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.workers >= 1);
    assert(env.cpu_count >= 1);
    if (opts.json) {
        try write_json_opts(w, result, opts.perf_report, elapsed_since(env.io, start));
        return result.exit_code();
    }
    const rep: Reporter = .{ .w = w, .tool = opts.tool };
    var ts_buf: [19]u8 = undefined;
    const ts = now_timestamp(env, &ts_buf);
    if (opts.por and !opts.terse) try write_por_notice(rep, result);
    if (opts.auto_symmetry and !opts.terse) try write_auto_sym_notice(rep, result);
    if (result.symbolic_active and !opts.terse) try write_symbolic_notice(rep, result);
    const elapsed_ms = elapsed_since(env.io, start);
    try write_report(rep, result, ts);
    try write_finished(rep, elapsed_ms, opts.tool, ts);
    if (opts.perf_report) try write_perf_report(w, opts.*, env, result, elapsed_ms);
    return result.exit_code();
}

const GpuCliCtx = struct {
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    runner: EngineRunner,
    start: std.Io.Timestamp,
    w: *std.Io.Writer,
};

fn run_loaded_cpu_fallback(
    c: GpuCliCtx,
    model: *tiger_tla.pipeline_base.Model,
) !u8 {
    assert(c.opts.gpu or c.opts.gpu_sim);
    assert(model.env_ready);
    if (c.opts.use_cache or c.runner.run_fn != cli_env.pipeline_runner.run_fn) {
        return run_gpu_cpu_fallback(
            c.gpa,
            c.env,
            c.opts,
            c.paths,
            c.library_dirs,
            c.runner,
            c.w,
        );
    }
    const fb = gpu_fallback_opts(c.opts, c.env.cpu_count);
    const rep: Reporter = .{ .w = c.w, .tool = fb.tool };
    var ts_buf: [19]u8 = undefined;
    try write_starting(c.env, &fb, rep, &ts_buf);
    var fb_opts = fb.check_options();
    fb_opts.skip_teardown = c.env.skip_teardown;
    fb_opts.library_dirs = c.library_dirs;
    model.env.reset_scratch();
    model.env.ctx.assert_failed = false;
    tiger_tla.pipeline_base.apply_tlc_config_with_time(c.env.io, &model.env, fb_opts);
    const invalid = tiger_tla.intern.invalid_id;
    var result: types.CheckResult = if (model.cfg.spec_name == invalid and
        model.cfg.init_name == invalid)
        try tiger_tla.pipeline_base.constant_only(c.gpa, model)
    else
        (try tiger_tla.pipeline_exec.run_uncached_model(
            c.gpa,
            c.env.io,
            model,
            fb_opts,
            null,
        )).result;
    defer if (!c.env.skip_teardown) result.deinit(c.gpa);
    result.elapsed_ms = elapsed_since(c.env.io, c.start);
    return emit_cpu_result(c.env, &fb, c.start, &result, c.w);
}

fn fallback_gpu_liveness_loaded(
    c: GpuCliCtx,
    model: *tiger_tla.pipeline_base.Model,
) !u8 {
    assert(c.opts.gpu or c.opts.gpu_sim);
    assert(c.paths.spec_path.len > 0);
    if (!c.opts.json and !c.opts.terse) {
        const flag = if (c.opts.gpu_sim) "--gpu-sim" else "--gpu";
        try c.w.print("GPU ({s}): spec has liveness properties; using CPU.\n", .{flag});
    }
    return run_loaded_cpu_fallback(c, model);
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

fn emit_setup_failure(c: GpuCliCtx, res_in: types.CheckResult) !u8 {
    assert(res_in.status != .ok);
    assert(c.paths.spec_path.len > 0);
    var res = res_in;
    defer if (!c.env.skip_teardown) res.deinit(c.gpa);
    if (c.opts.use_cache or c.runner.run_fn != cli_env.pipeline_runner.run_fn) {
        return run_gpu_cpu_fallback(c.gpa, c.env, c.opts, c.paths, c.library_dirs, c.runner, c.w);
    }
    const fb = gpu_fallback_opts(c.opts, c.env.cpu_count);
    const rep: Reporter = .{ .w = c.w, .tool = fb.tool };
    var ts_buf: [19]u8 = undefined;
    try write_starting(c.env, &fb, rep, &ts_buf);
    res.elapsed_ms = elapsed_since(c.env.io, c.start);
    return emit_cpu_result(c.env, &fb, c.start, &res, c.w);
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
    const c: GpuCliCtx = .{
        .gpa = gpa,
        .env = env,
        .opts = opts,
        .paths = paths,
        .library_dirs = library_dirs,
        .runner = runner,
        .start = std.Io.Timestamp.now(env.io, .awake),
        .w = w,
    };
    const model = try tiger_tla.pipeline_base.Model.create(gpa);
    defer if (!env.skip_teardown) model.destroy(gpa);
    var load_opts = opts.check_options();
    load_opts.library_dirs = library_dirs;
    load_opts.skip_teardown = env.skip_teardown;
    if (try tiger_tla.pipeline_load.prepare_file_env(
        gpa,
        env.io,
        model,
        paths.spec_path,
        paths.config_path,
        load_opts,
        false,
    )) |setup_res| return emit_setup_failure(c, setup_res);
    const invalid = tiger_tla.intern.invalid_id;
    if (model.cfg.spec_name == invalid and model.cfg.init_name == invalid) {
        return run_loaded_cpu_fallback(c, model);
    }
    if (model.env.live_props.items.len > 0) return fallback_gpu_liveness_loaded(c, model);
    tiger_tla.pipeline_base.apply_tlc_config_with_time(env.io, &model.env, load_opts);
    model.env.ctx.echo = false;
    if (try tiger_tla.simulate.check_assumptions_failure(gpa, &model.env)) |af_in| {
        var af = af_in;
        defer if (!env.skip_teardown) af.deinit(gpa);
        return emit_gpu_check_result(env, opts, c.start, &af, w);
    }
    if (!opts.gpu_sim and !tiger_tla.aot_handoff.gpu_handoff.flying_start_disabled()) {
        return run_gpu_flying_cli(c, model);
    }
    return run_gpu_direct_cli(c, model);
}

fn run_gpu_direct_cli(c: GpuCliCtx, model: *tiger_tla.pipeline_base.Model) !u8 {
    assert(c.opts.gpu or c.opts.gpu_sim);
    assert(model.env_ready);
    var diag: tiger_tla.gpu_ir.LowerDiag = .{};
    var prog = tiger_tla.gpu_ir.lower_env(
        c.gpa,
        &model.env,
        c.opts.check_options(),
        &diag,
    ) catch |err| switch (err) {
        error.GpuUnsupported => {
            if (!c.opts.json and !c.opts.terse) {
                try c.w.print("GPU lowering declined ({s}). Using CPU.\n", .{diag.reason});
            }
            return run_loaded_cpu_fallback(c, model);
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer if (!c.env.skip_teardown) prog.deinit(c.gpa);
    return execute_gpu_prog(c, model, &prog);
}

fn replay_handoff_violation(c: GpuCliCtx, status: types.CheckStatus) !u8 {
    assert(status != .ok);
    assert(c.paths.spec_path.len > 0);
    var replay = c.opts.*;
    replay.workers = 1;
    replay.auto_workers = false;
    replay.tier_mode = .force_general;
    return cli_check.run_checked(
        c.gpa,
        c.env,
        &replay,
        c.paths,
        c.library_dirs,
        c.runner,
        c.w,
        status,
    );
}

fn run_gpu_flying_cli(
    c: GpuCliCtx,
    model: *tiger_tla.pipeline_base.Model,
) !u8 {
    assert(c.opts.gpu);
    assert(!c.opts.gpu_sim);
    assert(model.env_ready);
    const use_metal = tiger_tla.gpu_metal.is_available();
    const use_hip = !use_metal and tiger_tla.gpu_hip.is_available();
    if (!use_metal and !use_hip) {
        if (!c.opts.json and !c.opts.terse) {
            try c.w.writeAll(
                "GPU (--gpu): no Metal/HIP GPU available on this host; falling back to CPU.\n",
            );
        }
        return run_loaded_cpu_fallback(c, model);
    }
    const gpu_cfg = make_gpu_cfg(c.opts, use_hip);
    const fb = gpu_fallback_opts(c.opts, c.env.cpu_count);
    const handoff = tiger_tla.aot_handoff.gpu_handoff;
    const backend: handoff.Backend = if (use_metal) .metal else .hip;
    const out = try handoff.run_gpu_flying_start(
        c.gpa,
        c.env.io,
        &model.env,
        c.opts.check_options(),
        fb.workers,
        gpu_cfg,
        backend,
    );
    switch (out) {
        .checked => |res_in| {
            var res = res_in;
            defer if (!c.env.skip_teardown) res.deinit(c.gpa);
            return emit_gpu_check_result(c.env, c.opts, c.start, &res, c.w);
        },
        .violation => |v| return replay_handoff_violation(c, v.status),
        .declined => |why| {
            if (!c.opts.json and !c.opts.terse) {
                try c.w.print("GPU lowering declined ({s}). Using CPU.\n", .{why});
            }
            return run_loaded_cpu_fallback(c, model);
        },
    }
}

fn make_gpu_cfg(opts: *const CliOptions, use_hip: bool) tiger_tla.gpu_sim.GpuRunConfig {
    assert(opts.gpu or opts.gpu_sim);
    assert(opts.workers > 0);
    if (opts.gpu_sim) return .{ .check_deadlock = opts.check_deadlock };
    const max_pow: u6 = if (use_hip)
        tiger_tla.gpu_hip.max_hip_table_pow2
    else
        tiger_tla.gpu_metal.max_metal_table_pow2;
    return .{
        .initial_table_pow2 = 22,
        .max_table_pow2 = max_pow,
        .check_deadlock = opts.check_deadlock,
    };
}

fn dispatch_gpu_backend(
    gpa: std.mem.Allocator,
    opts: *const CliOptions,
    prog: *const tiger_tla.gpu_ir.GpuProgram,
    gpu_cfg: tiger_tla.gpu_sim.GpuRunConfig,
    use_metal: bool,
    backend_name: []const u8,
    w: *std.Io.Writer,
) !?tiger_tla.gpu_sim.GpuRunResult {
    assert(prog.vars.len > 0);
    assert(backend_name.len > 0);
    if (opts.gpu_sim) return try tiger_tla.gpu_sim.run_sim(gpa, prog, gpu_cfg);
    const res_or_err = if (use_metal)
        tiger_tla.gpu_metal.run_metal(gpa, prog, gpu_cfg, null)
    else
        tiger_tla.gpu_hip.run_hip(gpa, prog, gpu_cfg, null);
    const gpu_res = res_or_err catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            if (!opts.json and !opts.terse) {
                try w.print(
                    "GPU (--gpu): {s} fallback ({s}); using CPU.\n",
                    .{ backend_name, @errorName(err) },
                );
            }
            return null;
        },
    };
    if (gpu_res.status == .runtime_error) {
        if (!opts.json and !opts.terse) {
            try w.print(
                "GPU (--gpu): {s} fallback ({s}); using CPU.\n",
                .{ backend_name, @tagName(gpu_res.violation) },
            );
        }
        return null;
    }
    return gpu_res;
}

fn execute_gpu_prog(
    c: GpuCliCtx,
    model: *tiger_tla.pipeline_base.Model,
    prog: *const tiger_tla.gpu_ir.GpuProgram,
) !u8 {
    assert(prog.vars.len > 0);
    assert(c.opts.gpu or c.opts.gpu_sim);
    if (prog.has_liveness) return fallback_gpu_liveness_loaded(c, model);
    const use_metal = !c.opts.gpu_sim and tiger_tla.gpu_metal.is_available();
    const use_hip = !c.opts.gpu_sim and !use_metal and tiger_tla.gpu_hip.is_available();
    if (!c.opts.gpu_sim and !use_metal and !use_hip) {
        if (!c.opts.json and !c.opts.terse) {
            try c.w.writeAll(
                "GPU (--gpu): no Metal/HIP GPU available on this host; falling back to CPU.\n",
            );
        }
        return run_loaded_cpu_fallback(c, model);
    }
    const gpu_cfg = make_gpu_cfg(c.opts, use_hip);
    const backend_name: []const u8 = if (use_hip) "HIP" else "Metal";
    const gpu_res = (try dispatch_gpu_backend(
        c.gpa,
        c.opts,
        prog,
        gpu_cfg,
        use_metal,
        backend_name,
        c.w,
    )) orelse return run_loaded_cpu_fallback(c, model);
    switch (gpu_res.status) {
        .invariant, .deadlock, .action_property => return handle_gpu_violation(
            c.gpa,
            c.env,
            c.opts,
            c.paths,
            c.library_dirs,
            &model.env,
            prog,
            gpu_cfg,
            gpu_res,
            c.start,
            c.runner,
            c.w,
        ),
        else => {},
    }
    var result = try gpu_res.to_check_result(c.gpa);
    defer if (!c.env.skip_teardown) result.deinit(c.gpa);
    return emit_gpu_check_result(c.env, c.opts, c.start, &result, c.w);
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
    if (!opts.gpu_sim and (gpu_res.used_metal or gpu_res.used_hip) and !wants_export) {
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
    const words_opt = if (gpu_res.used_hip)
        tiger_tla.gpu_hip.reconstruct_witness_words(gpa, prog, gpu_cfg, &gpu_res) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            }
    else
        tiger_tla.gpu_metal_trace.reconstruct_witness_words(
            gpa,
            prog,
            gpu_cfg,
            &gpu_res,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
    const words = words_opt orelse return null;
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
