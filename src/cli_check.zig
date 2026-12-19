//! The plain model-check path: request building, engine run and result emission.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const cli_env = @import("cli_env.zig");
const cli_json = @import("cli_json.zig");
const cli_opts = @import("cli_opts.zig");
const cli_report = @import("cli_report.zig");

const EngineRequest = cli_env.EngineRequest;
const EngineRunner = cli_env.EngineRunner;
const RunEnv = cli_env.RunEnv;
const elapsed_since = cli_env.elapsed_since;
const now_timestamp = cli_env.now_timestamp;
const read_file_path = cli_env.read_file_path;
const write_file_path = cli_env.write_file_path;
const write_json_opts = cli_json.write_json_opts;
const write_perf_report = cli_json.write_perf_report;
const CliOptions = cli_opts.CliOptions;
const SpecPaths = cli_opts.SpecPaths;
const Reporter = cli_report.Reporter;
const write_auto_sym_notice = cli_report.write_auto_sym_notice;
const write_finished = cli_report.write_finished;
const write_por_notice = cli_report.write_por_notice;
const write_report = cli_report.write_report;
const write_starting = cli_report.write_starting;
const write_symbolic_notice = cli_report.write_symbolic_notice;

pub fn run_check(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.spec != null);
    assert(paths.spec_path.len > 0);
    const start = std.Io.Timestamp.now(env.io, .awake);
    const rep: Reporter = .{ .w = w, .tool = opts.tool };
    var ts_buf: [19]u8 = undefined;
    try write_starting(env, opts, rep, &ts_buf);
    var check_opts = opts.check_options();
    check_opts.skip_teardown = env.skip_teardown;
    check_opts.library_dirs = library_dirs;
    const request: EngineRequest = .{
        .io = env.io,
        .spec_path = paths.spec_path,
        .config_path = paths.config_path,
        .options = check_opts,
    };
    var result: types.CheckResult = .{};
    defer if (!env.skip_teardown) result.deinit(gpa);
    try execute_check_request(gpa, env, opts, &request, runner, &result);
    if (opts.dump_itf) |itf_path| {
        try write_dump_itf(gpa, env.io, itf_path, paths.spec_path, &result);
    }
    try export_trace_viz(gpa, env.io, opts, paths, library_dirs, &result);
    if (opts.json) {
        try write_json_opts(w, &result, opts.perf_report, elapsed_since(env.io, start));
        return result.exit_code();
    }
    const ts = now_timestamp(env, &ts_buf);
    if (opts.por and !opts.terse) try write_por_notice(rep, &result);
    if (opts.auto_symmetry and !opts.terse) try write_auto_sym_notice(rep, &result);
    if (result.symbolic_active and !opts.terse) try write_symbolic_notice(rep, &result);
    const elapsed_ms = elapsed_since(env.io, start);
    try write_report(rep, &result, ts);
    try write_finished(rep, elapsed_ms, opts.tool, ts);
    if (opts.perf_report) try write_perf_report(w, opts.*, env, &result, elapsed_ms);
    return result.exit_code();
}

fn read_optional_config(
    gpa: std.mem.Allocator,
    io: std.Io,
    config_path: []const u8,
    result: *types.CheckResult,
) !union(enum) { found: []u8, missing, failed } {
    assert(config_path.len > 0);
    assert(result.status == .ok);
    if (read_file_path(gpa, io, config_path)) |bytes| {
        return .{ .found = bytes };
    } else |err| switch (err) {
        error.FileNotFound => return .missing,
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            result.* = .{
                .status = .config_error,
                .message = try std.fmt.allocPrint(
                    gpa,
                    "TLC encountered the following error reading the configuration file " ++
                        "{s}:\n{s}",
                    .{ config_path, @errorName(err) },
                ),
            };
            return .failed;
        },
    }
}

fn execute_check_request(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    request: *const EngineRequest,
    runner: EngineRunner,
    result: *types.CheckResult,
) !void {
    assert(request.spec_path.len > 0);
    assert(request.config_path.len > 0);
    if (!opts.unicode and !opts.auto_cfg) {
        runner.run(gpa, request, result) catch |err| {
            result.deinit(gpa);
            result.* = .{ .status = .runtime_error, .message = try gpa.dupe(u8, @errorName(err)) };
        };
        return;
    }
    const raw_tla = read_file_path(gpa, env.io, request.spec_path) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        result.* = .{
            .status = .parse_error,
            .message = try std.fmt.allocPrint(
                gpa,
                "Cannot read {s}: {s}",
                .{ request.spec_path, @errorName(err) },
            ),
        };
        return;
    };
    defer if (!env.skip_teardown) gpa.free(raw_tla);
    var norm_res: ?tiger_tla.unicode_norm.FixResult = null;
    defer if (!env.skip_teardown) if (norm_res) |*nr| nr.deinit(gpa);
    if (opts.unicode) {
        norm_res = try tiger_tla.unicode_norm.normalize_unicode(gpa, raw_tla);
    }
    const tla_src = if (norm_res) |*nr| nr.output else raw_tla;
    const tla_changed = if (norm_res) |*nr| nr.changed else false;
    const cfg_opt = try read_optional_config(gpa, env.io, request.config_path, result);
    const cfg_disk: ?[]u8 = switch (cfg_opt) {
        .found => |bytes| bytes,
        .missing => null,
        .failed => return,
    };
    defer if (!env.skip_teardown) if (cfg_disk) |c| gpa.free(c);
    var inferred: ?tiger_tla.unicode_norm.InferredCfg = null;
    defer if (!env.skip_teardown) if (inferred) |*ic| ic.deinit(gpa);
    if (cfg_disk == null and opts.auto_cfg and opts.config == null) {
        inferred = try tiger_tla.unicode_norm.infer_cfg(gpa, tla_src);
    }
    if (!tla_changed and inferred == null) {
        runner.run(gpa, request, result) catch |err| {
            result.deinit(gpa);
            result.* = .{ .status = .runtime_error, .message = try gpa.dupe(u8, @errorName(err)) };
        };
        return;
    }
    const cfg_src: ?[]const u8 = if (cfg_disk) |c|
        c
    else if (inferred) |*ic|
        ic.cfg_text
    else
        null;
    result.* = tiger_tla.pipeline.check_buffers(gpa, env.io, tla_src, cfg_src, request.options);
}

fn export_trace_viz(
    gpa: std.mem.Allocator,
    io: std.Io,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    res: *const types.CheckResult,
) !void {
    assert(paths.spec_path.len > 0);
    assert(opts.workers >= 1);
    if (opts.dump_mermaid == null and opts.dump_svg == null) return;
    const meta: tiger_tla.trace_viz.TraceMeta = .{
        .status = res.status,
        .violated_name = res.violated_name,
        .loop_to = res.loop_to,
        .title = std.fs.path.basename(paths.spec_path),
    };
    const trace_src = res.trace_text orelse "";
    if (opts.dump_mermaid) |mpath| {
        const mmd = try tiger_tla.trace_viz.format_mermaid_from_text(gpa, trace_src, meta, .{
            .style = opts.mermaid_style,
        });
        defer gpa.free(mmd);
        try write_file_path(io, mpath, mmd);
    }
    if (opts.dump_svg) |spath| {
        const anim_svg = try tiger_tla.trace_viz.try_render_spec_anim_svg(
            gpa,
            io,
            paths.spec_path,
            paths.config_path,
            library_dirs,
            res.trace_text,
            meta,
        );
        if (anim_svg) |svg| {
            defer gpa.free(svg);
            try write_file_path(io, spath, svg);
        } else {
            const svg = try tiger_tla.trace_viz.format_svg_from_text(gpa, trace_src, meta, .{
                .theme = opts.svg_theme,
            });
            defer gpa.free(svg);
            try write_file_path(io, spath, svg);
        }
    }
}

fn write_dump_itf(
    gpa: std.mem.Allocator,
    io: std.Io,
    out_path: []const u8,
    spec_path: []const u8,
    res: *const types.CheckResult,
) !void {
    assert(out_path.len > 0);
    assert(spec_path.len > 0);
    const trace_text = res.trace_text orelse return;
    const loop_idx: ?u32 = if (res.loop_to) |lt|
        (if (lt >= 0) @intCast(lt) else null)
    else
        null;
    const itf_json = try tiger_tla.itf.encode_from_trace_text(gpa, trace_text, .{
        .source = spec_path,
        .status = res.status.label(),
        .violated = res.violated_name,
        .loop_to = loop_idx,
    }, .{ .pretty = true });
    defer gpa.free(itf_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = itf_json });
}
