//! The `trace`, `pcal`, `lsp`, `fix` and `typecheck` subcommands.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const cli_env = @import("cli_env.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");

const RunEnv = cli_env.RunEnv;
const read_file_path = cli_env.read_file_path;
const write_file_path = cli_env.write_file_path;
const CliOptions = cli_opts.CliOptions;
const SpecPaths = cli_opts.SpecPaths;
const exit_usage = cli_opts.exit_usage;
const library_dirs_cap = cli_opts.library_dirs_cap;
const resolve_paths = cli_opts.resolve_paths;
const is_one_of = cli_parse.is_one_of;
const merge_library_dirs = cli_parse.merge_library_dirs;

fn read_trace_input(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(path.len <= std.fs.max_path_bytes);
    const limit: std.Io.Limit = .limited(64 * 1024 * 1024);
    if (std.mem.eql(u8, path, "-")) {
        var rbuf: [8192]u8 = undefined;
        var reader = std.Io.File.stdin().readerStreaming(io, &rbuf);
        return reader.interface.allocRemaining(gpa, limit);
    }
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, limit);
}

pub fn run_trace_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    const trace_path = opts.trace_path.?;
    assert(trace_path.len > 0);
    assert(paths.spec_path.len > 0);
    const raw_trace = read_trace_input(gpa, env.io, trace_path) catch |err| {
        try w.print("Error: cannot read trace {s}: {s}\n", .{ trace_path, @errorName(err) });
        return tiger_tla.trace.exit_parse_error;
    };
    defer if (!env.skip_teardown) gpa.free(raw_trace);
    const prepared = prepare_trace_input(gpa, raw_trace, opts.trace_format, .trace) catch |err| {
        try w.print("Error: invalid ITF trace {s}: {s}\n", .{ trace_path, @errorName(err) });
        return tiger_tla.trace.exit_parse_error;
    };
    defer if (!env.skip_teardown and prepared.owned) gpa.free(prepared.data);
    const t_opts = opts.trace_options();
    var res = try tiger_tla.pipeline.validate_trace_file(
        gpa,
        env.io,
        paths.spec_path,
        paths.config_path,
        library_dirs,
        prepared.data,
        t_opts,
    );
    defer if (!env.skip_teardown) res.deinit(gpa);
    const out = try tiger_tla.trace.format_result(gpa, &res, t_opts);
    defer if (!env.skip_teardown) gpa.free(out);
    try w.writeAll(out);
    if (out.len > 0 and out[out.len - 1] != '\n') try w.writeByte('\n');
    return res.exit_code;
}

pub fn run_pcal_cli(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(argv.len < std.math.maxInt(u32));
    var opts: tiger_tla.pcal.TranslateOptions = .{};
    var to_stdout = false;
    var file_arg: ?[]const u8 = null;
    for (argv) |arg| {
        if (std.mem.eql(u8, arg, "-nocfg")) {
            opts.nocfg = true;
        } else if (std.mem.eql(u8, arg, "-fair")) {
            opts.fair = true;
        } else if (std.mem.eql(u8, arg, "-noFair") or std.mem.eql(u8, arg, "-nofair")) {
            opts.no_fair = true;
        } else if (std.mem.eql(u8, arg, "-stdout")) {
            to_stdout = true;
        } else if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
            try w.writeAll("Usage: ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE\n");
            return 0;
        } else if (arg.len > 0 and arg[0] == '-') {
            try w.print("Error: unsupported pcal option {s}\n", .{arg});
            return exit_usage;
        } else if (arg.len == 0) {
            try w.writeAll("Error: empty input file argument for pcal.\n");
            return exit_usage;
        } else if (file_arg == null) {
            file_arg = arg;
        } else {
            try w.print("Error: more than one input file: {s}\n", .{arg});
            return exit_usage;
        }
    }
    const raw = file_arg orelse {
        try w.writeAll("Error: missing input file for pcal.\n");
        return exit_usage;
    };
    var paths = try resolve_paths(gpa, raw, null);
    defer paths.deinit(gpa);
    return execute_pcal(gpa, io, &paths, opts, to_stdout, w);
}

fn execute_pcal(
    gpa: std.mem.Allocator,
    io: std.Io,
    paths: *const SpecPaths,
    opts: tiger_tla.pcal.TranslateOptions,
    to_stdout: bool,
    w: *std.Io.Writer,
) !u8 {
    assert(paths.spec_path.len > 0);
    assert(paths.config_path.len > 0);
    const limit: std.Io.Limit = .limited(tiger_tla.lexer.source_size_max);
    const src = std.Io.Dir.cwd().readFileAlloc(io, paths.spec_path, gpa, limit) catch |err| {
        try w.print("Error: cannot read {s}: {s}\n", .{ paths.spec_path, @errorName(err) });
        return 150;
    };
    defer gpa.free(src);
    var res = tiger_tla.pcal.translate(gpa, src, opts) catch |err| {
        try w.print("Error: PlusCal translation failed: {s}\n", .{@errorName(err)});
        return 150;
    };
    defer res.deinit(gpa);
    if (to_stdout) {
        try w.writeAll(res.output);
        return 0;
    }
    if (res.changed) try write_file_path(io, paths.spec_path, res.output);
    if (res.cfg) |cfg_bytes| {
        std.Io.Dir.cwd().access(io, paths.config_path, .{}) catch |err| switch (err) {
            error.FileNotFound => try write_file_path(io, paths.config_path, cfg_bytes),
            else => return err,
        };
    }
    return 0;
}

pub fn run_lsp_cli(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(exit_usage == 1);
    for (argv) |arg| {
        if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
            try w.writeAll(
                "Usage: ttla lsp\n  Start the TLA+/PlusCal LSP 3.17 server on stdio.\n",
            );
            return 0;
        }
        try w.print("Error: unsupported lsp option {s}\n", .{arg});
        return exit_usage;
    }
    return tiger_tla.lsp.run_stdio(gpa, io);
}

const fix_usage =
    \\Usage: ttla fix [--write] [--unicode-only] [--auto-cfg] [-json] SPEC[.tla]
    \\
    \\Normalize RFC-5 Unicode TLA+ operators and detect/repair common LLM syntax issues.
    \\
;

pub fn run_fix_cli(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(exit_usage == 1);
    var write_back = false;
    var unicode_only = false;
    var auto_cfg = false;
    var json_out = false;
    var spec_arg: ?[]const u8 = null;
    for (argv) |arg| {
        if (std.mem.eql(u8, arg, "--write") or std.mem.eql(u8, arg, "-write")) {
            write_back = true;
        } else if (std.mem.eql(u8, arg, "--unicode-only")) {
            unicode_only = true;
        } else if (std.mem.eql(u8, arg, "--auto-cfg") or std.mem.eql(u8, arg, "-auto-cfg")) {
            auto_cfg = true;
        } else if (std.mem.eql(u8, arg, "-json") or std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
            try w.writeAll(fix_usage);
            return 0;
        } else if (arg.len > 0 and arg[0] == '-') {
            try w.print("Error: unsupported fix option {s}\n{s}", .{ arg, fix_usage });
            return exit_usage;
        } else if (spec_arg == null and arg.len > 0) {
            spec_arg = arg;
        } else {
            try w.print("Error: unexpected argument for fix: {s}\n", .{arg});
            return exit_usage;
        }
    }
    const raw = spec_arg orelse {
        try w.writeAll("Error: missing input SPEC file for fix.\n" ++ fix_usage);
        return exit_usage;
    };
    var paths = try resolve_paths(gpa, raw, null);
    defer paths.deinit(gpa);
    return execute_fix(gpa, io, &paths, write_back, unicode_only, auto_cfg, json_out, w);
}

fn execute_fix(
    gpa: std.mem.Allocator,
    io: std.Io,
    paths: *const SpecPaths,
    write_back: bool,
    unicode_only: bool,
    auto_cfg: bool,
    json_out: bool,
    w: *std.Io.Writer,
) !u8 {
    assert(paths.spec_path.len > 0);
    assert(paths.module_name.len > 0);
    const src = read_file_path(gpa, io, paths.spec_path) catch |err| {
        try w.print("Error: cannot read {s}: {s}\n", .{ paths.spec_path, @errorName(err) });
        return 150;
    };
    defer gpa.free(src);
    var res = try tiger_tla.unicode_norm.analyze_and_fix(gpa, src, .{
        .module_name_hint = paths.module_name,
        .unicode_only = unicode_only,
        .auto_fix = true,
    });
    defer res.deinit(gpa);
    var cfg_opt: ?tiger_tla.unicode_norm.InferredCfg = null;
    defer if (cfg_opt) |*c| c.deinit(gpa);
    if (auto_cfg) cfg_opt = try tiger_tla.unicode_norm.infer_cfg(gpa, res.output);
    var wrote = false;
    var need_write_cfg = false;
    if (write_back and cfg_opt != null) {
        if (read_file_path(gpa, io, paths.config_path)) |existing| {
            gpa.free(existing);
        } else |err| switch (err) {
            error.FileNotFound => need_write_cfg = true,
            else => return err,
        }
    }
    if (write_back and res.changed) {
        try write_file_path(io, paths.spec_path, res.output);
        wrote = true;
    }
    if (need_write_cfg) {
        try write_file_path(io, paths.config_path, cfg_opt.?.cfg_text);
        wrote = true;
    }
    const cfg_ptr: ?*const tiger_tla.unicode_norm.InferredCfg = if (cfg_opt) |*c| c else null;
    if (json_out) {
        try tiger_tla.unicode_norm.write_fix_json(w, paths.spec_path, &res, wrote, cfg_ptr);
    } else {
        try tiger_tla.unicode_norm.write_fix_text(w, paths.spec_path, &res, wrote, cfg_ptr);
    }
    return 0;
}

const PreparedTrace = struct { data: []const u8, owned: bool };

pub fn prepare_trace_input(
    gpa: std.mem.Allocator,
    raw: []const u8,
    fmt: tiger_tla.itf.TraceFormat,
    style: tiger_tla.itf.NdjsonStyle,
) tiger_tla.itf.DecodeError!PreparedTrace {
    assert(raw.len <= 1 << 28);
    const use_itf = switch (fmt) {
        .ndjson => false,
        .itf => true,
        .auto => tiger_tla.itf.is_itf_json(raw),
    };
    if (!use_itf) return .{ .data = raw, .owned = false };
    const converted = try tiger_tla.itf.decode_to_ndjson(gpa, raw, style);
    assert(converted.len <= 1 << 28);
    return .{ .data = converted, .owned = true };
}

pub fn run_typecheck_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(argv.len < std.math.maxInt(u32));
    var json_out = false;
    var spec_arg: ?[]const u8 = null;
    var cli_libs: CliOptions = .{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (std.mem.eql(u8, arg, "-json") or std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
            cli_libs.add_library_list(arg["-DTLA-Library=".len..]);
        } else if (std.mem.eql(u8, arg, "-DTLA-Library")) {
            i += 1;
            if (i == argv.len) {
                try w.writeAll("Error: -DTLA-Library requires a directory list.\n");
                return exit_usage;
            }
            cli_libs.add_library_list(argv[i]);
        } else if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
            try w.writeAll("Usage: ttla typecheck [-json] [-DTLA-Library=DIRS] SPEC[.tla]\n");
            return 0;
        } else if (arg.len > 0 and arg[0] == '-') {
            try w.print("Error: unsupported typecheck option {s}\n", .{arg});
            return exit_usage;
        } else if (spec_arg == null and arg.len > 0) {
            spec_arg = arg;
        } else {
            try w.print("Error: unexpected argument for typecheck: {s}\n", .{arg});
            return exit_usage;
        }
    }
    const raw = spec_arg orelse {
        try w.writeAll("Error: typecheck requires a SPEC[.tla] argument.\n");
        return exit_usage;
    };
    return execute_typecheck(gpa, env, raw, cli_libs.library_dirs(), json_out, w);
}

fn execute_typecheck(
    gpa: std.mem.Allocator,
    env: RunEnv,
    spec_arg: []const u8,
    cli_dirs: []const []const u8,
    json_out: bool,
    w: *std.Io.Writer,
) !u8 {
    assert(spec_arg.len > 0);
    assert(cli_dirs.len <= library_dirs_cap);
    var paths = try resolve_paths(gpa, spec_arg, null);
    defer paths.deinit(gpa);
    const merged = try merge_library_dirs(gpa, cli_dirs, env.env_library_dirs);
    defer gpa.free(merged);
    var res = try tiger_tla.typecheck.check_file(gpa, env.io, paths.spec_path, merged);
    defer res.deinit(gpa);
    const out = if (json_out)
        try tiger_tla.typecheck.format_json(gpa, paths.spec_path, &res)
    else
        try tiger_tla.typecheck.format_text(gpa, paths.spec_path, &res);
    defer gpa.free(out);
    try w.writeAll(out);
    if (!res.has_errors()) return 0;
    if (res.diagnostics.items.len > 0 and res.diagnostics.items[0].code == .parse_error) {
        return types.CheckStatus.parse_error.exit_code();
    }
    return 1;
}
