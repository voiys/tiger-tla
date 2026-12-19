//! The `conform` and `debug` subcommands.

const std = @import("std");
const assert = std.debug.assert;
const cli_env = @import("cli_env.zig");
const cli_json = @import("cli_json.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_trace = @import("cli_trace.zig");
const tiger_tla = @import("tiger_tla_internal");

const RunEnv = cli_env.RunEnv;
const write_json_string = cli_json.write_json_string;
const SpecPaths = cli_opts.SpecPaths;
const exit_usage = cli_opts.exit_usage;
const resolve_paths = cli_opts.resolve_paths;
const is_one_of = cli_parse.is_one_of;
const parse_trace_format = cli_parse.parse_trace_format;
const prepare_trace_input = cli_trace.prepare_trace_input;

const ConformCliState = struct {
    opts: tiger_tla.conform.ConformOptions = .{},
    cfg_arg: ?[]const u8 = null,
    trace_fmt: tiger_tla.itf.TraceFormat = .auto,
    json_out: bool = false,
};

fn parse_conform_opt(
    argv: []const []const u8,
    i: *usize,
    st: *ConformCliState,
    w: *std.Io.Writer,
) !?u8 {
    assert(i.* < argv.len);
    const arg = argv[i.*];
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (std.mem.eql(u8, arg, "-config")) {
        i.* += 1;
        if (i.* == argv.len or argv[i.*].len == 0) {
            try w.writeAll("Error: -config requires a file argument.\n");
            return exit_usage;
        }
        st.cfg_arg = argv[i.*];
    } else if (std.mem.eql(u8, arg, "-limit")) {
        i.* += 1;
        const lim = if (i.* < argv.len) std.fmt.parseUnsigned(u32, argv[i.*], 10) catch 0 else 0;
        if (lim == 0) {
            try w.writeAll("Error: -limit requires a positive integer.\n");
            return exit_usage;
        }
        st.opts.limit = lim;
    } else if (std.mem.eql(u8, arg, "--trace-format") or std.mem.eql(u8, arg, "-trace-format")) {
        i.* += 1;
        if (i.* == argv.len) {
            try w.writeAll("Error: --trace-format requires auto, ndjson, or itf.\n");
            return exit_usage;
        }
        st.trace_fmt = parse_trace_format(argv[i.*]) catch {
            try w.print("Error: unsupported --trace-format {s}\n", .{argv[i.*]});
            return exit_usage;
        };
    } else if (std.mem.eql(u8, arg, "-strict")) {
        st.opts.strict = true;
    } else if (std.mem.eql(u8, arg, "-stutter")) {
        st.opts.stutter = true;
    } else if (std.mem.eql(u8, arg, "-noconstraints")) {
        st.opts.constraints = false;
    } else if (std.mem.eql(u8, arg, "-json")) {
        st.json_out = true;
    } else if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
        try w.writeAll(
            "Usage: ttla conform [-config FILE] [--trace-format FMT] " ++
                "[-strict] [-stutter] [-json] SPEC TRACE\n",
        );
        return 0;
    } else {
        try w.print("Error: unsupported conform option {s}\n", .{arg});
        return exit_usage;
    }
    return null;
}

pub fn run_debug_cli(
    gpa: std.mem.Allocator,
    env: RunEnv,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(exit_usage == 1);
    var opts: tiger_tla.dap.LaunchOptions = .{};
    var spec_arg: ?[]const u8 = null;
    var cfg_arg: ?[]const u8 = null;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
            try w.writeAll(
                "Usage: ttla debug [--stdio | --port 4712] [-config FILE] [--explore] " ++
                    "[SPEC[.tla]]\n" ++
                    "  Start the Time-Travel TLA+ DAP debugger (VS Code / vscode-tlaplus).\n",
            );
            return 0;
        } else if (std.mem.eql(u8, arg, "--stdio") or std.mem.eql(u8, arg, "-stdio")) {
            opts.use_stdio = true;
        } else if (std.mem.eql(u8, arg, "--explore") or std.mem.eql(u8, arg, "-explore")) {
            opts.explore = true;
        } else if (std.mem.eql(u8, arg, "--port") or std.mem.eql(u8, arg, "-port")) {
            i += 1;
            if (i >= argv.len) {
                try w.writeAll("Error: missing value for --port\n");
                return exit_usage;
            }
            const p = std.fmt.parseUnsigned(u16, argv[i], 10) catch 0;
            if (p == 0) {
                try w.print("Error: invalid port {s}\n", .{argv[i]});
                return exit_usage;
            }
            opts.port = p;
        } else if (std.mem.eql(u8, arg, "-config") or std.mem.eql(u8, arg, "--config")) {
            i += 1;
            if (i >= argv.len or argv[i].len == 0) {
                try w.writeAll("Error: missing value for -config\n");
                return exit_usage;
            }
            cfg_arg = argv[i];
        } else if (arg.len > 0 and arg[0] != '-' and spec_arg == null) {
            spec_arg = arg;
        } else {
            try w.print("Error: unsupported debug option {s}\n", .{arg});
            return exit_usage;
        }
    }
    return launch_debug_transport(gpa, env, &opts, spec_arg, cfg_arg, w);
}

fn launch_debug_transport(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *tiger_tla.dap.LaunchOptions,
    spec_arg: ?[]const u8,
    cfg_arg: ?[]const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.port > 0 or opts.use_stdio);
    assert(env.cpu_count >= 1);
    opts.library_dirs = env.env_library_dirs;
    var paths: ?SpecPaths = null;
    defer if (paths) |*p| p.deinit(gpa);
    if (spec_arg) |sa| {
        paths = try resolve_paths(gpa, sa, cfg_arg);
        opts.spec_path = paths.?.spec_path;
        opts.cfg_path = paths.?.config_path;
    } else if (cfg_arg) |ca| {
        opts.cfg_path = ca;
    }
    if (opts.use_stdio) return tiger_tla.dap.run_stdio(gpa, env.io, opts.*);
    return tiger_tla.dap.run_tcp(gpa, env.io, opts.*, w);
}

pub fn run_conform_cli(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(argv.len < std.math.maxInt(u32));
    var st: ConformCliState = .{};
    var spec_arg: ?[]const u8 = null;
    var trace_arg: ?[]const u8 = null;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (arg.len > 0 and arg[0] == '-') {
            if (try parse_conform_opt(argv, &i, &st, w)) |rc| return rc;
        } else if (arg.len == 0) {
            try w.writeAll("Error: empty path argument for conform.\n");
            return exit_usage;
        } else if (spec_arg == null) {
            spec_arg = arg;
        } else if (trace_arg == null) {
            trace_arg = arg;
        } else {
            try w.print("Error: unexpected extra argument for conform: {s}\n", .{arg});
            return exit_usage;
        }
    }
    if (spec_arg == null or trace_arg == null) {
        try w.writeAll("Error: conform requires SPEC and TRACE arguments.\n");
        return exit_usage;
    }
    assert(spec_arg != null);
    assert(trace_arg != null);
    return execute_conform(gpa, io, spec_arg.?, trace_arg.?, st, w);
}

fn execute_conform(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec_arg: []const u8,
    trace_path: []const u8,
    st: ConformCliState,
    w: *std.Io.Writer,
) !u8 {
    assert(spec_arg.len > 0);
    assert(trace_path.len > 0);
    var paths = try resolve_paths(gpa, spec_arg, st.cfg_arg);
    defer paths.deinit(gpa);
    const limit: std.Io.Limit = .limited(64 * 1024 * 1024);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, trace_path, gpa, limit) catch |err| {
        try w.print("Error: cannot read trace {s}: {s}\n", .{ trace_path, @errorName(err) });
        return tiger_tla.conform.exit_trace_error;
    };
    defer gpa.free(raw);
    const prepared = prepare_trace_input(gpa, raw, st.trace_fmt, .conform) catch |err| {
        try w.print("Error: invalid ITF trace {s}: {s}\n", .{ trace_path, @errorName(err) });
        return tiger_tla.conform.exit_trace_error;
    };
    defer if (prepared.owned) gpa.free(prepared.data);
    var res = try tiger_tla.pipeline.check_conform_file(
        gpa,
        io,
        paths.spec_path,
        paths.config_path,
        prepared.data,
        st.opts,
    );
    defer res.deinit(gpa);
    try write_conform_output(w, &res, st.json_out);
    return res.exit_code();
}

pub fn write_conform_output(
    w: *std.Io.Writer,
    res: *const tiger_tla.conform.ConformResult,
    json_out: bool,
) std.Io.Writer.Error!void {
    assert(res.matched <= res.observations);
    assert(res.exit_code() == 0 or res.exit_code() >= 10);
    if (json_out) {
        const ambiguous = res.notes != null or res.candidates > 1;
        try w.print(
            "{{\"kind\":\"{s}\",\"matched\":{d},\"observations\":{d}," ++
                "\"ignored\":{d},\"candidates\":{d}",
            .{ @tagName(res.kind), res.matched, res.observations, res.ignored, res.candidates },
        );
        if (ambiguous) try w.writeAll(",\"ambiguous\":true");
        if (res.notes) |n| {
            try w.writeAll(",\"notes\":");
            try write_json_string(w, n);
        }
        if (res.message) |m| {
            try w.writeAll(",\"message\":");
            try write_json_string(w, m);
        }
        try w.writeAll("}\n");
        return;
    }
    if (res.message) |m| try w.print("{s}\n", .{m});
    if (res.notes) |n| try w.print("{s}\n", .{n});
    if (res.trace_text) |t| try w.print("{s}\n", .{t});
}
