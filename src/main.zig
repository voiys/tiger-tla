//! tiger-tla command-line driver: a drop-in replacement for TLC's command line.
//!
//! Accepts TLC's flags (plus the `java -cp tla2tools.jar tlc2.TLC ...` shim and `--tier`), prints
//! TLC-compatible text (optionally with `-tool` message framing) or a single `-json` result line,
//! and exits with TLC's exit codes. The checking pipeline is reached through `EngineRunner`, so the
//! CLI, its formatting and its exit codes are testable without a model.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla");
const types = tiger_tla.types;

pub const version = "0.1.0";

/// Exit code for command-line usage errors (TLC and fasttlc use 1).
pub const exit_usage: u8 = 1;

const workers_max: u32 = 1024;

comptime {
    assert(exit_usage != 0);
    assert(workers_max >= 1);
}

pub const ParseError = error{
    MissingValue,
    BadWorkers,
    ZeroWorkers,
    BadTier,
    MultipleSpecs,
    MissingSpec,
    UnknownOption,
    UnsupportedMainClass,
};

/// The argument a parse error is about (borrowed from argv).
pub const Diagnostic = struct {
    arg: []const u8 = "",
    other: []const u8 = "",
};

pub const CliOptions = struct {
    spec: ?[]const u8 = null,
    config: ?[]const u8 = null,
    metadir: ?[]const u8 = null,
    workers: u32 = 1,
    auto_workers: bool = false,
    check_deadlock: bool = true,
    json: bool = false,
    cleanup: bool = false,
    no_generate_spec_te: bool = false,
    no_warning: bool = false,
    terse: bool = false,
    tool: bool = false,
    help: bool = false,
    show_version: bool = false,
    java_shim: bool = false,
    tier_mode: types.TierMode = .auto,

    pub fn check_options(self: *const CliOptions) types.CheckOptions {
        assert(self.workers >= 1);
        assert(self.workers <= workers_max);
        return .{
            .workers = self.workers,
            .auto_workers = self.auto_workers,
            .check_deadlock = self.check_deadlock,
            .json_output = self.json,
            .quiet = self.terse,
            .tier_mode = self.tier_mode,
        };
    }
};

/// TLC options that take one value and do not change the checking result here
/// (fingerprint/storage tuning, simulation seed, checkpointing, coverage, liveness timing).
const ignored_with_value = [_][]const u8{
    "-fp", "-fpmem", "-fpbits", "-seed", "-checkpoint", "-coverage", "-lncheck",
};

/// TLC options without a value that do not change the checking result here.
const ignored_flags = [_][]const u8{"-gzip"};

const usage =
    \\tiger-tla - a TLA+ model checker (TLC-compatible command line)
    \\
    \\Usage: tiger-tla [options] SPEC[.tla]
    \\       tiger-tla java [jvm options] tlc2.TLC [options] SPEC[.tla]
    \\
    \\  -config FILE          configuration file (default: SPEC.cfg)
    \\  -workers N|auto       number of worker threads (auto: one per core)
    \\  -deadlock             do not check for deadlock
    \\  -json                 print a single JSON result object instead of TLC output
    \\  -tool                 machine-readable output (TLC's -tool message framing)
    \\  -terse                quieter output
    \\  -nowarning            suppress warnings
    \\  -cleanup, -noGenerateSpecTE, -metadir DIR   accepted for TLC compatibility
    \\  -fp N, -fpmem N, -fpbits N, -seed N, -checkpoint N, -coverage N, -lncheck S
    \\                        accepted for TLC compatibility (no effect on the result)
    \\  --tier auto|general|bitpack|compare   state-storage tier (default: auto)
    \\  --help, -help, -h     show this help
    \\  -version              show the version
    \\
    \\Exit status: 0 success, 10 assumption, 11 deadlock, 12 safety, 13 liveness,
    \\150 parse error, 151 config error, 255 runtime error, 1 usage error.
    \\
;

fn is_one_of(arg: []const u8, comptime list: []const []const u8) bool {
    assert(list.len > 0);
    assert(arg.len < std.math.maxInt(u32));
    for (list) |item| {
        if (std.mem.eql(u8, arg, item)) return true;
    }
    return false;
}

fn parse_workers(value: []const u8, cpu_count: u32, opts: *CliOptions) ParseError!void {
    assert(cpu_count >= 1);
    assert(value.len < std.math.maxInt(u32));
    if (std.mem.eql(u8, value, "auto")) {
        opts.workers = @min(cpu_count, workers_max);
        opts.auto_workers = true;
        return;
    }
    const n = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadWorkers;
    if (n == 0) return error.ZeroWorkers;
    if (n > workers_max) return error.BadWorkers;
    opts.workers = n;
    opts.auto_workers = false;
}

fn parse_tier(value: []const u8) ParseError!types.TierMode {
    comptime assert(@typeInfo(types.TierMode).@"enum".fields.len == 4);
    assert(value.len < std.math.maxInt(u32));
    if (std.mem.eql(u8, value, "auto")) return .auto;
    if (std.mem.eql(u8, value, "general")) return .force_general;
    if (std.mem.eql(u8, value, "bitpack")) return .force_bitpack;
    if (std.mem.eql(u8, value, "compare")) return .compare_tiers;
    return error.BadTier;
}

/// Applies a flag without a value; returns false when `arg` is not one.
fn apply_flag(arg: []const u8, opts: *CliOptions) bool {
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (std.mem.eql(u8, arg, "-deadlock")) {
        opts.check_deadlock = false;
    } else if (std.mem.eql(u8, arg, "-json")) {
        opts.json = true;
    } else if (std.mem.eql(u8, arg, "-tool")) {
        opts.tool = true;
    } else if (std.mem.eql(u8, arg, "-terse")) {
        opts.terse = true;
    } else if (std.mem.eql(u8, arg, "-nowarning")) {
        opts.no_warning = true;
    } else if (std.mem.eql(u8, arg, "-cleanup")) {
        opts.cleanup = true;
    } else if (std.mem.eql(u8, arg, "-noGenerateSpecTE")) {
        opts.no_generate_spec_te = true;
    } else if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
        opts.help = true;
    } else if (is_one_of(arg, &.{ "-version", "--version" })) {
        opts.show_version = true;
    } else {
        return is_one_of(arg, &ignored_flags);
    }
    return true;
}

/// Applies an option that takes a value; returns false when `arg` is not one.
fn apply_valued(
    arg: []const u8,
    value: []const u8,
    cpu_count: u32,
    opts: *CliOptions,
) ParseError!bool {
    assert(arg.len > 0);
    assert(cpu_count >= 1);
    if (std.mem.eql(u8, arg, "-config")) {
        if (value.len == 0) return error.MissingValue;
        opts.config = value;
    } else if (std.mem.eql(u8, arg, "-workers")) {
        try parse_workers(value, cpu_count, opts);
    } else if (std.mem.eql(u8, arg, "-metadir")) {
        opts.metadir = value;
    } else if (std.mem.eql(u8, arg, "--tier")) {
        opts.tier_mode = try parse_tier(value);
    } else {
        return is_one_of(arg, &ignored_with_value);
    }
    return true;
}

fn takes_value(arg: []const u8) bool {
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (is_one_of(arg, &.{ "-config", "-workers", "-metadir", "--tier" })) return true;
    return is_one_of(arg, &ignored_with_value);
}

/// Parses TLC's command line (without the program name). `cpu_count` resolves `-workers auto`.
pub fn parse_args(
    argv: []const []const u8,
    cpu_count: u32,
    diag: *Diagnostic,
) ParseError!CliOptions {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    var opts: CliOptions = .{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        diag.* = .{ .arg = arg };
        if (arg.len > 1 and arg[0] == '-') {
            if (takes_value(arg)) {
                i += 1;
                if (i == argv.len) return error.MissingValue;
                diag.other = argv[i];
                assert(try apply_valued(arg, argv[i], cpu_count, &opts));
            } else if (!apply_flag(arg, &opts)) {
                return error.UnknownOption;
            }
        } else if (opts.spec) |first| {
            diag.* = .{ .arg = first, .other = arg };
            return error.MultipleSpecs;
        } else {
            if (arg.len == 0) return error.MissingSpec;
            opts.spec = arg;
        }
    }
    if (opts.spec == null and !opts.help and !opts.show_version) return error.MissingSpec;
    diag.* = .{};
    return opts;
}

/// Strips a `java [jvm options] tlc2.TLC` prefix; returns the TLC arguments that follow.
pub fn strip_java_shim(argv: []const []const u8, diag: *Diagnostic) ParseError![]const []const u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(argv.len == 0 or argv[0].len < std.math.maxInt(u32));
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (is_one_of(arg, &.{ "-cp", "-classpath", "--class-path", "-jar" })) {
            i += 1;
        } else if (arg.len == 0 or arg[0] != '-') {
            break;
        }
    }
    if (i >= argv.len) {
        diag.* = .{ .arg = "(none)" };
        return error.UnsupportedMainClass;
    }
    if (!std.mem.eql(u8, argv[i], "tlc2.TLC")) {
        diag.* = .{ .arg = argv[i] };
        return error.UnsupportedMainClass;
    }
    return argv[i + 1 ..];
}

/// Parses a full command line: `prog_name` decides the java shim (`java`, `tiger-tla-java`),
/// as does a leading `java` argument.
pub fn parse_command_line(
    prog_name: []const u8,
    argv: []const []const u8,
    cpu_count: u32,
    diag: *Diagnostic,
) ParseError!CliOptions {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    const base = std.fs.path.basename(prog_name);
    var rest = argv;
    var java = std.mem.eql(u8, base, "java") or std.mem.startsWith(u8, base, "tiger-tla-java");
    if (!java and rest.len > 0 and std.mem.eql(u8, rest[0], "java")) {
        java = true;
        rest = rest[1..];
    }
    if (java) rest = try strip_java_shim(rest, diag);
    var opts = try parse_args(rest, cpu_count, diag);
    opts.java_shim = java;
    return opts;
}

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
            "tiger-tla java shim: unsupported main class {s}\n",
            .{diag.arg},
        ),
    }
}

// ---- paths ----

pub const SpecPaths = struct {
    spec_path: []u8,
    config_path: []u8,
    module_name: []const u8,

    pub fn deinit(self: *SpecPaths, gpa: std.mem.Allocator) void {
        assert(self.spec_path.len > 0);
        assert(self.config_path.len > 0);
        gpa.free(self.spec_path);
        gpa.free(self.config_path);
        self.* = undefined;
    }
};

/// `Foo` -> `Foo.tla`; the config defaults to `Foo.cfg` next to the spec, and `.cfg` is appended
/// to an explicit `-config` name that lacks it (as TLC does).
pub fn resolve_paths(gpa: std.mem.Allocator, spec: []const u8, config: ?[]const u8) !SpecPaths {
    assert(spec.len > 0);
    if (config) |c| assert(c.len > 0);
    const spec_path = if (std.mem.endsWith(u8, spec, ".tla"))
        try gpa.dupe(u8, spec)
    else
        try std.mem.concat(gpa, u8, &.{ spec, ".tla" });
    errdefer gpa.free(spec_path);
    const file = std.fs.path.basename(spec_path);
    const module_name = file[0 .. file.len - ".tla".len];
    const config_path = if (config) |c|
        (if (std.mem.endsWith(u8, c, ".cfg"))
            try gpa.dupe(u8, c)
        else
            try std.mem.concat(gpa, u8, &.{ c, ".cfg" }))
    else
        try std.mem.concat(gpa, u8, &.{ spec_path[0 .. spec_path.len - ".tla".len], ".cfg" });
    return .{ .spec_path = spec_path, .config_path = config_path, .module_name = module_name };
}

// ---- engine hook ----

pub const EngineRequest = struct {
    io: std.Io,
    spec_path: []const u8,
    config_path: []const u8,
    options: types.CheckOptions,
};

pub const EngineError = error{ OutOfMemory, EngineFailed };

/// The checking pipeline. `run_fn` fills `out`; strings it stores in `out` must be allocated with
/// `gpa` (`CheckResult.deinit` frees them).
pub const EngineRunner = struct {
    ctx: ?*anyopaque,
    run_fn: *const fn (
        ctx: ?*anyopaque,
        gpa: std.mem.Allocator,
        request: *const EngineRequest,
        out: *types.CheckResult,
    ) EngineError!void,

    pub fn run(
        self: EngineRunner,
        gpa: std.mem.Allocator,
        request: *const EngineRequest,
        out: *types.CheckResult,
    ) EngineError!void {
        assert(request.spec_path.len > 0);
        assert(request.config_path.len > 0);
        return self.run_fn(self.ctx, gpa, request, out);
    }
};

/// The checking pipeline (`tiger_tla.pipeline.check_file`): loads the spec and its config,
/// runs the safety search and the temporal check, and never fails (errors become results).
pub const pipeline_runner: EngineRunner = .{ .ctx = null, .run_fn = pipeline_run };

fn pipeline_run(
    ctx: ?*anyopaque,
    gpa: std.mem.Allocator,
    request: *const EngineRequest,
    out: *types.CheckResult,
) EngineError!void {
    assert(ctx == null);
    assert(request.options.workers >= 1);
    out.* = tiger_tla.pipeline.check_file(
        gpa,
        request.io,
        request.spec_path,
        request.config_path,
        request.options,
    );
    assert(out.distinct <= out.generated or out.generated == 0);
}

// ---- TLC text output ----

/// Writes TLC messages: plain text with TLC's prefixes, or `-tool` framed messages.
pub const Reporter = struct {
    w: *std.Io.Writer,
    tool: bool,

    pub const cls_none: u8 = 0;
    pub const cls_error: u8 = 1;
    pub const cls_warning: u8 = 3;
    pub const cls_state: u8 = 4;

    pub fn begin(self: Reporter, code: u32, cls: u8) std.Io.Writer.Error!void {
        assert(code > 0);
        assert(cls <= cls_state);
        if (self.tool) return self.w.print("@!@!@STARTMSG {d}:{d} @!@!@\n", .{ code, cls });
        const prefix = switch (cls) {
            cls_error => "Error: ",
            cls_warning => "Warning: ",
            cls_state => "State ",
            else => "",
        };
        try self.w.writeAll(prefix);
    }

    pub fn end(self: Reporter, code: u32) std.Io.Writer.Error!void {
        assert(code > 0);
        assert(code < 10_000);
        if (self.tool) return self.w.print("\n@!@!@ENDMSG {d} @!@!@\n", .{code});
        try self.w.writeByte('\n');
    }

    pub fn msg(
        self: Reporter,
        code: u32,
        cls: u8,
        comptime fmt: []const u8,
        args: anytype,
    ) std.Io.Writer.Error!void {
        assert(code > 0);
        assert(cls <= cls_state);
        try self.begin(code, cls);
        try self.w.print(fmt, args);
        try self.end(code);
    }
};

/// `1234567` -> `1,234,567` (TLC's progress-line number format).
pub fn write_commas(w: *std.Io.Writer, value: u64) std.Io.Writer.Error!void {
    var digits: [20]u8 = undefined;
    const text = std.fmt.bufPrint(&digits, "{d}", .{value}) catch unreachable;
    assert(text.len > 0);
    assert(text.len <= digits.len);
    for (text, 0..) |c, i| {
        if (i > 0 and (text.len - i) % 3 == 0) try w.writeByte(',');
        try w.writeByte(c);
    }
}

/// Java's `%.1E`-like rendering of the fingerprint collision estimate (`0.0` for zero).
pub fn write_probability(w: *std.Io.Writer, p: f64) std.Io.Writer.Error!void {
    assert(p >= 0);
    assert(!std.math.isNan(p));
    if (p == 0) return w.writeAll("0.0");
    var exponent: i32 = @intFromFloat(@floor(std.math.log10(p)));
    const scale = std.math.pow(f64, 10, @floatFromInt(exponent));
    var tenths: i64 = @intFromFloat(@round(p / scale * 10));
    if (tenths >= 100) {
        tenths = @divTrunc(tenths, 10);
        exponent += 1;
    }
    try w.print("{d}.{d}E{d}", .{ @divTrunc(tenths, 10), @mod(tenths, 10), exponent });
}

pub fn format_timestamp(buf: *[19]u8, epoch_seconds: u64) []const u8 {
    assert(epoch_seconds < 1 << 40);
    const es: std.time.epoch.EpochSeconds = .{ .secs = epoch_seconds };
    const year_day = es.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const day = es.getDaySeconds();
    const text = std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2}:{d:0>2}", .{
        year_day.year,
        month_day.month.numeric(),
        @as(u32, month_day.day_index) + 1,
        day.getHoursIntoDay(),
        day.getMinutesIntoHour(),
        day.getSecondsIntoMinute(),
    }) catch unreachable;
    assert(text.len == buf.len);
    return text;
}

pub fn write_duration(w: *std.Io.Writer, elapsed_ms: u64, tool: bool) std.Io.Writer.Error!void {
    assert(elapsed_ms < 1 << 50);
    const s = elapsed_ms / 1000;
    if (tool) return w.print("{d}ms", .{elapsed_ms});
    if (s < 60) return w.print("{d:0>2}s", .{s});
    if (s < 3600) return w.print("{d:0>2}min {d:0>2}s", .{ s / 60, s % 60 });
    try w.print("{d:0>2}h {d:0>2}min", .{ s / 3600, (s % 3600) / 60 });
}

pub fn write_header(rep: Reporter, workers: u32, cores: u32) std.Io.Writer.Error!void {
    assert(workers >= 1);
    assert(cores >= 1);
    try rep.msg(2262, Reporter.cls_none, "TLC2 Version 2.19 of 08 August 2024 (tiger-tla {s})", .{
        version,
    });
    try rep.begin(2187, Reporter.cls_none);
    try rep.w.writeAll("Running breadth-first search Model-Checking with fp 0 and seed 0 with ");
    if (workers == 1) {
        try rep.w.writeAll("1 worker on 1 cores");
    } else {
        try rep.w.print("{d} workers on {d} cores", .{ workers, cores });
    }
    try rep.w.print(" with 0MB heap and 0MB offheap memory (tiger-tla {s}, Zig).", .{version});
    try rep.end(2187);
}

fn write_counts(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.distinct <= res.generated or res.generated == 0);
    assert(res.queue <= res.distinct or res.distinct == 0);
    try rep.msg(
        2199,
        Reporter.cls_none,
        "{d} states generated, {d} distinct states found, {d} states left on queue.",
        .{ res.generated, res.distinct, res.queue },
    );
}

/// The closing statistics: counts, search depth and (on success or with -tool) the outdegree.
fn write_summary(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.outdegree.min <= res.outdegree.max);
    assert(res.outdegree.avg <= res.outdegree.max);
    try write_counts(rep, res);
    try rep.msg(2194, Reporter.cls_none, "The depth of the complete state graph search is {d}.", .{
        res.depth,
    });
    if (res.status != .ok and !rep.tool) return;
    const o = res.outdegree;
    try rep.msg(
        2268,
        Reporter.cls_none,
        "The average outdegree of the complete state graph is {d} (minimum is {d}, the maximum " ++
            "{d} and the 95th percentile is {d}).",
        .{ o.avg, o.min, o.max, o.p95 },
    );
}

fn write_trace(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.status != .ok);
    const trace = res.trace_text orelse return;
    assert(trace.len < std.math.maxInt(u32));
    if (trace.len == 0) return;
    try rep.msg(2121, Reporter.cls_error, "The behavior up to this point is:", .{});
    try rep.w.writeAll(trace);
}

fn write_ok(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.status == .ok);
    assert(res.distinct <= res.generated);
    const two_64: f64 = 18446744073709551616.0;
    const gen: f64 = @floatFromInt(res.generated);
    const dist: f64 = @floatFromInt(res.distinct);
    try rep.begin(2193, Reporter.cls_none);
    try rep.w.writeAll("Model checking completed. No error has been found.\n" ++
        "  Estimates of the probability that TLC did not check all reachable states\n" ++
        "  because two distinct states had the same fingerprint:\n" ++
        "  calculated (optimistic):  val = ");
    try write_probability(rep.w, dist * ((gen - dist) / two_64));
    try rep.end(2193);
    try write_summary(rep, res);
}

/// Liveness violation: TLC's progress and checking lines, the counter-example and the counts.
/// `trace_text` holds the rendered `State N:` blocks including the final `Back to state` or
/// `Stuttering` line.
fn write_property(
    rep: Reporter,
    res: *const types.CheckResult,
    timestamp: []const u8,
) std.Io.Writer.Error!void {
    assert(res.status == .property);
    assert(timestamp.len > 0);
    if (!rep.tool) {
        try rep.begin(2200, Reporter.cls_none);
        try rep.w.print("Progress({d}) at {s}: ", .{ res.depth, timestamp });
        try write_commas(rep.w, res.generated);
        try rep.w.writeAll(" states generated, ");
        try write_commas(rep.w, res.distinct);
        try rep.w.writeAll(" distinct states found, 0 states left on queue.");
        try rep.end(2200);
    }
    try rep.msg(
        2192,
        Reporter.cls_none,
        "Checking temporal properties for the complete state space with {d} total distinct " ++
            "states at ({s})",
        .{ res.distinct, timestamp },
    );
    try rep.msg(2116, Reporter.cls_error, "Temporal properties were violated.\n", .{});
    const intro = "The following behavior constitutes a counter-example:\n";
    try rep.msg(2264, Reporter.cls_error, intro, .{});
    if (res.trace_text) |trace| try rep.w.writeAll(trace);
    try rep.msg(2267, Reporter.cls_none, "Finished checking temporal properties in 00s at {s}", .{
        timestamp,
    });
    try write_counts(rep, res);
}

fn write_runtime_error(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.status == .runtime_error);
    const m = res.message orelse "unknown error";
    assert(m.len < std.math.maxInt(u32));
    if (res.eval_code == types.eval_code_invariant) {
        // EC 2111: "Evaluating invariant <name> failed." with the trace to the state.
        try rep.msg(res.eval_code, Reporter.cls_error, "{s}", .{m});
        try write_trace(rep, res);
        return write_summary(rep, res);
    }
    try rep.msg(
        1000,
        Reporter.cls_error,
        "TLC threw an unexpected exception.\nThis was probably caused by an error in the spec " ++
            "or model.\nSee the User Output or TLC Console for clues to what happened.\n" ++
            "The exception was a java.lang.RuntimeException\n: {s}",
        .{m},
    );
    if (res.generated > 0) try write_summary(rep, res);
}

/// Writes TLC's report for `res` (everything between the header and the `Finished` line).
pub fn write_report(
    rep: Reporter,
    res: *const types.CheckResult,
    timestamp: []const u8,
) std.Io.Writer.Error!void {
    assert(timestamp.len > 0);
    assert(res.distinct <= res.generated or res.generated == 0);
    const name = res.violated_name orelse "undefined";
    const message = res.message orelse "";
    switch (res.status) {
        .ok => return write_ok(rep, res),
        .property => return write_property(rep, res, timestamp),
        .runtime_error => return write_runtime_error(rep, res),
        .assumption => return rep.msg(2104, Reporter.cls_error, "{s}", .{message}),
        .config_error => return rep.msg(1000, Reporter.cls_error, "{s}", .{message}),
        .parse_error => {
            if (message.len > 0) try rep.w.print("{s}\n", .{message});
            return rep.msg(3002, Reporter.cls_error, "Parsing or semantic analysis failed.", .{});
        },
        .invariant => try rep.msg(2110, Reporter.cls_error, "Invariant {s} is violated.", .{name}),
        .action_property => try rep.msg(
            2112,
            Reporter.cls_error,
            "Action property {s} is violated.",
            .{name},
        ),
        .deadlock => try rep.msg(2114, Reporter.cls_error, "Deadlock reached.", .{}),
        .assertion => try rep.msg(2132, Reporter.cls_error, "{s}", .{message}),
    }
    try write_trace(rep, res);
    try write_summary(rep, res);
}

// ---- JSON output ----

pub fn write_json_string(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    assert(s.len < std.math.maxInt(u32));
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

/// The single `-json` result line. `loop_to` is also emitted as `loopTo`, the key the fuzz
/// harness (`tlc-runner.mjs`) reads.
pub fn write_json(w: *std.Io.Writer, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.outdegree.min <= res.outdegree.max);
    assert(res.distinct <= res.generated or res.generated == 0);
    try w.writeAll("{\"status\":");
    try write_json_string(w, res.status.label());
    if (res.violated_name) |n| {
        try w.writeAll(",\"name\":");
        try write_json_string(w, n);
    }
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try write_json_string(w, m);
    }
    try w.print(",\"generated\":{d},\"distinct\":{d},\"queue\":{d},\"depth\":{d}", .{
        res.generated, res.distinct, res.queue, res.depth,
    });
    try w.print(",\"init_generated\":{d},\"init_distinct\":{d}", .{
        res.init_generated, res.init_distinct,
    });
    const o = res.outdegree;
    try w.print(",\"outdegree\":{{\"min\":{d},\"avg\":{d},\"p95\":{d},\"max\":{d}}}", .{
        o.min, o.avg, o.p95, o.max,
    });
    if (res.loop_to) |l| try w.print(",\"loop_to\":{d},\"loopTo\":{d}", .{ l, l });
    try w.writeAll("}\n");
}

// ---- driver ----

pub const RunEnv = struct {
    io: std.Io,
    cpu_count: u32,
    prog_name: []const u8,
};

fn now_timestamp(io: std.Io, buf: *[19]u8) []const u8 {
    const secs = std.Io.Timestamp.now(io, .real).toSeconds();
    assert(secs >= 0);
    assert(secs < 1 << 40);
    return format_timestamp(buf, @intCast(secs));
}

fn elapsed_since(io: std.Io, start: std.Io.Timestamp) u64 {
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms < 1 << 50);
    assert(start.nanoseconds >= 0);
    return @intCast(@max(ms, 0));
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
        try w.print("tiger-tla {s}\n", .{version});
        return 0;
    }
    var paths = try resolve_paths(gpa, opts.spec.?, opts.config);
    defer paths.deinit(gpa);
    return run_check(gpa, env, &opts, &paths, runner, w);
}

fn run_check(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    runner: EngineRunner,
    w: *std.Io.Writer,
) !u8 {
    assert(opts.spec != null);
    assert(paths.spec_path.len > 0);
    const start = std.Io.Timestamp.now(env.io, .awake);
    const rep: Reporter = .{ .w = w, .tool = opts.tool };
    var ts_buf: [19]u8 = undefined;
    if (!opts.json) {
        try write_header(rep, opts.workers, env.cpu_count);
        const started = now_timestamp(env.io, &ts_buf);
        try rep.msg(2185, Reporter.cls_none, "Starting... ({s})", .{started});
    }
    const request: EngineRequest = .{
        .io = env.io,
        .spec_path = paths.spec_path,
        .config_path = paths.config_path,
        .options = opts.check_options(),
    };
    var result: types.CheckResult = .{};
    defer result.deinit(gpa);
    runner.run(gpa, &request, &result) catch |err| {
        result.deinit(gpa);
        result = .{ .status = .runtime_error, .message = try gpa.dupe(u8, @errorName(err)) };
    };
    if (opts.json) {
        try write_json(w, &result);
        return result.exit_code();
    }
    const ts = now_timestamp(env.io, &ts_buf);
    try write_report(rep, &result, ts);
    try rep.begin(2186, Reporter.cls_none);
    try rep.w.writeAll("Finished in ");
    try write_duration(rep.w, elapsed_since(env.io, start), opts.tool);
    try rep.w.print(" at ({s})", .{ts});
    try rep.end(2186);
    return result.exit_code();
}

pub fn main(init: std.process.Init.Minimal) !void {
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const args = try init.args.toSlice(arena_state.allocator());
    assert(args.len >= 1);
    const argv = try arena_state.allocator().alloc([]const u8, args.len - 1);
    for (args[1..], argv) |a, *dst| dst.* = a;
    const cpu_count: u32 = @intCast(@max(try std.Thread.getCpuCount(), 1));
    assert(cpu_count >= 1);

    var buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buf);
    const env: RunEnv = .{ .io = io, .cpu_count = cpu_count, .prog_name = args[0] };
    const gpa = std.heap.smp_allocator;
    const code = try run_cli(gpa, env, argv, pipeline_runner, &stdout.interface);
    try stdout.interface.flush();
    std.process.exit(code);
}

// ---- tests ----

const testing = std.testing;

fn has(haystack: []const u8, needle: []const u8) bool {
    assert(needle.len > 0);
    assert(haystack.len < std.math.maxInt(u32));
    return std.mem.indexOf(u8, haystack, needle) != null;
}

fn parse_ok(argv: []const []const u8) !CliOptions {
    var diag: Diagnostic = .{};
    const opts = try parse_command_line("tiger-tla", argv, 8, &diag);
    assert(opts.workers >= 1);
    assert(diag.arg.len == 0);
    return opts;
}

fn parse_fails(argv: []const []const u8, expected: ParseError) !Diagnostic {
    var diag: Diagnostic = .{};
    try testing.expectError(expected, parse_command_line("tiger-tla", argv, 8, &diag));
    assert(argv.len < 64);
    return diag;
}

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
    _ = try parse_fails(&.{ "-simulate", "S" }, error.UnknownOption);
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

fn render_report(gpa: std.mem.Allocator, res: *const types.CheckResult, tool: bool) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    try write_report(.{ .w = &aw.writer, .tool = tool }, res, "2026-12-01 10:00:00");
    assert(aw.written().len > 0);
    var list = aw.toArrayList();
    return list.toOwnedSlice(gpa);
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
    try testing.expect(std.mem.endsWith(u8, c, "2500 states generated, 7 distinct states found, " ++
        "0 states left on queue.\n"));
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
    try testing.expectEqualStrings(
        "{\"status\":\"property\",\"name\":\"Live\",\"message\":\"a \\\"b\\\"\\n\"," ++
            "\"generated\":10,\"distinct\":9,\"queue\":0,\"depth\":3," ++
            "\"init_generated\":2,\"init_distinct\":1," ++
            "\"outdegree\":{\"min\":1,\"avg\":1,\"p95\":2,\"max\":2},\"loop_to\":1,\"loopTo\":1}\n",
        aw.written(),
    );
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(i64, 9), parsed.value.object.get("distinct").?.integer);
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

fn test_env(io: std.Io) RunEnv {
    const env: RunEnv = .{ .io = io, .cpu_count = 4, .prog_name = "tiger-tla" };
    assert(env.cpu_count >= 1);
    assert(env.prog_name.len > 0);
    return env;
}

const FakeEngine = struct {
    result: types.CheckResult,

    fn runner(self: *FakeEngine) EngineRunner {
        assert(self.result.violated_name == null);
        assert(self.result.distinct <= self.result.generated or self.result.generated == 0);
        return .{ .ctx = self, .run_fn = run };
    }

    fn run(
        ctx: ?*anyopaque,
        gpa: std.mem.Allocator,
        request: *const EngineRequest,
        out: *types.CheckResult,
    ) EngineError!void {
        const self: *FakeEngine = @ptrCast(@alignCast(ctx.?));
        assert(std.mem.endsWith(u8, request.spec_path, ".tla"));
        assert(std.mem.endsWith(u8, request.config_path, ".cfg"));
        out.* = self.result;
        out.violated_name = try gpa.dupe(u8, "Inv");
    }
};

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
