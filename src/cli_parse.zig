//! TLC-compatible command-line parsing for the `ttla` driver.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const cli_opts = @import("cli_opts.zig");

const CliOptions = cli_opts.CliOptions;
const Diagnostic = cli_opts.Diagnostic;
const ParseError = cli_opts.ParseError;
const ignored_flags = cli_opts.ignored_flags;
const ignored_with_value = cli_opts.ignored_with_value;
const library_dirs_cap = cli_opts.library_dirs_cap;
const observation_cap = cli_opts.observation_cap;
const workers_max = cli_opts.workers_max;

pub fn is_one_of(arg: []const u8, comptime list: []const []const u8) bool {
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
        opts.workers_explicit = true;
        return;
    }
    const n = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadWorkers;
    if (n == 0) return error.ZeroWorkers;
    if (n > workers_max) return error.BadWorkers;
    opts.workers = n;
    opts.auto_workers = false;
    opts.workers_explicit = true;
}

fn parse_tier(value: []const u8) ParseError!types.TierMode {
    comptime assert(@typeInfo(types.TierMode).@"enum".field_names.len == 4);
    assert(value.len < std.math.maxInt(u32));
    if (std.mem.eql(u8, value, "auto")) return .auto;
    if (std.mem.eql(u8, value, "general")) return .force_general;
    if (std.mem.eql(u8, value, "bitpack")) return .force_bitpack;
    if (std.mem.eql(u8, value, "compare")) return .compare_tiers;
    return error.BadTier;
}

const fpmem_mib_max: u32 = 1024 * 1024;

const fpmem_fraction_base_mib: f64 = 4096.0;

fn parse_fpmem(value: []const u8) ParseError!u32 {
    assert(value.len < std.math.maxInt(u32));
    assert(fpmem_mib_max >= 1024);
    if (value.len == 0) return error.BadNumber;
    if (std.fmt.parseUnsigned(u32, value, 10)) |n| {
        if (n == 0 or n > fpmem_mib_max) return error.BadNumber;
        return n;
    } else |_| {}
    const f = std.fmt.parseFloat(f64, value) catch return error.BadNumber;
    if (!std.math.isFinite(f) or f <= 0.0) return error.BadNumber;
    if (f < 1.0) {
        const mapped: u32 = @intFromFloat(@round(f * fpmem_fraction_base_mib));
        return @max(@as(u32, 1), mapped);
    }
    if (f > @as(f64, @floatFromInt(fpmem_mib_max))) return error.BadNumber;
    return @intFromFloat(@round(f));
}

fn parse_signed_u64(value: []const u8) ParseError!u64 {
    assert(value.len < std.math.maxInt(u32));
    if (value.len == 0) return error.BadNumber;
    if (value[0] == '-') {
        const s = std.fmt.parseInt(i64, value, 10) catch return error.BadNumber;
        return @bitCast(s);
    }
    return std.fmt.parseUnsigned(u64, value, 10) catch return error.BadNumber;
}

fn apply_sim_params(params: []const u8, opts: *CliOptions) ParseError!void {
    assert(opts.simulate);
    assert(params.len > 0);
    var it = std.mem.splitScalar(u8, params, ',');
    while (it.next()) |part| {
        if (part.len == 0) continue;
        if (std.mem.startsWith(u8, part, "num=")) {
            opts.sim_num = std.fmt.parseUnsigned(u64, part[4..], 10) catch
                return error.BadNumber;
        } else if (std.mem.startsWith(u8, part, "file=")) {
            if (part.len == 5) return error.MissingValue;
            opts.sim_file = part[5..];
        } else if (std.mem.eql(u8, part, "stats")) {
            opts.sim_stats = true;
        } else if (std.mem.startsWith(u8, part, "stats=")) {
            const val = part[6..];
            if (std.mem.eql(u8, val, "none")) {
                opts.sim_stats = false;
            } else if (std.mem.eql(u8, val, "basic") or std.mem.eql(u8, val, "full")) {
                opts.sim_stats = true;
            } else {
                return error.UnknownOption;
            }
        } else {
            return error.UnknownOption;
        }
    }
}

fn is_sim_param_token(tok: []const u8) bool {
    assert(tok.len < std.math.maxInt(u32));
    if (tok.len == 0 or tok[0] == '-') return false;
    return std.mem.indexOfScalar(u8, tok, '=') != null or std.mem.eql(u8, tok, "stats");
}

/// Applies a flag without a value; returns false when `arg` is not one.
/// `--perf-report` and `--perf-json` (the latter implies the former).
fn apply_perf_flag(arg: []const u8, opts: *CliOptions) bool {
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (std.mem.eql(u8, arg, "--perf-report") or std.mem.eql(u8, arg, "-perf-report")) {
        opts.perf_report = true;
        return true;
    }
    if (std.mem.eql(u8, arg, "--perf-json") or std.mem.eql(u8, arg, "-perf-json")) {
        opts.json = true;
        opts.perf_report = true;
        return true;
    }
    return false;
}

fn apply_flag(arg: []const u8, opts: *CliOptions) bool {
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (apply_perf_flag(arg, opts)) return true;
    if (std.mem.eql(u8, arg, "-deadlock")) {
        opts.check_deadlock = false;
    } else if (std.mem.eql(u8, arg, "-simulate")) {
        opts.simulate = true;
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
    } else if (std.mem.eql(u8, arg, "-continue")) {
        opts.continue_on_error = true;
    } else if (std.mem.eql(u8, arg, "-view")) {
        opts.apply_view = true;
    } else if (std.mem.eql(u8, arg, "--exact-keys")) {
        opts.exact_keys = true;
    } else if (std.mem.eql(u8, arg, "--por")) {
        opts.por = true;
    } else if (std.mem.eql(u8, arg, "--symbolic") or std.mem.eql(u8, arg, "-symbolic")) {
        opts.symbolic = true;
    } else if (std.mem.eql(u8, arg, "--symbolic=ic3") or std.mem.eql(u8, arg, "-symbolic=ic3")) {
        opts.symbolic_ic3 = true;
    } else if (std.mem.eql(u8, arg, "--portfolio") or std.mem.eql(u8, arg, "-portfolio")) {
        opts.portfolio = true;
    } else if (std.mem.eql(u8, arg, "--prove") or std.mem.eql(u8, arg, "-prove")) {
        opts.prove = true;
    } else if (std.mem.eql(u8, arg, "--vacuity") or std.mem.eql(u8, arg, "-vacuity")) {
        opts.vacuity = true;
    } else if (std.mem.eql(u8, arg, "--require-all-actions")) {
        opts.require_all_actions = true;
    } else if (std.mem.eql(u8, arg, "--require-all-fields")) {
        opts.require_all_fields = true;
    } else if (std.mem.eql(u8, arg, "--cache") or std.mem.eql(u8, arg, "-cache")) {
        opts.use_cache = true;
    } else if (std.mem.eql(u8, arg, "--gpu") or std.mem.eql(u8, arg, "-gpu")) {
        opts.gpu = true;
    } else if (std.mem.eql(u8, arg, "--gpu-sim") or std.mem.eql(u8, arg, "-gpu-sim")) {
        opts.gpu_sim = true;
    } else if (std.mem.eql(u8, arg, "--auto-symmetry") or
        std.mem.eql(u8, arg, "-auto-symmetry"))
    {
        opts.auto_symmetry = true;
    } else if (std.mem.eql(u8, arg, "--diff-trace") or std.mem.eql(u8, arg, "-difftrace")) {
        opts.diff_trace = true;
    } else if (std.mem.eql(u8, arg, "--unicode") or std.mem.eql(u8, arg, "-unicode")) {
        opts.unicode = true;
    } else if (std.mem.eql(u8, arg, "--auto-cfg") or std.mem.eql(u8, arg, "-auto-cfg")) {
        opts.auto_cfg = true;
    } else if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
        opts.help = true;
    } else if (is_one_of(arg, &.{ "-version", "--version" })) {
        opts.show_version = true;
    } else if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
        opts.add_library_list(arg["-DTLA-Library=".len..]);
    } else {
        return is_one_of(arg, &ignored_flags);
    }
    return true;
}

fn apply_ext_valued(arg: []const u8, value: []const u8, opts: *CliOptions) ParseError!bool {
    assert(arg.len > 0);
    assert(opts.workers >= 1);
    if (std.mem.eql(u8, arg, "--symbolic-depth") or std.mem.eql(u8, arg, "-symbolic-depth")) {
        opts.symbolic_depth = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
    } else if (std.mem.eql(u8, arg, "--triage-depth") or std.mem.eql(u8, arg, "-triage-depth")) {
        const d = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
        if (d > 1024) return error.BadNumber;
        opts.triage_depth = d;
    } else if (std.mem.eql(u8, arg, "--trace") or std.mem.eql(u8, arg, "-trace")) {
        if (value.len == 0) return error.MissingValue;
        opts.trace_path = value;
    } else if (std.mem.eql(u8, arg, "--trace-format") or std.mem.eql(u8, arg, "-trace-format")) {
        opts.trace_format = try parse_trace_format(value);
    } else if (std.mem.eql(u8, arg, "--dump-itf") or std.mem.eql(u8, arg, "-dump-itf")) {
        if (value.len == 0) return error.MissingValue;
        opts.dump_itf = value;
    } else if (std.mem.eql(u8, arg, "--max-hidden-steps")) {
        const d = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
        if (d > 1024) return error.BadNumber;
        opts.max_hidden_steps = d;
    } else if (std.mem.eql(u8, arg, "--max-stutters")) {
        opts.max_stutters = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
    } else if (std.mem.eql(u8, arg, "--cache-dir") or std.mem.eql(u8, arg, "-cache-dir")) {
        if (value.len == 0) return error.MissingValue;
        opts.cache_dir = value;
        opts.use_cache = true;
    } else if (std.mem.eql(u8, arg, "--observation") or std.mem.eql(u8, arg, "-observation")) {
        if (value.len == 0) return error.MissingValue;
        if (opts.observation_count >= observation_cap) return error.BadNumber;
        opts.observation_entries[opts.observation_count] = value;
        opts.observation_count += 1;
    } else if (std.mem.eql(u8, arg, "--export-btor2") or std.mem.eql(u8, arg, "-export-btor2")) {
        if (value.len == 0) return error.MissingValue;
        opts.export_btor2_path = value;
    } else if (std.mem.eql(u8, arg, "--ic3-solver") or std.mem.eql(u8, arg, "-ic3-solver")) {
        if (value.len == 0) return error.MissingValue;
        opts.ic3_solver = value;
        opts.symbolic_ic3 = true;
    } else if (std.mem.eql(u8, arg, "--hunters") or std.mem.eql(u8, arg, "-hunters")) {
        const n = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
        if (n == 0 or n > tiger_tla.portfolio.max_hunters) return error.BadNumber;
        opts.hunters = n;
        opts.portfolio = true;
    } else if (std.mem.eql(u8, arg, "--dump-mermaid") or std.mem.eql(u8, arg, "-dump-mermaid")) {
        if (value.len == 0) return error.MissingValue;
        opts.dump_mermaid = value;
    } else if (std.mem.eql(u8, arg, "--mermaid-style")) {
        opts.mermaid_style = try parse_mermaid_style(value);
    } else if (std.mem.eql(u8, arg, "--dump-svg") or std.mem.eql(u8, arg, "-dump-svg")) {
        if (value.len == 0) return error.MissingValue;
        opts.dump_svg = value;
    } else if (std.mem.eql(u8, arg, "--svg-theme")) {
        opts.svg_theme = try parse_svg_theme(value);
    } else if (std.mem.eql(u8, arg, "-DTLA-Library")) {
        opts.add_library_list(value);
    } else {
        return is_one_of(arg, &ignored_with_value);
    }
    return true;
}

fn parse_mermaid_style(value: []const u8) ParseError!tiger_tla.trace_viz.MermaidStyle {
    assert(value.len < std.math.maxInt(u32));
    if (std.mem.eql(u8, value, "state")) return .state;
    if (std.mem.eql(u8, value, "sequence")) return .sequence;
    assert(!std.mem.eql(u8, value, "state"));
    return error.UnknownOption;
}

fn parse_svg_theme(value: []const u8) ParseError!tiger_tla.trace_viz.SvgTheme {
    assert(value.len < std.math.maxInt(u32));
    if (std.mem.eql(u8, value, "dark")) return .dark;
    if (std.mem.eql(u8, value, "light")) return .light;
    assert(!std.mem.eql(u8, value, "dark"));
    return error.UnknownOption;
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
    } else if (std.mem.eql(u8, arg, "-depth")) {
        const d = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
        if (d == 0) return error.BadNumber;
        opts.sim_depth = d;
    } else if (std.mem.eql(u8, arg, "-seed")) {
        opts.sim_seed = try parse_signed_u64(value);
        opts.sim_seed_set = true;
    } else if (std.mem.eql(u8, arg, "-aril")) {
        opts.sim_aril = try parse_signed_u64(value);
    } else if (std.mem.eql(u8, arg, "-maxSetSize")) {
        const n = std.fmt.parseUnsigned(u64, value, 10) catch return error.BadNumber;
        if (n == 0) return error.BadNumber;
        opts.max_set_size = n;
    } else if (std.mem.eql(u8, arg, "-dfid")) {
        const d = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
        if (d == 0) return error.BadNumber;
        opts.dfid_depth = d;
    } else if (std.mem.eql(u8, arg, "-store")) {
        if (value.len == 0) return error.MissingValue;
        opts.store_dir = value;
    } else if (std.mem.eql(u8, arg, "-recover")) {
        if (value.len == 0) return error.MissingValue;
        opts.recover_dir = value;
    } else if (std.mem.eql(u8, arg, "-checkpoint")) {
        opts.checkpoint_mins = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
    } else if (std.mem.eql(u8, arg, "--checkpoint-levels")) {
        const n = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
        if (n == 0) return error.BadNumber;
        opts.checkpoint_levels = n;
    } else if (std.mem.eql(u8, arg, "-fp")) {
        const idx = std.fmt.parseUnsigned(u8, value, 10) catch return error.BadNumber;
        if (idx >= 131) return error.BadNumber;
        opts.fp_index = idx;
    } else if (std.mem.eql(u8, arg, "-fpmem") or std.mem.eql(u8, arg, "--fp-mem")) {
        opts.fp_mem_mib = try parse_fpmem(value);
    } else {
        return apply_ext_valued(arg, value, opts);
    }
    return true;
}

fn takes_value(arg: []const u8) bool {
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (is_one_of(arg, &.{
        "-config",             "-workers",        "-metadir",           "--tier",
        "-depth",              "-seed",           "-aril",              "-maxSetSize",
        "-dfid",               "-store",          "-recover",           "-checkpoint",
        "--checkpoint-levels", "-fp",             "-fpmem",             "--fp-mem",
        "--symbolic-depth",    "-symbolic-depth", "--triage-depth",     "-triage-depth",
        "--trace",             "-trace",          "--max-hidden-steps", "--max-stutters",
        "--cache-dir",         "-cache-dir",      "--observation",      "-observation",
        "-DTLA-Library",       "--export-btor2",  "-export-btor2",      "--ic3-solver",
        "-ic3-solver",         "--hunters",       "-hunters",           "--dump-itf",
        "-dump-itf",           "--trace-format",  "-trace-format",
    })) return true;
    if (is_one_of(arg, &.{
        "--dump-mermaid", "-dump-mermaid", "--mermaid-style",
        "--dump-svg",     "-dump-svg",     "--svg-theme",
    })) return true;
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
            if (std.mem.eql(u8, arg, "-dump")) {
                try parse_dump_arg(argv, &i, diag, &opts);
            } else if (std.ascii.eqlIgnoreCase(arg, "-dumpTrace")) {
                try parse_dump_trace_arg(argv, &i, diag, &opts);
            } else if (std.ascii.eqlIgnoreCase(arg, "-loadTrace")) {
                try parse_load_trace_arg(argv, &i, diag, &opts);
            } else if (std.mem.eql(u8, arg, "--dump-gpu-kernel")) {
                try parse_dump_gpu_arg(argv, &i, diag, &opts);
            } else if (takes_value(arg)) {
                i += 1;
                if (i == argv.len) return error.MissingValue;
                diag.other = argv[i];
                assert(try apply_valued(arg, argv[i], cpu_count, &opts));
            } else if (apply_flag(arg, &opts)) {
                if (std.mem.eql(u8, arg, "-simulate") and i + 1 < argv.len and
                    is_sim_param_token(argv[i + 1]))
                {
                    i += 1;
                    diag.other = argv[i];
                    try apply_sim_params(argv[i], &opts);
                }
            } else {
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

fn parse_dump_arg(
    argv: []const []const u8,
    idx: *usize,
    diag: *Diagnostic,
    opts: *CliOptions,
) ParseError!void {
    assert(idx.* < argv.len);
    assert(std.mem.eql(u8, argv[idx.*], "-dump"));
    idx.* += 1;
    if (idx.* == argv.len) return error.MissingValue;
    if (std.mem.eql(u8, argv[idx.*], "dot") and idx.* + 1 < argv.len) {
        opts.dump_dot = true;
        idx.* += 1;
    }
    diag.other = argv[idx.*];
    if (argv[idx.*].len == 0) return error.MissingValue;
    opts.dump_path = argv[idx.*];
}

fn parse_dump_trace_arg(
    argv: []const []const u8,
    idx: *usize,
    diag: *Diagnostic,
    opts: *CliOptions,
) ParseError!void {
    assert(idx.* < argv.len);
    assert(std.ascii.eqlIgnoreCase(argv[idx.*], "-dumpTrace"));
    if (idx.* + 2 >= argv.len) return error.MissingValue;
    const fmt_str = argv[idx.* + 1];
    const path = argv[idx.* + 2];
    diag.other = fmt_str;
    if (fmt_str.len == 0 or path.len == 0) return error.MissingValue;
    const fmt: types.DumpTraceFormat = if (std.ascii.eqlIgnoreCase(fmt_str, "json"))
        .json
    else if (std.ascii.eqlIgnoreCase(fmt_str, "tla"))
        .tla
    else if (std.ascii.eqlIgnoreCase(fmt_str, "cbor"))
        .cbor
    else if (std.ascii.eqlIgnoreCase(fmt_str, "dot"))
        .dot
    else if (std.ascii.eqlIgnoreCase(fmt_str, "tlcaction"))
        .tlcaction
    else if (std.ascii.eqlIgnoreCase(fmt_str, "tlc"))
        .tlc
    else
        return error.BadTraceFormat;
    if (opts.dump_trace_count < opts.dump_trace_entries.len) {
        opts.dump_trace_entries[opts.dump_trace_count] = .{ .format = fmt, .path = path };
        opts.dump_trace_count += 1;
    }
    idx.* += 2;
}

fn parse_load_trace_arg(
    argv: []const []const u8,
    idx: *usize,
    diag: *Diagnostic,
    opts: *CliOptions,
) ParseError!void {
    assert(idx.* < argv.len);
    assert(std.ascii.eqlIgnoreCase(argv[idx.*], "-loadTrace"));
    if (idx.* + 2 >= argv.len) return error.MissingValue;
    const fmt_str = argv[idx.* + 1];
    const path = argv[idx.* + 2];
    diag.other = fmt_str;
    if (fmt_str.len == 0 or path.len == 0) return error.MissingValue;
    const fmt: types.LoadTraceFormat = if (std.ascii.eqlIgnoreCase(fmt_str, "json"))
        .json
    else if (std.ascii.eqlIgnoreCase(fmt_str, "tlc"))
        .tlc
    else
        return error.BadTraceFormat;
    opts.load_trace_format = fmt;
    opts.load_trace_path = path;
    idx.* += 2;
}

fn has_another_positional(rest: []const []const u8) bool {
    assert(rest.len < std.math.maxInt(u32));
    var j: usize = 0;
    while (j < rest.len) : (j += 1) {
        const tok = rest[j];
        if (tok.len > 1 and tok[0] == '-') {
            if (std.mem.eql(u8, tok, "-dump")) {
                j += 1;
                if (j < rest.len and std.mem.eql(u8, rest[j], "dot")) j += 1;
            } else if (std.ascii.eqlIgnoreCase(tok, "-dumpTrace") or
                std.ascii.eqlIgnoreCase(tok, "-loadTrace"))
            {
                j += 2;
            } else if (takes_value(tok)) {
                j += 1;
            }
        } else if (tok.len > 0) {
            assert(tok[0] != '-' or tok.len == 1);
            return true;
        }
    }
    assert(j >= rest.len);
    return false;
}

fn parse_dump_gpu_arg(
    argv: []const []const u8,
    idx: *usize,
    diag: *Diagnostic,
    opts: *CliOptions,
) ParseError!void {
    assert(idx.* < argv.len);
    assert(std.mem.eql(u8, argv[idx.*], "--dump-gpu-kernel"));
    idx.* += 1;
    if (idx.* == argv.len) return error.MissingValue;
    diag.other = argv[idx.*];
    opts.dump_gpu_target = tiger_tla.gpu_msl.Target.parse(argv[idx.*]) orelse
        return error.BadGpuTarget;
    if (idx.* + 1 < argv.len) {
        const cand = argv[idx.* + 1];
        const is_flag = cand.len > 1 and cand[0] == '-';
        if (!is_flag and (std.mem.eql(u8, cand, "-") or opts.spec != null or
            has_another_positional(argv[idx.* + 2 ..])))
        {
            if (cand.len == 0) return error.MissingValue;
            idx.* += 1;
            opts.dump_gpu_path = cand;
        }
    }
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

fn is_java_shim_name(base: []const u8) bool {
    assert(base.len < std.math.maxInt(u32));
    return std.mem.eql(u8, base, "java") or
        std.mem.startsWith(u8, base, "ttla-java") or
        std.mem.startsWith(u8, base, "tiger-tla-java");
}

/// Parses a full command line: `prog_name` decides the java shim
/// (`java`, `ttla-java`, `tiger-tla-java`), as does a leading `java` argument.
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
    var java = is_java_shim_name(base);
    if (!java and rest.len > 0 and std.mem.eql(u8, rest[0], "java")) {
        java = true;
        rest = rest[1..];
    }
    var java_prefix: []const []const u8 = &.{};
    if (java) {
        const before = rest.len;
        rest = try strip_java_shim(rest, diag);
        const consumed = before - rest.len - 1;
        java_prefix = (if (is_java_shim_name(base)) argv else argv[1..])[0..consumed];
    }
    var opts = try parse_args(rest, cpu_count, diag);
    collect_shim_libraries(java_prefix, &opts);
    opts.java_shim = java;
    return opts;
}

fn collect_shim_libraries(jvm_args: []const []const u8, opts: *CliOptions) void {
    assert(jvm_args.len < std.math.maxInt(u32));
    assert(opts.library_count <= library_dirs_cap);
    for (jvm_args) |arg| {
        if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
            opts.add_library_list(arg["-DTLA-Library=".len..]);
        }
    }
}

pub fn merge_library_dirs(
    gpa: std.mem.Allocator,
    cli_dirs: []const []const u8,
    env_dirs: []const []const u8,
) ![]const []const u8 {
    assert(cli_dirs.len <= library_dirs_cap);
    assert(env_dirs.len < std.math.maxInt(u32));
    const total = cli_dirs.len + env_dirs.len;
    const merged = try gpa.alloc([]const u8, total);
    @memcpy(merged[0..cli_dirs.len], cli_dirs);
    @memcpy(merged[cli_dirs.len..total], env_dirs);
    return merged;
}

pub fn parse_trace_format(raw: []const u8) ParseError!tiger_tla.itf.TraceFormat {
    assert(raw.len < std.math.maxInt(u32));
    if (std.mem.eql(u8, raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "ndjson")) return .ndjson;
    if (std.mem.eql(u8, raw, "itf")) return .itf;
    assert(!std.mem.eql(u8, raw, "itf"));
    return error.BadTraceFormat;
}
