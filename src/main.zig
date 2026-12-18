//! tiger-tla command-line driver: a drop-in replacement for TLC's command line.
//!
//! Accepts TLC's flags (plus the `java -cp tla2tools.jar tlc2.TLC ...` shim and `--tier`), prints
//! TLC-compatible text (optionally with `-tool` message framing) or a single `-json` result line,
//! and exits with TLC's exit codes. The checking pipeline is reached through `EngineRunner`, so the
//! CLI, its formatting and its exit codes are testable without a model.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const localtime = @import("localtime.zig");
const mcp = @import("mcp.zig");
const skill = @import("skill.zig");
const types = tiger_tla.types;

pub const version = build_options.version;

/// Exit code for command-line usage errors (TLC and fasttlc use 1).
pub const exit_usage: u8 = 1;

pub const library_dirs_cap: usize = 16;
pub const observation_cap: usize = tiger_tla.vacuity.observations_cap;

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
    BadTraceFormat,
    BadGpuTarget,
    BadNumber,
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
    workers_explicit: bool = false,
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
    simulate: bool = false,
    sim_seed: u64 = 0,
    sim_seed_set: bool = false,
    sim_aril: u64 = 0,
    sim_depth: u32 = 100,
    sim_num: u64 = 0,
    sim_stats: bool = false,
    sim_file: ?[]const u8 = null,
    dump_path: ?[]const u8 = null,
    dump_dot: bool = false,
    dump_trace_entries: [16]types.DumpTraceSpec = undefined,
    dump_trace_count: u8 = 0,
    load_trace_format: ?types.LoadTraceFormat = null,
    load_trace_path: ?[]const u8 = null,
    dump_itf: ?[]const u8 = null,
    dump_mermaid: ?[]const u8 = null,
    mermaid_style: tiger_tla.trace_viz.MermaidStyle = .state,
    dump_svg: ?[]const u8 = null,
    svg_theme: tiger_tla.trace_viz.SvgTheme = .dark,
    continue_on_error: bool = false,
    max_set_size: u64 = 0,
    apply_view: bool = false,
    exact_keys: bool = false,
    por: bool = false,
    dfid_depth: u32 = 0,
    diff_trace: bool = false,
    store_dir: ?[]const u8 = null,
    recover_dir: ?[]const u8 = null,
    checkpoint_mins: u32 = 0,
    checkpoint_levels: u32 = 0,
    fp_index: u8 = 0,
    fp_mem_mib: u32 = 0,
    symbolic: bool = false,
    symbolic_depth: u32 = 32,
    auto_symmetry: bool = false,
    library_entries: [library_dirs_cap][]const u8 = undefined,
    library_count: u8 = 0,
    prove: bool = false,
    triage_depth: u32 = 8,
    trace_path: ?[]const u8 = null,
    trace_format: tiger_tla.itf.TraceFormat = .auto,
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    max_stutters: ?u32 = null,
    use_cache: bool = false,
    cache_dir: []const u8 = ".tgr_cache",
    unicode: bool = false,
    auto_cfg: bool = false,
    vacuity: bool = false,
    observation_entries: [observation_cap][]const u8 = undefined,
    observation_count: u8 = 0,
    export_btor2_path: ?[]const u8 = null,
    ic3_solver: ?[]const u8 = null,
    symbolic_ic3: bool = false,
    portfolio: bool = false,
    hunters: u32 = 0,
    gpu: bool = false,
    gpu_sim: bool = false,
    dump_gpu_target: ?tiger_tla.gpu_msl.Target = null,
    dump_gpu_path: ?[]const u8 = null,
    aot: bool = false,
    aot_cache_dir: ?[]const u8 = null,
    no_aot_cache: bool = false,
    perf_report: bool = false,

    pub fn observations(self: *const CliOptions) []const []const u8 {
        assert(self.observation_count <= observation_cap);
        assert(self.workers >= 1);
        return self.observation_entries[0..self.observation_count];
    }

    pub fn library_dirs(self: *const CliOptions) []const []const u8 {
        assert(self.library_count <= library_dirs_cap);
        assert(self.triage_depth <= 1024);
        return self.library_entries[0..self.library_count];
    }

    pub fn dump_traces(self: *const CliOptions) []const types.DumpTraceSpec {
        assert(self.dump_trace_count <= self.dump_trace_entries.len);
        assert(self.workers >= 1);
        return self.dump_trace_entries[0..self.dump_trace_count];
    }

    pub fn add_library_list(self: *CliOptions, raw: []const u8) void {
        assert(self.library_count <= library_dirs_cap);
        assert(raw.len < std.math.maxInt(u32));
        const sep: u8 = if (comptime builtin.target.os.tag == .windows) ';' else ':';
        var it = std.mem.splitScalar(u8, raw, sep);
        while (it.next()) |item| {
            if (item.len == 0) continue;
            if (self.library_count >= library_dirs_cap) break;
            self.library_entries[self.library_count] = item;
            self.library_count += 1;
        }
    }

    pub fn trace_options(self: *const CliOptions) tiger_tla.trace.TraceOptions {
        assert(self.max_hidden_steps <= 1024);
        assert(self.workers >= 1);
        return .{
            .max_hidden_steps = self.max_hidden_steps,
            .require_all_actions = self.require_all_actions,
            .require_all_fields = self.require_all_fields,
            .max_stutters = self.max_stutters,
            .json_output = self.json,
            .diff_trace = true,
        };
    }

    pub fn check_options(self: *const CliOptions) types.CheckOptions {
        assert(self.workers >= 1);
        assert(self.workers <= workers_max);
        const ckpt_dir: ?[]const u8 = if (self.store_dir) |d|
            d
        else if (self.metadir) |d|
            d
        else if (self.checkpoint_mins > 0 or self.checkpoint_levels > 0)
            "states"
        else
            null;
        return .{
            .workers = self.workers,
            .auto_workers = self.auto_workers,
            .check_deadlock = self.check_deadlock,
            .json_output = self.json,
            .quiet = self.terse,
            .tier_mode = self.tier_mode,
            .simulate = self.simulate,
            .sim_seed = self.sim_seed,
            .sim_seed_set = self.sim_seed_set,
            .sim_aril = self.sim_aril,
            .sim_depth = self.sim_depth,
            .sim_num = self.sim_num,
            .sim_stats = self.sim_stats,
            .sim_file = self.sim_file,
            .dump_path = self.dump_path,
            .dump_dot = self.dump_dot,
            .dump_traces = self.dump_traces(),
            .load_trace_format = self.load_trace_format,
            .load_trace_path = self.load_trace_path,
            .continue_on_error = self.continue_on_error,
            .max_set_size = self.max_set_size,
            .apply_view = self.apply_view,
            .no_warning = self.no_warning,
            .echo_prints = !self.json and !self.terse,
            .exact_keys = self.exact_keys,
            .por = self.por,
            .dfid_depth = self.dfid_depth,
            .diff_trace = self.diff_trace,
            .store_dir = self.store_dir,
            .checkpoint_dir = ckpt_dir,
            .recover_dir = self.recover_dir,
            .checkpoint_mins = self.checkpoint_mins,
            .checkpoint_levels = self.checkpoint_levels,
            .fp_index = self.fp_index,
            .fp_mem_mib = self.fp_mem_mib,
            .symbolic = self.symbolic,
            .symbolic_depth = self.symbolic_depth,
            .auto_symmetry = self.auto_symmetry,
            .library_dirs = self.library_dirs(),
            .prove = self.prove,
            .triage_depth = self.triage_depth,
            .use_cache = self.use_cache,
            .cache_dir = self.cache_dir,
        };
    }
};

/// TLC options that take one value and do not change the checking result here
/// (fingerprint/storage tuning, coverage, liveness timing).
const ignored_with_value = [_][]const u8{
    "-fpbits", "-coverage", "-lncheck",
};

/// TLC options without a value that do not change the checking result here.
const ignored_flags = [_][]const u8{"-gzip"};

const usage =
    \\ttla (tiger-tla) - a TLA+ model checker (TLC-compatible command line)
    \\
    \\Usage: ttla [options] SPEC[.tla]
    \\       ttla mcp
    \\       ttla skill [--list | --guide <slug>] [--json]
    \\       ttla explain <CODE|EXIT|SLUG|--list> [-json]
    \\       ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]
    \\       ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]
    \\       ttla conform [options] SPEC[.tla] TRACE
    \\       ttla mutate [options] SPEC[.tla]
    \\       ttla quality [options] SPEC[.tla]
    \\       ttla suite [options] SUITE.(json|toml|cfg)
    \\       ttla typecheck [-json] [-DTLA-Library=DIRS] SPEC[.tla]
    \\       ttla lsp
    \\       ttla debug [--stdio | --port 4712] [-config FILE] [--explore] [SPEC[.tla]]
    \\       ttla java [jvm options] tlc2.TLC [options] SPEC[.tla]
    \\
    \\  -config FILE          configuration file (default: SPEC.cfg)
    \\  -workers N|auto       number of worker threads (auto: one per core)
    \\  -deadlock             do not check for deadlock
    \\  -simulate [PARAMS]    random simulation (num=N,file=PREFIX,stats=basic)
    \\  -depth N              maximum trace depth for -simulate (default: 100)
    \\  -seed N               PRNG seed for -simulate
    \\  -aril N               PRNG aril for -simulate
    \\  -dump [dot] FILE      write reachable state graph (TLC text or Graphviz DOT)
    \\  -dumpTrace FMT FILE   dump counterexample trace (json, tla, cbor, dot, tlcaction, tlc)
    \\  -loadTrace FMT FILE   constrain BFS to a loaded trace (json, tlc)
    \\  --dump-itf FILE       write counterexample trace in ADR-015 ITF JSON format
    \\  --dump-mermaid FILE   export counterexample trace as Mermaid diagram
    \\  --mermaid-style S     Mermaid diagram style: state|sequence (default: state)
    \\  --dump-svg FILE       export counterexample trace (or AnimView) as standalone SVG
    \\  --svg-theme T         SVG diagram theme: dark|light (default: dark)
    \\  -json                 print a single JSON result object instead of TLC output
    \\  -tool                 machine-readable output (TLC's -tool message framing)
    \\  -terse                quieter output
    \\  -nowarning            suppress warnings
    \\  -cleanup, -noGenerateSpecTE, -metadir DIR   accepted for TLC compatibility
    \\  -store DIR            spill BFS frontier to checksummed 64 KiB chunks in DIR
    \\  -fpmem N|F, --fp-mem N
    \\                        fingerprint RAM cap in MiB (or 0<F<1 fraction) with -store
    \\  -checkpoint M         write atomic checkpoints every M minutes (0 disables)
    \\  --checkpoint-levels N write atomic checkpoints every N BFS levels
    \\  -recover DIR          resume checking from a verified checkpoint in DIR
    \\  -dfid N               bound breadth-first search at depth N
    \\  -fp N, -fpbits N, -coverage N, -lncheck S
    \\                        accepted for TLC compatibility (no effect on the result)
    \\  --tier auto|general|bitpack|compare   state-storage tier (default: auto)
    \\  --gpu                 opt-in Apple Silicon Metal GPU BFS (falls back to CPU JIT)
    \\  --gpu-sim             run the bit-exact pure-Zig GPU BFS kernel simulator on CPU
    \\  --dump-gpu-kernel msl|cuda [FILE]
    \\                        emit MSL 3.1 or CUDA C++ GPU BFS kernel (to FILE or stdout)
    \\  --aot                 opt-in AOT-compiled CPU mode: native module per spec (cc -O3),
    \\                        cached by BLAKE3; falls back to the default engine when declined
    \\  --aot-cache-dir DIR   AOT module cache (default: $XDG_CACHE_HOME/ttla/aot; implies --aot)
    \\  --no-aot-cache        recompile the AOT module instead of reading the cache (implies --aot)
    \\  --perf-report         print a local anonymized perf summary + GitHub issue URL (0 network)
    \\  --por                 opt-in Mode B certified safety+deadlock partial-order reduction
    \\  --symbolic            opt-in symbolic BMC + k-induction backend (QF_LIA + Booleans)
    \\  --symbolic=ic3        BTOR2 -> external IC3/PDR checker (rIC3/pono/bitwuzla/avr/btormc)
    \\  --symbolic-depth N    max BMC / k-induction unrolling depth (default: 32)
    \\  --export-btor2 FILE   export finite-domain spec to BTOR2 hardware model-checking format
    \\  --ic3-solver PATH     external BTOR2/IC3 solver binary (implies --symbolic=ic3)
    \\  --portfolio           race guided bug-hunters against exhaustive BFS (+ optional IC3)
    \\  --hunters N           guided bug-hunter threads for --portfolio (default 2 if workers>=2)
    \\  --prove               explicit inductive invariant prover (Init => Inv, Inv /\ Next => Inv')
    \\  --triage-depth N      bounded CTI reachability triage depth for --prove (default: 8)
    \\  --vacuity             detect dead Init, vacuous invariants, and dead Next actions
    \\  --observation OP      verify state predicate OP is reachable (repeatable witness check)
    \\  --trace FILE|-        validate an execution trace (NDJSON or ITF) against SPEC
    \\  --trace-format FMT    trace input format: auto (default), ndjson, or itf
    \\  --max-hidden-steps N  allow up to N hidden BFS steps between trace observations
    \\  --require-all-actions fail trace coverage if any spec Next disjunct is uncovered
    \\  --require-all-fields  fail trace if any observed state misses a spec variable
    \\  --max-stutters N      fail trace coverage if stuttering steps exceed N
    \\  --cache               opt-in two-stage BLAKE3 verification cache
    \\  --cache-dir DIR       verification cache directory (default: .tgr_cache, implies --cache)
    \\  -DTLA-Library=DIRS    additional EXTENDS/INSTANCE module search directories
    \\  --auto-symmetry       opt-in certified automatic symmetry reduction (safety mode)
    \\  --exact-keys          verify full state equality on fingerprint hits
    \\  --diff-trace          show only changed variables on counterexample steps 2+
    \\  --unicode             normalize RFC-5 Unicode TLA+ operators in memory before checking
    \\  --auto-cfg            infer a .cfg automatically when SPEC.cfg is missing
    \\  --help, -help, -h     show this help
    \\  -version              show the version
    \\
    \\Exit status: 0 success, 10 assumption, 11 deadlock, 12 safety, 13 liveness,
    \\20 conform/trace divergence, 21 trace error, 22 conform limit, 23 coverage failed,
    \\24 quality/mutation/suite gate failed, 150 parse error, 151 config error, 255 runtime error,
    \\1 usage error.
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
/// `--aot` and `--no-aot-cache` (the latter implies the former).
fn apply_aot_flag(arg: []const u8, opts: *CliOptions) bool {
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (std.mem.eql(u8, arg, "--aot") or std.mem.eql(u8, arg, "-aot")) {
        opts.aot = true;
        return true;
    }
    if (std.mem.eql(u8, arg, "--no-aot-cache") or std.mem.eql(u8, arg, "-no-aot-cache")) {
        opts.aot = true;
        opts.no_aot_cache = true;
        return true;
    }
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
    if (apply_aot_flag(arg, opts)) return true;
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
    } else if (std.mem.eql(u8, arg, "--aot-cache-dir") or std.mem.eql(u8, arg, "-aot-cache-dir")) {
        if (value.len == 0) return error.MissingValue;
        opts.aot_cache_dir = value;
        opts.aot = true;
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
        "--dump-mermaid",  "-dump-mermaid",  "--mermaid-style",
        "--dump-svg",      "-dump-svg",      "--svg-theme",
        "--aot-cache-dir", "-aot-cache-dir",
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
    if (res.simulated) {
        try rep.msg(
            2199,
            Reporter.cls_none,
            "The number of states generated: {d} (traces: {d}, max depth: {d}, avg depth: {d}, " ++
                "seed: {d}).",
            .{
                res.generated,
                res.sim_traces,
                res.depth,
                res.sim_avg_depth,
                @as(i64, @bitCast(res.sim_seed)),
            },
        );
        return;
    }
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

fn write_por_notice(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.por_active or res.por_fallback_reason == null or res.por_fallback_reason.?.len > 0);
    assert(res.por_invisible <= res.por_components);
    if (res.por_active) {
        try rep.msg(
            2269,
            Reporter.cls_none,
            "Mode B (--por): active ({d} components, {d} invisible, {d} ample commits).",
            .{ res.por_components, res.por_invisible, res.por_ample_commits },
        );
    } else if (res.por_fallback_reason) |why| {
        try rep.msg(
            2269,
            Reporter.cls_none,
            "Mode B (--por): falling back to Mode A ({s}).",
            .{why},
        );
    }
}

fn write_auto_sym_notice(
    rep: Reporter,
    res: *const types.CheckResult,
) std.Io.Writer.Error!void {
    assert(res.auto_sym_active or res.auto_sym_fallback_reason == null or
        res.auto_sym_fallback_reason.?.len > 0);
    assert(!res.auto_sym_active or res.auto_sym_blocks > 0);
    if (res.auto_sym_active) {
        try rep.msg(
            2271,
            Reporter.cls_none,
            "Auto-symmetry (--auto-symmetry): active ({d} block(s), {d} model values).",
            .{ res.auto_sym_blocks, res.auto_sym_elems },
        );
    } else if (res.auto_sym_fallback_reason) |why| {
        try rep.msg(
            2271,
            Reporter.cls_none,
            "Auto-symmetry (--auto-symmetry): falling back to unreduced ({s}).",
            .{why},
        );
    }
}

fn write_symbolic_notice(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.symbolic_active);
    assert(res.symbolic_k <= std.math.maxInt(u32));
    if (res.status == .ok and res.symbolic_proved) {
        try rep.msg(
            2270,
            Reporter.cls_none,
            "Symbolic mode (--symbolic): Proved safe for all depths via k-induction (k={d}).",
            .{res.symbolic_k},
        );
    } else if (res.status == .ok) {
        try rep.msg(
            2270,
            Reporter.cls_none,
            "Symbolic mode (--symbolic): Proved bounded-safe up to k={d}; unbounded proof open.",
            .{res.symbolic_k},
        );
    } else if (res.status == .invariant or res.status == .deadlock) {
        try rep.msg(
            2270,
            Reporter.cls_none,
            "Symbolic mode (--symbolic): counterexample found and verified via BMC at k={d}.",
            .{res.symbolic_k},
        );
    }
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
    if (res.violated_name) |prop_name| {
        try rep.msg(
            2116,
            Reporter.cls_error,
            "Temporal property {s} was violated.\n",
            .{prop_name},
        );
    } else {
        try rep.msg(2116, Reporter.cls_error, "Temporal properties were violated.\n", .{});
    }
    const intro = "The following behavior constitutes a counter-example:\n";
    try rep.msg(2264, Reporter.cls_error, intro, .{});
    if (res.trace_text) |trace| try rep.w.writeAll(trace);
    try rep.msg(2267, Reporter.cls_none, "Finished checking temporal properties in 00s at {s}", .{
        timestamp,
    });
    try write_counts(rep, res);
    if (res.depth > 0) {
        const fmt = "The depth of the complete state graph search is {d}.";
        try rep.msg(2194, Reporter.cls_none, fmt, .{res.depth});
    }
}

fn write_runtime_error(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.status == .runtime_error);
    const m = res.message orelse "unknown error";
    assert(m.len < std.math.maxInt(u32));
    if (res.eval_code == types.eval_code_invariant or res.eval_code == types.eval_code_spec) {
        try rep.msg(res.eval_code, Reporter.cls_error, "{s}", .{m});
        try write_trace(rep, res);
        try write_summary(rep, res);
        return;
    }
    if (std.mem.startsWith(u8, m, "Temporal formulas containing actions")) {
        try rep.msg(2100, Reporter.cls_error, "{s}", .{m});
        return;
    }
    if (std.mem.startsWith(u8, m, "TLC can't handle a number this big.")) {
        try rep.msg(2265, Reporter.cls_error, "{s}", .{m}); // EC.TLC_INTEGER_TOO_BIG
        return;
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
        .assumption => {
            try rep.msg(2104, Reporter.cls_error, "{s}", .{message});
            if (res.generated > 0) try write_summary(rep, res);
            return;
        },
        .tautology => return rep.msg(2253, Reporter.cls_error, "{s}", .{message}),
        .config_error => {
            try rep.msg(1000, Reporter.cls_error, "{s}", .{message});
            if (res.generated > 0) try write_summary(rep, res);
            return;
        },
        .parse_error => {
            if (message.len > 0) try rep.w.print("{s}\n", .{message});
            return rep.msg(3002, Reporter.cls_error, "Parsing or semantic analysis failed.", .{});
        },
        .invariant => if (res.safety_temporal) {
            try rep.msg(2116, Reporter.cls_error, "Temporal property {s} was violated.", .{name});
        } else if (res.initial_violation) {
            try rep.msg(
                2110,
                Reporter.cls_error,
                "Invariant {s} is violated by the initial state:",
                .{name},
            );
            if (res.trace_text) |trace| try rep.w.writeAll(trace);
            return write_summary(rep, res);
        } else {
            try rep.msg(2110, Reporter.cls_error, "Invariant {s} is violated.", .{name});
        },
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
    return write_json_opts(w, res, false, res.elapsed_ms);
}

fn write_json_opts(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
    include_perf: bool,
    elapsed_ms: u64,
) std.Io.Writer.Error!void {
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
    if (res.simulated) {
        try w.print(",\"traces\":{d},\"avg_depth\":{d},\"seed\":{d}", .{
            res.sim_traces, res.sim_avg_depth, @as(i64, @bitCast(res.sim_seed)),
        });
    }
    if (res.loop_to) |l| try w.print(",\"loop_to\":{d},\"loopTo\":{d}", .{ l, l });
    if (res.por_active) {
        try w.print(
            ",\"por_active\":true,\"por_components\":{d},\"por_invisible\":{d}," ++
                "\"por_ample_commits\":{d}",
            .{ res.por_components, res.por_invisible, res.por_ample_commits },
        );
    } else if (res.por_fallback_reason) |why| {
        try w.writeAll(",\"por_active\":false,\"por_fallback\":");
        try write_json_string(w, why);
    }
    if (res.symbolic_active) {
        try w.print(
            ",\"symbolic_active\":true,\"symbolic_proved\":{s},\"symbolic_k\":{d}",
            .{ if (res.symbolic_proved) "true" else "false", res.symbolic_k },
        );
    }
    if (res.auto_sym_active) {
        try w.print(
            ",\"auto_sym_active\":true,\"auto_sym_blocks\":{d},\"auto_sym_elems\":{d}",
            .{ res.auto_sym_blocks, res.auto_sym_elems },
        );
    } else if (res.auto_sym_fallback_reason) |why| {
        try w.writeAll(",\"auto_sym_active\":false,\"auto_sym_fallback\":");
        try write_json_string(w, why);
    }
    try tiger_tla.error_codes.write_check_json_fields(w, res);
    if (include_perf) try write_json_perf(w, res, elapsed_ms);
    try w.writeAll("}\n");
}

fn write_json_perf(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
    elapsed_ms: u64,
) std.Io.Writer.Error!void {
    assert(res.distinct <= res.generated or res.generated == 0);
    const p = res.perf;
    const eff_ms: u64 = if (elapsed_ms > 0) elapsed_ms else res.elapsed_ms;
    const non_init_gen = res.generated -| res.init_generated;
    const fanout: f64 = if (res.distinct > 0)
        @as(f64, @floatFromInt(non_init_gen)) / @as(f64, @floatFromInt(res.distinct))
    else
        0.0;
    const subtier: types.SubTier = if (p.subtier != .unknown)
        p.subtier
    else if (res.symbolic_active) .symbolic else if (res.simulated) .simulate else .unknown;
    const is_gpu = subtier == .gpu_metal_dense or subtier == .gpu_metal_hash or
        subtier == .gpu_sim;
    const tier: []const u8 = if (is_gpu)
        "gpu"
    else if (res.used_jit)
        "jit"
    else if (res.used_bitpack)
        "bitpack"
    else if (res.symbolic_active)
        "symbolic"
    else if (res.simulated)
        "simulate"
    else
        "general";
    assert(tier.len > 0);
    try w.print(
        ",\"perf\":{{\"build_mode\":\"{s}\",\"target\":\"{s}-{s}\"," ++
            "\"tier\":\"{s}\",\"subtier\":\"{s}\",\"elapsed_ms\":{d}," ++
            "\"candidate_fanout\":{d:.2},\"jit_decline\":",
        .{
            @tagName(builtin.mode),          @tagName(builtin.target.cpu.arch),
            @tagName(builtin.target.os.tag), tier,
            subtier.label(),                 eff_ms,
            fanout,
        },
    );
    if (res.jit_decline_reason) |why| try write_json_string(w, why) else try w.writeAll("null");
    const b_view: []const u8 = if (p.ir_view_compiled) "true" else "false";
    const b_jit: []const u8 = if (p.packed_jit_active) "true" else "false";
    const b_par: []const u8 = if (p.parallel_safe) "true" else "false";
    try w.print(
        ",\"ir_actions_compiled\":{d},\"ir_actions_total\":{d}," ++
            "\"ir_guards_compiled\":{d},\"ir_preds_compiled\":{d}," ++
            "\"ir_preds_total\":{d},\"ir_view_compiled\":{s}," ++
            "\"packed_jit_active\":{s},\"parallel_safe\":{s}," ++
            "\"direct_sym_mode\":\"{s}\",\"eval_fallbacks\":{d}," ++
            "\"vm_interp_steps\":{d},\"table_grows\":{d}," ++
            "\"peak_table_bytes\":{d},\"metal_compile_ms\":{d}," ++
            "\"metal_exec_ms\":{d},\"metal_cache_status\":{d}}}",
        .{
            p.ir_actions_compiled, p.ir_actions_total, p.ir_guards_compiled,
            p.ir_preds_compiled,   p.ir_preds_total,   b_view,
            b_jit,                 b_par,              p.direct_sym_mode.label(),
            p.eval_fallbacks,      p.vm_interp_steps,  p.table_grows,
            p.peak_table_bytes,    p.metal_compile_ms, p.metal_exec_ms,
            p.metal_cache_status,
        },
    );
}

// ---- driver ----

pub const RunEnv = struct {
    io: std.Io,
    cpu_count: u32,
    prog_name: []const u8,
    skip_teardown: bool = false,
    env_library_dirs: []const []const u8 = &.{},
    env_path: ?[]const u8 = null,
    /// `HOME`, `XDG_CACHE_HOME`, `CC`, and `TMPDIR` for `--aot` (cache directory and C compiler).
    env_home: ?[]const u8 = null,
    env_xdg_cache: ?[]const u8 = null,
    env_cc: ?[]const u8 = null,
    env_tmpdir: ?[]const u8 = null,
    /// Time zone for printed timestamps. TLC prints local time; tests keep UTC.
    zone: *const localtime.Zone = &localtime.Zone.utc,
};

fn now_timestamp(env: RunEnv, buf: *[19]u8) []const u8 {
    const secs = std.Io.Timestamp.now(env.io, .real).toSeconds();
    assert(secs >= 0);
    assert(secs < 1 << 40);
    const local = secs + env.zone.offset(secs);
    assert(local >= 0);
    return format_timestamp(buf, @intCast(local));
}

fn elapsed_since(io: std.Io, start: std.Io.Timestamp) u64 {
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms < 1 << 50);
    assert(start.nanoseconds >= 0);
    return @intCast(@max(ms, 0));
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

fn collect_active_modes(opts: *const CliOptions, out: *[12][]const u8) usize {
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

fn run_dump_gpu_cli(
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

fn check_gpu_assumptions(
    gpa: std.mem.Allocator,
    model_env: *tiger_tla.eval.ModelEnv,
) error{OutOfMemory}!?types.CheckResult {
    assert(model_env.frozen);
    assert(model_env.frames.items.len == 0);
    const got = model_env.check_assumptions() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .status = .assumption,
            .message = try std.fmt.allocPrint(
                gpa,
                "Evaluating the assumptions failed.\n{s}",
                .{model_env.error_text()},
            ),
        };
    };
    const fa = got orelse return null;
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(gpa);
    model_env.loc_text(fa.node, &at) catch return error.OutOfMemory;
    if (!fa.errored) {
        return .{
            .status = .assumption,
            .message = try std.fmt.allocPrint(gpa, "Assumption {s} is false.", .{at.items}),
        };
    }
    const status: types.CheckStatus = if (model_env.ctx.assert_failed)
        .assertion
    else
        .assumption;
    return .{
        .status = status,
        .message = try std.fmt.allocPrint(
            gpa,
            "Evaluating assumption {s} failed.\n{s}",
            .{ at.items, model_env.error_text() },
        ),
    };
}

fn gpu_fallback_opts(opts: *const CliOptions, cpu_count: u32) CliOptions {
    assert(opts.workers >= 1);
    assert(cpu_count >= 1);
    var out = opts.*;
    if (!opts.workers_explicit and opts.gpu and !opts.gpu_sim) {
        out.workers = @min(cpu_count, workers_max);
        out.auto_workers = true;
    }
    assert(out.workers >= 1 and out.workers <= workers_max);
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
    try rep.begin(2186, Reporter.cls_none);
    try rep.w.writeAll("Finished in ");
    try write_duration(rep.w, elapsed_since(env.io, start), opts.tool);
    try rep.w.print(" at ({s})", .{ts});
    try rep.end(2186);
    return result.exit_code();
}

fn run_gpu_cli(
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
    if (try check_gpu_assumptions(gpa, &loaded.env)) |af_in| {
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
            if (!opts.gpu_sim) {
                if (!opts.json and !opts.terse) {
                    try w.print("GPU (--gpu): falling back to CPU ({s}).\n", .{diag.reason});
                }
                return run_gpu_cpu_fallback(gpa, env, opts, paths, library_dirs, runner, w);
            }
            try w.print("Error: --gpu-sim lowering declined: {s}\n", .{diag.reason});
            return types.CheckStatus.runtime_error.exit_code();
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer if (!env.skip_teardown) prog.deinit(gpa);
    return execute_gpu_prog(gpa, env, opts, paths, library_dirs, &prog, runner, w);
}

fn execute_gpu_prog(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    paths: *const SpecPaths,
    library_dirs: []const []const u8,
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
    var result = try gpu_res.to_check_result(gpa);
    defer if (!env.skip_teardown) result.deinit(gpa);
    return emit_gpu_check_result(env, opts, start, &result, w);
}

fn merge_library_dirs(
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

fn run_prove_cli(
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
    if (!opts.json) {
        try write_header(rep, opts.workers, env.cpu_count);
        const started = now_timestamp(env, &ts_buf);
        try rep.msg(2185, Reporter.cls_none, "Starting... ({s})", .{started});
        try w.flush();
    }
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
    try rep.begin(2186, Reporter.cls_none);
    try rep.w.writeAll("Finished in ");
    try write_duration(rep.w, elapsed_since(env.io, start), opts.tool);
    try rep.w.print(" at ({s})", .{ts});
    try rep.end(2186);
    return prove_exit_code(res.triage);
}

fn run_export_btor2_cli(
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

const ic3_fallback_fmt = "IC3 (--symbolic=ic3): {s}; using the explicit engine.\n";

fn run_ic3_cli(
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
    if (!opts.json) {
        try write_header(rep, opts.workers, env.cpu_count);
        const started = now_timestamp(env, &ts_buf);
        try rep.msg(2185, Reporter.cls_none, "Starting... ({s})", .{started});
        try w.flush();
    }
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

fn run_portfolio_cli(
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
    if (!opts.json) {
        try write_header(rep, opts.workers, env.cpu_count);
        const started = now_timestamp(env, &ts_buf);
        try rep.msg(2185, Reporter.cls_none, "Starting... ({s})", .{started});
        try w.flush();
    }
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
    try rep.begin(2186, Reporter.cls_none);
    try rep.w.writeAll("Finished in ");
    try write_duration(rep.w, elapsed_since(env.io, start), opts.tool);
    try rep.w.print(" at ({s})", .{ts});
    try rep.end(2186);
    return result.exit_code();
}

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

fn run_trace_cli(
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

fn run_pcal_cli(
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

fn write_file_path(io: std.Io, path: []const u8, data: []const u8) !void {
    assert(path.len > 0);
    assert(data.len <= tiger_tla.lexer.source_size_max);
    const dir_path = std.fs.path.dirname(path) orelse ".";
    const base = std.fs.path.basename(path);
    if (base.len == 0) return error.BadPathName;
    var dir = if (std.fs.path.isAbsolute(dir_path))
        try std.Io.Dir.openDirAbsolute(io, dir_path, .{})
    else
        try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    try dir.writeFile(io, .{ .sub_path = base, .data = data });
}

fn run_lsp_cli(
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

fn read_file_path(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(path.len <= std.fs.max_path_bytes);
    const limit: std.Io.Limit = .limited(tiger_tla.lexer.source_size_max);
    if (std.fs.path.isAbsolute(path)) {
        const dir_path = std.fs.path.dirname(path) orelse "/";
        const base = std.fs.path.basename(path);
        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
        defer dir.close(io);
        return dir.readFileAlloc(io, base, gpa, limit);
    }
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, limit);
}

const fix_usage =
    \\Usage: ttla fix [--write] [--unicode-only] [--auto-cfg] [-json] SPEC[.tla]
    \\
    \\Normalize RFC-5 Unicode TLA+ operators and detect/repair common LLM syntax issues.
    \\
;

fn run_fix_cli(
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

fn parse_trace_format(raw: []const u8) ParseError!tiger_tla.itf.TraceFormat {
    assert(raw.len < std.math.maxInt(u32));
    if (std.mem.eql(u8, raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "ndjson")) return .ndjson;
    if (std.mem.eql(u8, raw, "itf")) return .itf;
    assert(!std.mem.eql(u8, raw, "itf"));
    return error.BadTraceFormat;
}

const PreparedTrace = struct { data: []const u8, owned: bool };

fn prepare_trace_input(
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

fn run_typecheck_cli(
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
    assert(arg.len > 0 and arg[0] == '-');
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

fn run_debug_cli(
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

fn run_conform_cli(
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
    assert(spec_arg != null and trace_arg != null);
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

fn write_conform_output(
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

fn run_check(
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
    if (!opts.json) {
        try write_header(rep, opts.workers, env.cpu_count);
        const started = now_timestamp(env, &ts_buf);
        try rep.msg(2185, Reporter.cls_none, "Starting... ({s})", .{started});
        try w.flush();
    }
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
    var aot: AotRunner = undefined;
    const engine = try aot_wrap(gpa, env, opts, runner, &aot);
    defer if (!env.skip_teardown) aot.deinit(gpa);
    try execute_check_request(gpa, env, opts, &request, engine, &result);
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
    try rep.begin(2186, Reporter.cls_none);
    try rep.w.writeAll("Finished in ");
    try write_duration(rep.w, elapsed_ms, opts.tool);
    try rep.w.print(" at ({s})", .{ts});
    try rep.end(2186);
    if (opts.perf_report) try write_perf_report(w, opts.*, env, &result, elapsed_ms);
    return result.exit_code();
}

fn write_url_encoded(w: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    assert(text.len < 65536);
    assert(text.len > 0 or text.len == 0);
    for (text) |c| {
        const safe = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or c == '-' or c == '_' or c == '.' or c == '~';
        if (safe) {
            try w.writeByte(c);
        } else if (c == ' ') {
            try w.writeByte('+');
        } else {
            try w.print("%{X:0>2}", .{c});
        }
    }
}

/// Prints a sanitized, zero-network local performance summary + pre-filled GitHub issue URL.
/// Never includes spec source, filenames, variable names, or user identifiers.
fn write_perf_report(
    w: *std.Io.Writer,
    opts: CliOptions,
    env: RunEnv,
    res: *const types.CheckResult,
    elapsed_ms: u64,
) std.Io.Writer.Error!void {
    assert(env.cpu_count >= 1);
    assert(res.distinct <= res.generated or res.generated == 0);
    const tier: []const u8 = if (res.used_jit)
        "jit"
    else if (res.used_bitpack)
        "bitpack"
    else
        "general";
    var sps_buf: [32]u8 = undefined;
    const sps_text: []const u8 = if (elapsed_ms > 0)
        std.fmt.bufPrint(&sps_buf, "{d}", .{(res.generated * 1000) / elapsed_ms}) catch "0"
    else
        "n/a (<1ms)";
    const jit_fb = res.jit_decline_reason orelse "none";
    const por_fb = res.por_fallback_reason orelse "none";
    const sym_fb = res.auto_sym_fallback_reason orelse "none";
    const arch = @tagName(builtin.target.cpu.arch);
    const os = @tagName(builtin.target.os.tag);
    const opt = @tagName(builtin.mode);
    var body_buf: [1024]u8 = undefined;
    var bw = std.Io.Writer.fixed(&body_buf);
    bw.print(
        "version: ttla {s} ({s}-{s}, {s})\n" ++
            "engine: tier={s} workers={d}/{d} status={s}\n" ++
            "throughput: generated={d} distinct={d} depth={d} " ++
            "elapsed_ms={d} states_per_sec={s}\n" ++
            "outdegree: min={d} avg={d} p95={d} max={d}\n" ++
            "fallbacks: jit={s} por={s} auto_sym={s}\n" ++
            "\n(0 telemetry; paste minimal reproducer below if shareable)\n",
        .{
            version,           arch,              os,                opt,
            tier,              opts.workers,      env.cpu_count,     res.status.label(),
            res.generated,     res.distinct,      res.depth,         elapsed_ms,
            sps_text,          res.outdegree.min, res.outdegree.avg, res.outdegree.p95,
            res.outdegree.max, jit_fb,            por_fb,            sym_fb,
        },
    ) catch {};
    const body = bw.buffered();
    assert(body.len > 0);
    try w.writeAll(
        "\n--- tiger-tla perf report (local only; 0 network calls, 0 spec source) ---\n",
    );
    try w.writeAll(body);
    try w.writeAll(
        "issue_url: https://github.com/voiys/tiger-tla/issues/new?labels=performance&title=",
    );
    try write_url_encoded(w, "perf: bottleneck report");
    try w.writeAll("&body=");
    try write_url_encoded(w, body);
    try w.writeByte('\n');
}

/// `--aot`: tries the AOT-compiled tier first and falls back to `inner` (the default engine)
/// with a one-line stderr note whenever the AOT tier declines.
const AotRunner = struct {
    inner: EngineRunner,
    cfg: tiger_tla.aot.Config,
    owned_dir: ?[]u8 = null,

    fn deinit(self: *AotRunner, gpa: std.mem.Allocator) void {
        assert(self.owned_dir == null or self.owned_dir.?.len > 0);
        if (self.owned_dir) |d| gpa.free(d);
        self.owned_dir = null;
    }

    fn runner(self: *AotRunner) EngineRunner {
        assert(self.cfg.cache_dir.len > 0);
        assert(self.cfg.ttla_version.len > 0);
        return .{ .ctx = self, .run_fn = run };
    }

    fn run(
        ctx: ?*anyopaque,
        gpa: std.mem.Allocator,
        request: *const EngineRequest,
        out: *types.CheckResult,
    ) EngineError!void {
        const self: *AotRunner = @ptrCast(@alignCast(ctx.?));
        assert(request.spec_path.len > 0);
        assert(self.cfg.cache_dir.len > 0);
        const outcome = try tiger_tla.aot.check_file(
            gpa,
            request.io,
            request.spec_path,
            request.config_path,
            request.options,
            self.cfg,
        );
        switch (outcome) {
            .checked => |r| {
                out.* = r;
                return;
            },
            .declined => |why| aot_note(why),
        }
        return self.inner.run(gpa, request, out);
    }
};

fn aot_note(why: []const u8) void {
    assert(why.len > 0);
    assert(why.len < 4096);
    if (builtin.is_test) return;
    std.debug.print("ttla --aot: {s}; using the default engine.\n", .{why});
}

/// The engine for a check: `runner` itself, or the AOT runner wrapped around it (`--aot`).
fn aot_wrap(
    gpa: std.mem.Allocator,
    env: RunEnv,
    opts: *const CliOptions,
    runner: EngineRunner,
    aot: *AotRunner,
) !EngineRunner {
    assert(opts.workers >= 1);
    assert(env.cpu_count >= 1);
    aot.* = .{ .inner = runner, .cfg = .{ .cache_dir = "" } };
    if (!opts.aot) return runner;
    if (opts.unicode or opts.auto_cfg) {
        aot_note("--unicode/--auto-cfg check in-memory buffers");
        return runner;
    }
    const dir: []const u8 = opts.aot_cache_dir orelse blk: {
        aot.owned_dir = try tiger_tla.aot.default_cache_dir(gpa, env.env_xdg_cache, env.env_home);
        break :blk aot.owned_dir orelse {
            aot_note("no cache directory (set HOME, XDG_CACHE_HOME, or --aot-cache-dir)");
            return runner;
        };
    };
    aot.cfg = .{
        .cache_dir = dir,
        .read_cache = !opts.no_aot_cache,
        .path_env = env.env_path,
        .cc_env = env.env_cc,
        .tmpdir_env = env.env_tmpdir,
        .ttla_version = version,
    };
    return aot.runner();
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

const stack_argv_cap: usize = 256;

fn fast_info_text(argv: []const []const u8) ?[]const u8 {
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

fn collect_argv(
    args: std.process.Args,
    stack_buf: *[stack_argv_cap][]const u8,
    arena: *std.heap.ArenaAllocator,
) !struct { prog_name: []const u8, argv: []const []const u8 } {
    assert(stack_buf.len == stack_argv_cap);
    if (comptime builtin.target.os.tag != .windows and builtin.target.os.tag != .wasi) {
        var it = args.iterate();
        const prog_name: []const u8 = it.next() orelse "ttla";
        var count: usize = 0;
        var overflow = false;
        while (it.next()) |arg| {
            if (count < stack_argv_cap) {
                stack_buf[count] = arg;
                count += 1;
            } else {
                overflow = true;
                break;
            }
        }
        if (!overflow) {
            assert(count <= stack_argv_cap);
            return .{ .prog_name = prog_name, .argv = stack_buf[0..count] };
        }
    }
    const all = try args.toSlice(arena.allocator());
    assert(all.len >= 1);
    const argv = try arena.allocator().alloc([]const u8, all.len - 1);
    for (all[1..], argv) |a, *dst| dst.* = a;
    return .{ .prog_name = all[0], .argv = argv };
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

fn needs_cpu_count(argv: []const []const u8) bool {
    assert(argv.len < std.math.maxInt(u32));
    if (argv.len == 0) return false;
    assert(argv[0].len < std.math.maxInt(u32));
    return !std.mem.eql(u8, argv[0], "pcal") and
        !std.mem.eql(u8, argv[0], "conform") and
        !std.mem.eql(u8, argv[0], "typecheck") and
        !std.mem.eql(u8, argv[0], "lsp") and
        !std.mem.eql(u8, argv[0], "debug");
}

fn collect_env_libraries(
    arena: std.mem.Allocator,
    environ: std.process.Environ,
) ![]const []const u8 {
    assert(library_dirs_cap == 16);
    const raw = environ.getAlloc(arena, "TLA_LIBRARY") catch |err| switch (err) {
        error.EnvironmentVariableMissing => return &.{},
        else => return err,
    };
    if (raw.len == 0) return &.{};
    const sep: u8 = if (comptime builtin.target.os.tag == .windows) ';' else ':';
    var list: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, raw, sep);
    while (it.next()) |item| {
        if (item.len > 0) try list.append(arena, item);
    }
    return list.items;
}

fn load_zone(
    io: std.Io,
    arena: std.mem.Allocator,
    environ: std.process.Environ,
) !localtime.Zone {
    const tz: ?[]const u8 = environ.getAlloc(arena, "TZ") catch |err| switch (err) {
        error.EnvironmentVariableMissing => null,
        else => return err,
    };
    const zone = localtime.load(io, arena, tz);
    assert(!(zone.windows and zone.tzif != null));
    assert(zone.windows == (builtin.target.os.tag == .windows));
    return zone;
}

pub fn main(init: std.process.Init.Minimal) !void {
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    var stack_buf: [stack_argv_cap][]const u8 = undefined;
    const collected = try collect_argv(init.args, &stack_buf, &arena_state);
    assert(collected.prog_name.len > 0);

    var buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buf);
    if (fast_info_text(collected.argv)) |text| {
        try stdout.interface.writeAll(text);
        try stdout.interface.flush();
        std.process.exit(0);
    }
    const env_libs = try collect_env_libraries(arena_state.allocator(), init.environ);
    const env_path = init.environ.getAlloc(arena_state.allocator(), "PATH") catch null;
    const env_home = init.environ.getAlloc(arena_state.allocator(), "HOME") catch null;
    const env_xdg = init.environ.getAlloc(arena_state.allocator(), "XDG_CACHE_HOME") catch null;
    const env_cc = init.environ.getAlloc(arena_state.allocator(), "CC") catch null;
    const env_tmpdir = init.environ.getAlloc(arena_state.allocator(), "TMPDIR") catch null;
    const zone = try load_zone(io, arena_state.allocator(), init.environ);
    const cpu_count: u32 = if (needs_cpu_count(collected.argv))
        @intCast(@max(try std.Thread.getCpuCount(), 1))
    else
        1;
    assert(cpu_count >= 1);
    const env: RunEnv = .{
        .io = io,
        .cpu_count = cpu_count,
        .prog_name = collected.prog_name,
        .skip_teardown = true,
        .env_library_dirs = env_libs,
        .env_path = env_path,
        .env_home = env_home,
        .env_xdg_cache = env_xdg,
        .env_cc = env_cc,
        .env_tmpdir = env_tmpdir,
        .zone = &zone,
    };
    const gpa = std.heap.smp_allocator;
    const code = try run_cli(gpa, env, collected.argv, pipeline_runner, &stdout.interface);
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
    const opts = try parse_command_line("ttla", argv, 8, &diag);
    assert(opts.workers >= 1);
    assert(diag.arg.len == 0);
    return opts;
}

fn parse_fails(argv: []const []const u8, expected: ParseError) !Diagnostic {
    var diag: Diagnostic = .{};
    try testing.expectError(expected, parse_command_line("ttla", argv, 8, &diag));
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
    const por_opts = try parse_ok(&.{ "--por", "--exact-keys", "Spec" });
    try testing.expect(por_opts.por);
    try testing.expect(por_opts.exact_keys);
    try testing.expect(por_opts.check_options().por);
    try testing.expect(por_opts.check_options().exact_keys);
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
    _ = try parse_fails(&.{ "-notAFlag", "S" }, error.UnknownOption);
    const sim = try parse_ok(&.{
        "-simulate", "num=5,stats=basic", "-depth", "20", "-seed", "-7", "-aril", "3",
        "-dump",     "dot",               "g.dot",  "S",
    });
    try testing.expect(sim.simulate);
    try testing.expectEqual(@as(u64, 5), sim.sim_num);
    try testing.expect(sim.sim_stats);
    try testing.expectEqual(@as(u32, 20), sim.sim_depth);
    try testing.expectEqual(@as(u64, @bitCast(@as(i64, -7))), sim.sim_seed);
    try testing.expectEqual(@as(u64, 3), sim.sim_aril);
    try testing.expect(sim.dump_dot);
    try testing.expectEqualStrings("g.dot", sim.dump_path.?);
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
    try testing.expect(has(c, "2500 states generated, 7 distinct states found, " ++
        "0 states left on queue.\n"));
    try testing.expect(std.mem.endsWith(
        u8,
        c,
        "The depth of the complete state graph search is 4.\n",
    ));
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
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try testing.expectEqualStrings("property", obj.get("status").?.string);
    try testing.expectEqualStrings("Live", obj.get("name").?.string);
    try testing.expectEqualStrings("a \"b\"\n", obj.get("message").?.string);
    try testing.expectEqual(@as(i64, 10), obj.get("generated").?.integer);
    try testing.expectEqual(@as(i64, 9), obj.get("distinct").?.integer);
    try testing.expectEqual(@as(i64, 1), obj.get("loop_to").?.integer);
    try testing.expectEqual(@as(i64, 1), obj.get("loopTo").?.integer);
    try testing.expectEqualStrings("E5004", obj.get("error_code").?.string);
    try testing.expect(obj.get("hints").?.array.items.len >= 1);
}

test {
    _ = localtime;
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
    const env: RunEnv = .{ .io = io, .cpu_count = 4, .prog_name = "ttla" };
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

test "CLI validation: rejects -depth 0, conform -limit 0, handles stats=none and sim summary" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const env = test_env(io_threaded.io());
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    var diag: Diagnostic = .{};
    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "-simulate", "-depth", "0", "S" }, 1, &diag),
    );
    const none_opts = try parse_args(&.{ "-simulate", "stats=none", "S" }, 1, &diag);
    try testing.expect(!none_opts.sim_stats);

    const bad_lim = try run_cli(
        gpa,
        env,
        &.{ "conform", "-limit", "0", "S", "T" },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(exit_usage, bad_lim);
    try testing.expect(has(aw.written(), "Error: -limit"));

    aw.clearRetainingCapacity();
    const sim_res: types.CheckResult = .{
        .status = .ok,
        .generated = 42,
        .depth = 7,
        .simulated = true,
        .sim_traces = 5,
        .sim_avg_depth = 6,
        .sim_seed = 9,
    };
    const rep: Reporter = .{ .w = &aw.writer, .tool = false };
    try write_report(rep, &sim_res, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "traces: 5, max depth: 7, avg depth: 6, seed: 9"));
}

test "CLI issue #1: -fp option and summary lines on eval/assumption/config errors" {
    const gpa = testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    var diag: Diagnostic = .{};
    const fp_opts = try parse_args(&.{ "-fp", "1", "S" }, 1, &diag);
    try testing.expectEqual(@as(u8, 1), fp_opts.fp_index);
    try testing.expectEqual(@as(u8, 1), fp_opts.check_options().fp_index);
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fp", "131", "S" }, 1, &diag));

    const rep: Reporter = .{ .w = &aw.writer, .tool = false };
    const zero_eval: types.CheckResult = .{
        .status = .runtime_error,
        .eval_code = types.eval_code_spec,
        .message = "Init eval failed.",
    };
    try write_report(rep, &zero_eval, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "0 states generated, 0 distinct states found"));

    aw.clearRetainingCapacity();
    const post_fail: types.CheckResult = .{
        .status = .assumption,
        .generated = 4,
        .distinct = 3,
        .depth = 3,
        .message = "PostCondition failed.",
    };
    try write_report(rep, &post_fail, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "4 states generated, 3 distinct states found"));

    aw.clearRetainingCapacity();
    const cfg_live: types.CheckResult = .{
        .status = .config_error,
        .generated = 1,
        .distinct = 1,
        .queue = 1,
        .depth = 1,
        .message = "Liveness init error.",
    };
    try write_report(rep, &cfg_live, "2026-01-01 00:00:00");
    try testing.expect(has(aw.written(), "1 states generated, 1 distinct states found"));
}

test "CLI issue #3: -fpmem and --fp-mem parse MiB integers, TLC fractions, and reject bad input" {
    var diag: Diagnostic = .{};
    const mib = try parse_args(&.{ "-fpmem", "32", "-store", "/tmp/s", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 32), mib.fp_mem_mib);
    try testing.expectEqual(@as(u32, 32), mib.check_options().fp_mem_mib);

    const alias = try parse_args(&.{ "--fp-mem", "128", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 128), alias.fp_mem_mib);
    try testing.expectEqual(@as(u32, 128), alias.check_options().fp_mem_mib);

    const frac_q = try parse_args(&.{ "-fpmem", "0.25", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 1024), frac_q.fp_mem_mib);
    const frac_h = try parse_args(&.{ "-fpmem", "0.5", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 2048), frac_h.fp_mem_mib);
    const frac_tiny = try parse_args(&.{ "-fpmem", "0.0001", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 1), frac_tiny.fp_mem_mib);

    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "0", "S" }, 4, &diag));
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "-4", "S" }, 4, &diag));
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "nan", "S" }, 4, &diag));
    try testing.expectError(error.BadNumber, parse_args(&.{ "-fpmem", "abc", "S" }, 4, &diag));
    try testing.expectError(error.MissingValue, parse_args(&.{ "S", "-fpmem" }, 4, &diag));
}

test "CLI issue #5: --symbolic and --symbolic-depth parsing, text report, and JSON output" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};

    const def_opts = try parse_args(&.{ "--symbolic", "S" }, 4, &diag);
    try testing.expect(def_opts.symbolic);
    try testing.expectEqual(@as(u32, 32), def_opts.symbolic_depth);
    try testing.expect(def_opts.check_options().symbolic);
    try testing.expectEqual(@as(u32, 32), def_opts.check_options().symbolic_depth);

    const alias_opts = try parse_args(&.{ "-symbolic", "-symbolic-depth", "12", "S" }, 4, &diag);
    try testing.expect(alias_opts.symbolic);
    try testing.expectEqual(@as(u32, 12), alias_opts.symbolic_depth);

    const zero_depth = try parse_args(&.{ "--symbolic", "--symbolic-depth", "0", "S" }, 4, &diag);
    try testing.expectEqual(@as(u32, 0), zero_depth.symbolic_depth);

    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "--symbolic-depth", "-1", "S" }, 4, &diag),
    );
    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "--symbolic-depth", "abc", "S" }, 4, &diag),
    );
    try testing.expectError(
        error.MissingValue,
        parse_args(&.{ "S", "--symbolic-depth" }, 4, &diag),
    );

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rep: Reporter = .{ .w = &aw.writer, .tool = false };

    const proved: types.CheckResult = .{
        .status = .ok,
        .symbolic_active = true,
        .symbolic_proved = true,
        .symbolic_k = 2,
    };
    try write_symbolic_notice(rep, &proved);
    try testing.expect(has(aw.written(), "Proved safe for all depths via k-induction (k=2)."));

    aw.clearRetainingCapacity();
    try write_json(&aw.writer, &proved);
    try testing.expect(has(aw.written(), "\"symbolic_active\":true"));
    try testing.expect(has(aw.written(), "\"symbolic_proved\":true"));
    try testing.expect(has(aw.written(), "\"symbolic_k\":2"));

    aw.clearRetainingCapacity();
    const bounded: types.CheckResult = .{
        .status = .ok,
        .symbolic_active = true,
        .symbolic_proved = false,
        .symbolic_k = 4,
    };
    try write_symbolic_notice(rep, &bounded);
    try testing.expect(has(aw.written(), "Proved bounded-safe up to k=4; unbounded proof open."));

    aw.clearRetainingCapacity();
    const cex: types.CheckResult = .{
        .status = .invariant,
        .symbolic_active = true,
        .symbolic_proved = false,
        .symbolic_k = 3,
    };
    try write_symbolic_notice(rep, &cex);
    try testing.expect(has(aw.written(), "counterexample found and verified via BMC at k=3."));
}

test "CLI parses --auto-symmetry and formats notice and JSON" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};
    const opts = try parse_args(&.{ "--auto-symmetry", "Spec.tla" }, 4, &diag);
    try testing.expect(opts.auto_symmetry);
    try testing.expect(opts.check_options().auto_symmetry);
    const alias_opts = try parse_args(&.{ "-auto-symmetry", "Spec.tla" }, 4, &diag);
    try testing.expect(alias_opts.auto_symmetry);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rep: Reporter = .{ .w = &aw.writer, .tool = false };
    const active: types.CheckResult = .{
        .status = .ok,
        .auto_sym_active = true,
        .auto_sym_blocks = 1,
        .auto_sym_elems = 7,
    };
    try write_auto_sym_notice(rep, &active);
    try testing.expect(has(aw.written(), "active (1 block(s), 7 model values)."));
    aw.clearRetainingCapacity();
    try write_json(&aw.writer, &active);
    try testing.expect(has(aw.written(), "\"auto_sym_active\":true"));
    try testing.expect(has(aw.written(), "\"auto_sym_elems\":7"));
}

test "fast_info_text matches run_cli for version and help and RunEnv defaults skip_teardown false" {
    try testing.expectEqualStrings(
        "ttla " ++ version ++ " (tiger-tla)\n",
        fast_info_text(&.{"--version"}).?,
    );
    try testing.expectEqualStrings(
        "ttla " ++ version ++ " (tiger-tla)\n",
        fast_info_text(&.{"-version"}).?,
    );
    var diag: Diagnostic = .{};
    const ttla_java = try parse_command_line(
        "ttla-java",
        &.{ "-cp", "tla2tools.jar", "tlc2.TLC", "S.tla" },
        4,
        &diag,
    );
    try testing.expect(ttla_java.java_shim);
    try testing.expectEqualStrings("S.tla", ttla_java.spec.?);
    const legacy_java = try parse_command_line(
        "tiger-tla-java",
        &.{ "-cp", "tla2tools.jar", "tlc2.TLC", "S.tla" },
        4,
        &diag,
    );
    try testing.expect(legacy_java.java_shim);
    try testing.expectEqualStrings("S.tla", legacy_java.spec.?);
    try testing.expectEqualStrings(usage, fast_info_text(&.{"--help"}).?);
    try testing.expectEqualStrings(usage, fast_info_text(&.{"-help"}).?);
    try testing.expectEqualStrings(usage, fast_info_text(&.{"-h"}).?);
    try testing.expect(fast_info_text(&.{}) == null);
    try testing.expect(fast_info_text(&.{ "-workers", "1", "Spec.tla" }) == null);
    try testing.expect(!needs_cpu_count(&.{"pcal"}));
    try testing.expect(!needs_cpu_count(&.{"conform"}));
    try testing.expect(needs_cpu_count(&.{"Spec.tla"}));
    const env = test_env(testing.io);
    try testing.expect(!env.skip_teardown);
    const defaults: types.CheckOptions = .{};
    try testing.expect(!defaults.skip_teardown);
}

test "CLI v0.4.0 flags: -DTLA-Library, --prove, --trace, and --cache" {
    const gpa = testing.allocator;
    var diag: Diagnostic = .{};
    const lib_list = if (comptime builtin.target.os.tag == .windows)
        "-DTLA-Library=a;b"
    else
        "-DTLA-Library=a:b";
    const java_opts = try parse_command_line(
        "java",
        &.{ lib_list, "tlc2.TLC", "-DTLA-Library=c", "S.tla" },
        4,
        &diag,
    );
    try testing.expectEqual(@as(usize, 3), java_opts.library_dirs().len);
    try testing.expectEqualStrings("c", java_opts.library_dirs()[0]);
    try testing.expectEqualStrings("a", java_opts.library_dirs()[1]);
    try testing.expectEqualStrings("b", java_opts.library_dirs()[2]);

    const prove_opts = try parse_ok(&.{ "--prove", "--triage-depth", "12", "S.tla" });
    try testing.expect(prove_opts.prove);
    try testing.expectEqual(@as(u32, 12), prove_opts.triage_depth);
    try testing.expectError(
        error.BadNumber,
        parse_args(&.{ "--triage-depth", "9999", "S" }, 4, &diag),
    );

    const tr_opts = try parse_ok(&.{
        "--trace",
        "t.ndjson",
        "--max-hidden-steps",
        "2",
        "--require-all-actions",
        "--require-all-fields",
        "--max-stutters",
        "3",
        "S.tla",
    });
    try testing.expectEqualStrings("t.ndjson", tr_opts.trace_path.?);
    const to = tr_opts.trace_options();
    try testing.expectEqual(@as(u32, 2), to.max_hidden_steps);
    try testing.expect(to.require_all_actions);
    try testing.expect(to.require_all_fields);
    try testing.expectEqual(@as(?u32, 3), to.max_stutters);

    const c_opts = try parse_ok(&.{ "--cache-dir", "/tmp/c", "S.tla" });
    try testing.expect(c_opts.use_cache);
    try testing.expectEqualStrings("/tmp/c", c_opts.cache_dir);
    try testing.expectError(error.MissingValue, parse_args(&.{ "--cache-dir", "", "S" }, 4, &diag));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    try tmp.dir.createDirPath(io, "lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "lib/C.tla",
        .data = "---- MODULE C ----\nK == 3\n====\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "P.tla", .data =
        \\---- MODULE P ----
        \\EXTENDS Naturals, C
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < K /\ x' = x + 1
        \\Inv == x \in 0..K
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "P.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "tr.ndjson", .data = "{\"x\":0}\n{\"x\":1}\n" });

    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "P.tla" });
    defer gpa.free(spec_p);
    const lib_p = try std.fs.path.join(gpa, &.{ base, "lib" });
    defer gpa.free(lib_p);
    const tr_p = try std.fs.path.join(gpa, &.{ base, "tr.ndjson" });
    defer gpa.free(tr_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    var env = test_env(io);
    env.env_library_dirs = &.{lib_p};
    const p_argv = &.{ "--prove", "-json", spec_p };
    const p_code = try run_cli(gpa, env, p_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), p_code);
    try testing.expect(has(aw.written(), "\"proved\":true"));

    aw.clearRetainingCapacity();
    const t_argv = &.{ "--trace", tr_p, "-json", spec_p };
    const t_code = try run_cli(gpa, env, t_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), t_code);
    try testing.expect(has(aw.written(), "\"status\":\"ok\""));
}

test "wave25: -difftrace, -dumpTrace formats, and -loadTrace CLI round-trip" {
    const gpa = testing.allocator;
    const opts = try parse_ok(&.{
        "-difftrace",
        "-dumpTrace",
        "json",
        "a.json",
        "-dumpTrace",
        "tla",
        "a.tla",
        "-dumpTrace",
        "cbor",
        "a.cbor",
        "-dumpTrace",
        "dot",
        "a.dot",
        "-dumpTrace",
        "tlcaction",
        "a_act.tla",
        "-loadTrace",
        "json",
        "a.json",
        "S.tla",
    });
    try testing.expect(opts.diff_trace);
    try testing.expectEqual(@as(u8, 5), opts.dump_trace_count);
    try testing.expectEqual(types.LoadTraceFormat.json, opts.load_trace_format.?);
    _ = try parse_fails(&.{ "-dumpTrace", "xml", "x.xml", "S" }, error.BadTraceFormat);
    _ = try parse_fails(&.{ "-loadTrace", "dot", "x.dot", "S" }, error.BadTraceFormat);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "C.tla", .data =
        \\---- MODULE C ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 1
        \\Next == (x' = x + 1 /\ y' = y) \/ (x' = x + 2 /\ y' = y + 1)
        \\Inv == x < 3
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "C.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "C.tla" });
    defer gpa.free(spec_p);
    const json_p = try std.fs.path.join(gpa, &.{ base, "tr.json" });
    defer gpa.free(json_p);
    const dot_p = try std.fs.path.join(gpa, &.{ base, "tr.dot" });
    defer gpa.free(dot_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const env = test_env(io);
    const dump_argv = &.{
        "-difftrace", "-dumpTrace", "json", json_p, "-dumpTrace", "dot", dot_p, spec_p,
    };
    const c1 = try run_cli(gpa, env, dump_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 12), c1);
    const json_txt = try tmp.dir.readFileAlloc(io, "tr.json", gpa, .limited(1 << 16));
    defer gpa.free(json_txt);
    try testing.expect(has(json_txt, "\"counterexample\""));

    aw.clearRetainingCapacity();
    const load_argv = &.{ "-loadTrace", "json", json_p, spec_p };
    const c2 = try run_cli(gpa, env, load_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 12), c2);
}

test "cli: Wave 26A agent shell (skill, explain, fix, mcp --help, --unicode, --auto-cfg)" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    const env = test_env(io);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    const sk_rc = try run_cli(gpa, env, &.{"skill"}, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), sk_rc);
    try testing.expect(has(aw.written(), "ttla mcp"));

    aw.clearRetainingCapacity();
    const ex_args = &.{ "explain", "E4200", "-json" };
    const ex_rc = try run_cli(gpa, env, ex_args, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), ex_rc);
    try testing.expect(has(aw.written(), "\"undefined-symbol\""));

    aw.clearRetainingCapacity();
    const mcp_rc = try run_cli(gpa, env, &.{ "mcp", "--help" }, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), mcp_rc);
    try testing.expect(has(aw.written(), "Usage: ttla mcp"));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "Uni.tla",
        .data = "---- MODULE Uni ----\nEXTENDS Naturals\nVARIABLE x\n" ++
            "Init ≜ x = 0\nNext ≜ x < 2 ∧ x′ = x + 1\nTypeOK ≜ x ∈ 0..2\n====\n",
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const uni_p = try std.fs.path.join(gpa, &.{ base, "Uni.tla" });
    defer gpa.free(uni_p);

    aw.clearRetainingCapacity();
    const u_rc = try run_cli(
        gpa,
        env,
        &.{ "--unicode", "--auto-cfg", "-deadlock", "-json", uni_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), u_rc);
    try testing.expect(has(aw.written(), "\"status\":\"ok\""));
    try testing.expect(has(aw.written(), "\"distinct\":3"));

    aw.clearRetainingCapacity();
    const f_rc = try run_cli(
        gpa,
        env,
        &.{ "fix", "--auto-cfg", "-json", uni_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), f_rc);
    try testing.expect(has(aw.written(), "\"changed\":true"));
    try testing.expect(has(aw.written(), "\"inferred_cfg_ready\":true"));
}

test "CLI Wave 26B: mutate, quality, suite, --vacuity, and repeatable --observation" {
    const gpa = testing.allocator;
    const obs_opts = try parse_ok(&.{
        "--vacuity", "--observation", "A", "--observation", "B", "S.tla",
    });
    try testing.expect(obs_opts.vacuity);
    try testing.expectEqual(@as(usize, 2), obs_opts.observations().len);
    try testing.expectEqualStrings("A", obs_opts.observations()[0]);
    try testing.expectEqualStrings("B", obs_opts.observations()[1]);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "Q.tla", .data =
        \\---- MODULE Q ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 2 /\ x' = x + 1
        \\Reset == x = 2 /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x >= 0 => x \in 0..2
        \\AtTwo == x = 2
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "Q.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "q_suite.json", .data =
        \\{"name":"QSuite","cases":[{"name":"q","spec":"Q.tla","expect":"ok","vacuity":true}]}
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "Q.tla" });
    defer gpa.free(spec_p);
    const suite_p = try std.fs.path.join(gpa, &.{ base, "q_suite.json" });
    defer gpa.free(suite_p);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const env = test_env(io);

    const v_code = try run_cli(
        gpa,
        env,
        &.{ "--vacuity", "--observation", "AtTwo", "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), v_code);
    try testing.expect(has(aw.written(), "\"status\":\"ok\""));
    try testing.expect(has(aw.written(), "\"reached\""));

    aw.clearRetainingCapacity();
    const m_code = try run_cli(
        gpa,
        env,
        &.{ "mutate", "--max-mutants", "12", "-json", spec_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), m_code);
    try testing.expect(has(aw.written(), "\"score_pct\":"));

    aw.clearRetainingCapacity();
    const s_code = try run_cli(
        gpa,
        env,
        &.{ "suite", "-json", suite_p },
        pipeline_runner,
        &aw.writer,
    );
    try testing.expectEqual(@as(u8, 0), s_code);
    try testing.expect(has(aw.written(), "\"passed\":1"));
}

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

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "G.tla", .data =
        \\---- MODULE G ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x' = (x + 1) % 4
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "G.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "G.tla" });
    defer gpa.free(spec_p);
    const out_p = try std.fs.path.join(gpa, &.{ base, "g.metal" });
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
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{
        .sub_path = "ApaCounter.tla",
        .data =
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
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "ApaCounter.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    });

    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "ApaCounter.tla" });
    defer gpa.free(spec_p);
    const itf_p = try std.fs.path.join(gpa, &.{ base, "cex.itf.json" });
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
    try tmp.dir.writeFile(io, .{
        .sub_path = "ApaOk.cfg",
        .data = "INIT Init\nNEXT Next\n",
    });
    const ok_cfg = try std.fs.path.join(gpa, &.{ base, "ApaOk.cfg" });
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

fn aot_test_env(io: std.Io) RunEnv {
    var env = test_env(io);
    env.env_path = "/usr/local/bin:/usr/bin:/bin";
    assert(env.env_path != null);
    assert(env.cpu_count >= 1);
    return env;
}

const CliRun = struct {
    code: u8,
    text: []u8,
};

fn run_cli_capture(gpa: std.mem.Allocator, env: RunEnv, argv: []const []const u8) !CliRun {
    assert(argv.len > 0);
    assert(env.cpu_count >= 1);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const code = try run_cli(gpa, env, argv, pipeline_runner, &aw.writer);
    return .{ .code = code, .text = try aw.toOwnedSlice() };
}

/// The report without the run-dependent `Starting...` / `Finished in` timestamp lines.
fn stable_lines(gpa: std.mem.Allocator, text: []const u8) ![]u8 {
    assert(text.len < std.math.maxInt(u32));
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "Starting...")) continue;
        if (std.mem.startsWith(u8, line, "Finished in")) continue;
        if (std.mem.indexOf(u8, line, "outdegree") != null) continue;
        try out.appendSlice(gpa, line);
        try out.append(gpa, '\n');
    }
    assert(out.items.len <= text.len + 1);
    return out.toOwnedSlice(gpa);
}

/// `--aot` and the default engine agree on exit code and report (traces included).
fn expect_aot_cli_parity(env: RunEnv, spec: []const u8, cache: []const u8, code: u8) !void {
    const gpa = testing.allocator;
    assert(spec.len > 0);
    const plain = try run_cli_capture(gpa, env, &.{ "-workers", "2", spec });
    defer gpa.free(plain.text);
    const aot = try run_cli_capture(gpa, env, &.{
        "--aot", "--aot-cache-dir", cache, "-workers", "2", spec,
    });
    defer gpa.free(aot.text);
    try testing.expectEqual(code, plain.code);
    try testing.expectEqual(plain.code, aot.code);
    const a = try stable_lines(gpa, plain.text);
    defer gpa.free(a);
    const b = try stable_lines(gpa, aot.text);
    defer gpa.free(b);
    try testing.expectEqualStrings(a, b);
}

fn write_tmp_spec(io: std.Io, tmp: *testing.TmpDir, tla: []const u8, cfg: []const u8) ![]u8 {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "S.tla", .data = tla });
    try tmp.dir.writeFile(io, .{ .sub_path = "S.cfg", .data = cfg });
    return std.fs.path.join(testing.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path, "S.tla" });
}

test "run_cli --aot: deadlock (11), invariant (12), liveness (13) match the default engine" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    const env = aot_test_env(io);
    const aot_mod = tiger_tla.aot;
    const cases = [_]struct { tla: []const u8, cfg: []const u8, code: u8 }{
        .{ .tla = aot_mod.test_deadlock_tla, .cfg = aot_mod.test_deadlock_cfg, .code = 11 },
        .{ .tla = aot_mod.test_diehard_tla, .cfg = aot_mod.test_diehard_cfg, .code = 12 },
        .{ .tla = aot_mod.test_live_tla, .cfg = aot_mod.test_live_cfg, .code = 13 },
    };
    for (cases) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const spec = try write_tmp_spec(io, &tmp, c.tla, c.cfg);
        defer gpa.free(spec);
        const cache = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "aot" });
        defer gpa.free(cache);
        try expect_aot_cli_parity(env, spec, cache, c.code);
    }
}

test "run_cli --aot: Store (12) and a Tier 1 spec (Commit) match the default engine" {
    const gpa = testing.allocator;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    const env = aot_test_env(io);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cache = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "aot" });
    defer gpa.free(cache);
    const store = "examples/fast-suite/Store/Store.tla";
    const commit = "examples/fast-suite/Commit/Commit.tla";
    std.Io.Dir.cwd().access(io, store, .{}) catch return error.SkipZigTest;
    try expect_aot_cli_parity(env, store, cache, 12);
    std.Io.Dir.cwd().access(io, commit, .{}) catch return error.SkipZigTest;
    try expect_aot_cli_parity(env, commit, cache, 0);
}

test "parse_args: --aot, --aot-cache-dir, and --no-aot-cache" {
    var diag: Diagnostic = .{};
    const a = try parse_args(&.{ "--aot", "Spec" }, 4, &diag);
    try testing.expect(a.aot and !a.no_aot_cache and a.aot_cache_dir == null);
    const b = try parse_args(&.{ "--aot-cache-dir", "/c", "Spec" }, 4, &diag);
    try testing.expect(b.aot);
    try testing.expectEqualStrings("/c", b.aot_cache_dir.?);
    const c = try parse_args(&.{ "--no-aot-cache", "Spec" }, 4, &diag);
    try testing.expect(c.aot and c.no_aot_cache);
    const d = try parse_args(&.{"Spec"}, 4, &diag);
    try testing.expect(!d.aot);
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
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "AssumeBad.tla", .data =
        \\---- MODULE AssumeBad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\ASSUME FALSE
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Inv == x \in 0..2
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "AssumeBad.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "LiveBad.tla", .data =
        \\---- MODULE LiveBad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..2
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Live == <>(x = 5)
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "LiveBad.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY Live\nCHECK_DEADLOCK FALSE\n",
    });

    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const assume_p = try std.fs.path.join(gpa, &.{ base, "AssumeBad.tla" });
    defer gpa.free(assume_p);
    const live_p = try std.fs.path.join(gpa, &.{ base, "LiveBad.tla" });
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

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "FixCfg.tla", .data =
        \\---- MODULE FixCfg ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\====
    });
    // Create a directory at FixCfg.cfg so read_file_path fails with error.IsDir (not FileNotFound).
    try tmp.dir.createDirPath(io, "FixCfg.cfg");
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "FixCfg.tla" });
    defer gpa.free(spec_p);
    aw.clearRetainingCapacity();
    const fix_argv: []const []const u8 = &.{ "fix", "--write", "--auto-cfg", spec_p };
    try testing.expectError(error.IsDir, run_cli(gpa, env, fix_argv, pipeline_runner, &aw.writer));
}

test "cli --perf-json emits additive perf block without breaking plain -json" {
    const gpa = testing.allocator;
    const io = testing.io;
    const env = test_env(io);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "PerfMini.tla", .data =
        \\---- MODULE PerfMini ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 4
        \\Inv == x < 4
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "PerfMini.cfg", .data =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "PerfMini.tla" });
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
    const perf_argv: []const []const u8 = &.{
        "--perf-json", "--tier", "general", "-workers", "1", spec_p,
    };
    const rc2 = try run_cli(gpa, env, perf_argv, pipeline_runner, &aw.writer);
    try testing.expectEqual(@as(u8, 0), rc2);
    const p2 = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer p2.deinit();
    const perf = p2.value.object.get("perf").?.object;
    try testing.expectEqualStrings("general", perf.get("tier").?.string);
    try testing.expectEqualStrings(@tagName(builtin.mode), perf.get("build_mode").?.string);
    try testing.expect(perf.get("ir_actions_total").?.integer >= 1);
    try testing.expect(perf.get("peak_table_bytes").?.integer > 0);
}

test {
    _ = mcp;
    _ = skill;
}
