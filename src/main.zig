//! tiger-tla command-line driver: a drop-in replacement for TLC's command line.
//!
//! Accepts TLC's flags (plus the `java -cp tla2tools.jar tlc2.TLC ...` shim and `--tier`), prints
//! TLC-compatible text (optionally with `-tool` message framing) or a single `-json` result line,
//! and exits with TLC's exit codes. The checking pipeline is reached through `EngineRunner`, so the
//! CLI, its formatting and its exit codes are testable without a model.

const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const localtime = @import("localtime.zig");
const mcp = @import("mcp.zig");
const skill = @import("skill.zig");
pub const version = build_options.version;
const cli_env = @import("cli_env.zig");
const cli_json = @import("cli_json.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_report = @import("cli_report.zig");
const cli_run = @import("cli_run.zig");

pub const EngineError = cli_env.EngineError;
pub const EngineRequest = cli_env.EngineRequest;
pub const EngineRunner = cli_env.EngineRunner;
pub const RunEnv = cli_env.RunEnv;
pub const format_timestamp = cli_env.format_timestamp;
pub const pipeline_runner = cli_env.pipeline_runner;
pub const write_commas = cli_env.write_commas;
pub const write_duration = cli_env.write_duration;
pub const write_probability = cli_env.write_probability;
pub const write_json = cli_json.write_json;
pub const CliOptions = cli_opts.CliOptions;
pub const Diagnostic = cli_opts.Diagnostic;
pub const ParseError = cli_opts.ParseError;
pub const SpecPaths = cli_opts.SpecPaths;
pub const exit_usage = cli_opts.exit_usage;
pub const library_dirs_cap = cli_opts.library_dirs_cap;
pub const observation_cap = cli_opts.observation_cap;
pub const resolve_paths = cli_opts.resolve_paths;
pub const parse_args = cli_parse.parse_args;
pub const parse_command_line = cli_parse.parse_command_line;
pub const strip_java_shim = cli_parse.strip_java_shim;
pub const Reporter = cli_report.Reporter;
pub const write_header = cli_report.write_header;
pub const write_report = cli_report.write_report;
const fast_info_text = cli_run.fast_info_text;
const needs_cpu_count = cli_run.needs_cpu_count;
pub const run_cli = cli_run.run_cli;
pub const write_parse_error = cli_run.write_parse_error;

pub const usage =
    \\ttla (tiger-tla) - a TLA+ model checker (TLC-compatible command line)
    \\
    \\Usage: ttla [options] SPEC[.tla]
    \\       ttla mcp
    \\       ttla skill [--list | --guide <slug>] [--json]
    \\       ttla explain <CODE|EXIT|SLUG|--list> [-json]
    \\       ttla fix [--write] [--auto-cfg] [-json] SPEC[.tla]
    \\       ttla pcal [-nocfg] [-fair] [-noFair] [-stdout] FILE[.tla]
    \\       ttla conform [options] SPEC[.tla] TRACE
    \\       ttla observe [options] SPEC[.tla]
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
    \\  --dump-itf FILE|-     write counterexample trace in ADR-015 ITF JSON format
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
    \\  --trace FILE|-        validate an execution trace (NDJSON, ITF, or XState) against SPEC
    \\  --trace-format FMT    trace input format: auto (default), ndjson, itf, or xstate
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

const stack_argv_cap: usize = 256;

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
    const zone = try localtime.load(io, arena, tz);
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
    const arena = arena_state.allocator();
    const env_path: ?[]const u8 = init.environ.getAlloc(arena, "PATH") catch |err| switch (err) {
        error.EnvironmentVariableMissing => null,
        else => return err,
    };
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
        .zone = &zone,
    };
    const gpa = std.heap.smp_allocator;
    const code = try run_cli(gpa, env, collected.argv, pipeline_runner, &stdout.interface);
    try stdout.interface.flush();
    std.process.exit(code);
}

test {
    _ = localtime;
}

pub fn test_env(io: std.Io) RunEnv {
    const env: RunEnv = .{ .io = io, .cpu_count = 4, .prog_name = "ttla" };
    assert(env.cpu_count >= 1);
    assert(env.prog_name.len > 0);
    return env;
}

test {
    _ = mcp;
    _ = skill;
    _ = @import("cli_fuzztla_tests.zig");
    _ = @import("cli_test_util.zig");
    _ = @import("cli_tests_parse.zig");
    _ = @import("cli_tests_run.zig");
    _ = @import("cli_tests_modes.zig");
    _ = @import("cli_observe.zig");
}
