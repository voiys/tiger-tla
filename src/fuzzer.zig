//! Deterministic differential fuzzer for tiger-tla, in the style of TigerBeetle's VOPR.
//!
//! One case seed drives one PRNG that generates a bounded TLA+ module and its configuration from
//! one of four families: small finite-domain specs, wide specs whose packed layout needs up to 511
//! bits (past the 127 bits fasttlc packs), fairness/liveness specs, and adversarial specs with a
//! known verdict (reachable invariant violations, certain deadlocks, CONSTRAINT traps and
//! out-of-domain EXCEPT no-ops).
//!
//! Every case runs with `tier_mode = .compare_tiers` at 1 and 4 workers (general vs the native
//! packed JIT tier, `aot.try_run_jit`, must agree; a JIT decline falls back to general) and with
//! `.auto` at 1 worker (packed JIT; temporal uses general), each under a leak-checking allocator.
//! With `--tlc`, sampled cases also run on Java TLC and must match its exit code, counts, depth.
//!
//! Case `i` of a run with `--seed S` uses the case seed `S + i`, so `--seed <case seed> --iters 1`
//! replays one case. Nothing here recurses: generation and checking are straight-line loops.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const CheckStatus = types.CheckStatus;

const testing = std.testing;
const fuzzer_autosym = @import("fuzzer_autosym.zig");
const fuzzer_check = @import("fuzzer_check.zig");
const fuzzer_plan = @import("fuzzer_plan.zig");
const fuzzer_por = @import("fuzzer_por.zig");
const fuzzer_sym = @import("fuzzer_sym.zig");
const fuzzer_vopr_check = @import("fuzzer_vopr_check.zig");
const fuzzer_vopr_gen = @import("fuzzer_vopr_gen.zig");
const fuzzer_write = @import("fuzzer_write.zig");

const AutoSymStats = fuzzer_autosym.AutoSymStats;
const check_auto_sym_case = fuzzer_autosym.check_auto_sym_case;
const fuzz_auto_sym = fuzzer_autosym.fuzz_auto_sym;
const generate_auto_sym_case = fuzzer_autosym.generate_auto_sym_case;
pub const Observed = fuzzer_check.Observed;
pub const Stats = fuzzer_check.Stats;
pub const Tlc = fuzzer_check.Tlc;
pub const TlcObserved = fuzzer_check.TlcObserved;
pub const Verdict = fuzzer_check.Verdict;
pub const check_case = fuzzer_check.check_case;
const engine_failure = fuzzer_check.engine_failure;
const parse_tlc = fuzzer_check.parse_tlc;
const print_case = fuzzer_check.print_case;
const print_failure = fuzzer_check.print_failure;
const print_summary = fuzzer_check.print_summary;
const tlc_failure = fuzzer_check.tlc_failure;
pub const Buffers = fuzzer_plan.Buffers;
pub const Case = fuzzer_plan.Case;
pub const Config = fuzzer_plan.Config;
pub const ConfigError = fuzzer_plan.ConfigError;
pub const Family = fuzzer_plan.Family;
const Plan = fuzzer_plan.Plan;
const derive_expect = fuzzer_plan.derive_expect;
const family_count = fuzzer_plan.family_count;
const packed_bits_max = fuzzer_plan.packed_bits_max;
const plan_wide = fuzzer_plan.plan_wide;
const sequences = fuzzer_plan.sequences;
const vars_max = fuzzer_plan.vars_max;
const PorFuzzStats = fuzzer_por.PorFuzzStats;
const check_disk_case = fuzzer_por.check_disk_case;
const check_por_case = fuzzer_por.check_por_case;
const fuzz_disk = fuzzer_por.fuzz_disk;
const fuzz_por = fuzzer_por.fuzz_por;
const generate_por_case = fuzzer_por.generate_por_case;
const SymFuzzStats = fuzzer_sym.SymFuzzStats;
const check_sym_case = fuzzer_sym.check_sym_case;
const fuzz_symbolic = fuzzer_sym.fuzz_symbolic;
const generate_sym_case = fuzzer_sym.generate_sym_case;
pub const check_vopr_plus_case = fuzzer_vopr_check.check_vopr_plus_case;
const fuzz_vopr_plus = fuzzer_vopr_check.fuzz_vopr_plus;
pub const VoprPlusCase = fuzzer_vopr_gen.VoprPlusCase;
pub const VoprPlusFamily = fuzzer_vopr_gen.VoprPlusFamily;
pub const VoprPlusFlags = fuzzer_vopr_gen.VoprPlusFlags;
pub const VoprPlusStats = fuzzer_vopr_gen.VoprPlusStats;
pub const generate_vopr_plus = fuzzer_vopr_gen.generate_vopr_plus;
const vopr_plus_family_count = fuzzer_vopr_gen.vopr_plus_family_count;
pub const generate = fuzzer_write.generate;

const usage =
    \\usage: fuzzer [--seed N] [--iters N] [--por-iters N] [--por-fuzz]
    \\              [--disk-fuzz] [--disk-iters N]
    \\              [--symbolic-fuzz] [--symbolic-iters N]
    \\              [--auto-symmetry-fuzz] [--auto-sym-iters N]
    \\              [--vopr-plus] [--vopr-plus-iters N]
    \\              [--family small|wide|liveness|negative]
    \\              [--tlc /abs/path/to/tlc] [--tlc-max N] [--work-dir /abs/dir]
    \\              [--verbose] [--dump]
    \\
;

fn parse_iter_count(value: []const u8) ConfigError!u32 {
    assert(value.len <= std.math.maxInt(u32));
    const n = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
    if (n >= 1 << 31) return error.BadNumber;
    assert(n < 1 << 31);
    return n;
}

fn parse_flag_opt(arg: []const u8, config: *Config) bool {
    assert(arg.len <= std.math.maxInt(u32));
    assert(config.iters < 1 << 31);
    if (std.mem.eql(u8, arg, "--verbose") or std.mem.eql(u8, arg, "-v")) {
        config.verbose = true;
        return true;
    }
    if (std.mem.eql(u8, arg, "--dump")) {
        config.verbose = true;
        config.dump = true;
        return true;
    }
    if (std.mem.eql(u8, arg, "--por-fuzz")) {
        if (config.por_iters == 0) config.por_iters = 10_000;
        return true;
    }
    if (std.mem.eql(u8, arg, "--disk-fuzz")) {
        if (config.disk_iters == 0) config.disk_iters = 200;
        return true;
    }
    if (std.mem.eql(u8, arg, "--symbolic-fuzz")) {
        if (config.symbolic_iters == 0) config.symbolic_iters = 200;
        return true;
    }
    if (std.mem.eql(u8, arg, "--auto-symmetry-fuzz")) {
        if (config.auto_sym_iters == 0) config.auto_sym_iters = 500;
        return true;
    }
    if (std.mem.eql(u8, arg, "--vopr-plus")) {
        if (config.vopr_plus_iters == 0) config.vopr_plus_iters = 500;
        return true;
    }
    return false;
}

fn parse_value_opt(arg: []const u8, value: []const u8, config: *Config) ConfigError!void {
    assert(arg.len <= std.math.maxInt(u32));
    assert(value.len <= std.math.maxInt(u32));
    if (std.mem.eql(u8, arg, "--seed")) {
        config.seed = std.fmt.parseUnsigned(u64, value, 0) catch return error.BadNumber;
    } else if (std.mem.eql(u8, arg, "--iters")) {
        config.iters = try parse_iter_count(value);
        config.iters_set = true;
    } else if (std.mem.eql(u8, arg, "--por-iters")) {
        config.por_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--disk-iters")) {
        config.disk_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--symbolic-iters")) {
        config.symbolic_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--auto-sym-iters") or
        std.mem.eql(u8, arg, "--auto-symmetry-iters"))
    {
        config.auto_sym_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--vopr-plus-iters")) {
        config.vopr_plus_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--tlc-max")) {
        config.tlc_max = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
    } else if (std.mem.eql(u8, arg, "--family")) {
        config.family = std.meta.stringToEnum(Family, value) orelse return error.BadFamily;
    } else if (std.mem.eql(u8, arg, "--tlc")) {
        if (!std.fs.path.isAbsolute(value)) return error.NotAbsolute;
        config.tlc_path = value;
    } else if (std.mem.eql(u8, arg, "--work-dir")) {
        if (!std.fs.path.isAbsolute(value)) return error.NotAbsolute;
        config.work_dir = value;
    } else return error.UnknownOption;
}

pub fn parse_config(argv: []const []const u8) ConfigError!Config {
    assert(argv.len < 1 << 16);
    var config: Config = .{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (parse_flag_opt(arg, &config)) continue;
        if (i + 1 >= argv.len) return error.MissingValue;
        i += 1;
        try parse_value_opt(arg, argv[i], &config);
    }
    const special = config.por_iters > 0 or config.disk_iters > 0 or config.symbolic_iters > 0 or
        config.auto_sym_iters > 0 or config.vopr_plus_iters > 0;
    if (special and !config.iters_set) config.iters = 0;
    assert(std.fs.path.isAbsolute(config.work_dir));
    return config;
}

/// Spreads `tlc_max` Java TLC runs across the run with an odd stride (so every family shows up).
fn tlc_sampled(config: *const Config, index: u32, done: u32) bool {
    assert(index < config.iters);
    assert(done <= config.tlc_max);
    if (config.tlc_path == null or done >= config.tlc_max) return false;
    var stride = @max(config.iters / @max(config.tlc_max, 1), 1);
    if (stride > 1 and stride % 2 == 0) stride += 1;
    return index % stride == 0;
}

/// Runs every case; returns false (after printing the failing case) on the first failure.
fn fuzz(io: std.Io, config: *const Config, bufs: *Buffers, out: *Writer) !bool {
    assert(config.iters > 0);
    assert(config.tlc_path == null or std.fs.path.isAbsolute(config.tlc_path.?));
    var stats: Stats = .{};
    const tlc: Tlc = .{ .path = config.tlc_path orelse "/", .work_dir = config.work_dir };
    var index: u32 = 0;
    while (index < config.iters) : (index += 1) {
        const case = try generate(bufs, config.seed +% index, config.family);
        const sampled = tlc_sampled(config, index, stats.tlc);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const tlc_opt: ?*const Tlc = if (sampled) &tlc else null;
        const verdict = check_case(debug.allocator(), io, &case, tlc_opt) catch |err| {
            _ = debug.deinit();
            try out.print("fuzz: case seed {d}: Java TLC failed: {s}\n", .{
                case.seed, @errorName(err),
            });
            return err;
        };
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "the engine leaked memory" else verdict.failure;
        if (why) |reason| {
            try print_failure(out, &case, &verdict, reason);
            return false;
        }
        stats.record(&case, &verdict);
        if (config.verbose) try print_case(out, &case, &verdict);
        if (config.dump) try out.print("{s}{s}\n", .{ case.tla, case.cfg });
    }
    try print_summary(out, config, &stats);
    return true;
}

fn run_modes(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
    arena: Allocator,
) !bool {
    assert(config.iters < 1 << 31);
    assert(std.fs.path.isAbsolute(config.work_dir));
    var passed = true;
    if (config.iters > 0) passed = try fuzz(io, config, bufs, out);
    if (passed and config.por_iters > 0) passed = try fuzz_por(io, config, bufs, out, arena);
    if (passed and config.disk_iters > 0) passed = try fuzz_disk(io, config, bufs, out);
    if (passed and config.symbolic_iters > 0) passed = try fuzz_symbolic(io, config, bufs, out);
    if (passed and config.auto_sym_iters > 0) passed = try fuzz_auto_sym(io, config, bufs, out);
    if (passed and config.vopr_plus_iters > 0) passed = try fuzz_vopr_plus(io, config, bufs, out);
    return passed;
}

pub fn main(init: std.process.Init.Minimal) !void {
    // Spawning Java TLC allocates and needs the environment (the tlc script runs `env bash`).
    var io_threaded: std.Io.Threaded = .init(std.heap.smp_allocator, .{ .environ = init.environ });
    defer io_threaded.deinit();
    const io = io_threaded.io();
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.args.toSlice(arena);
    assert(args.len >= 1);
    var buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buf);
    const out = &stdout.interface;
    const config = parse_config(args[1..]) catch |err| {
        try out.print("fuzzer: {s}\n{s}", .{ @errorName(err), usage });
        try out.flush();
        std.process.exit(2);
    };
    assert(config.iters < 1 << 31);
    if (config.iters == 0 and config.por_iters == 0 and config.disk_iters == 0 and
        config.symbolic_iters == 0 and config.auto_sym_iters == 0 and
        config.vopr_plus_iters == 0) return;
    const bufs = try arena.create(Buffers);
    const passed = run_modes(io, &config, bufs, out, arena) catch |err| {
        try out.flush();
        return err;
    };
    try out.flush();
    if (!passed) std.process.exit(1);
}

test "fuzzer: generation is deterministic per seed and differs across seeds" {
    const gpa = testing.allocator;
    const a = try gpa.create(Buffers);
    defer gpa.destroy(a);
    const b = try gpa.create(Buffers);
    defer gpa.destroy(b);
    var seed: u64 = 100;
    while (seed < 140) : (seed += 1) {
        const first = try generate(a, seed, null);
        const again = try generate(b, seed, null);
        try testing.expectEqualStrings(first.tla, again.tla);
        try testing.expectEqualStrings(first.cfg, again.cfg);
        try testing.expectEqual(first.family, again.family);
        const next = try generate(b, seed + 1, first.family);
        try testing.expect(!std.mem.eql(u8, first.tla, next.tla));
    }
}

test "fuzzer: wide plans stay packable and bounded across 400 seeds" {
    var seen: [4]bool = @splat(false);
    var seed: u64 = 0;
    while (seed < 400) : (seed += 1) {
        var prng = std.Random.DefaultPrng.init(seed);
        var plan: Plan = .{ .family = .wide };
        plan_wide(prng.random(), &plan);
        const bits = plan.bits();
        try testing.expect(bits <= packed_bits_max);
        try testing.expect(plan.count <= vars_max);
        try testing.expect(plan.budget >= 1 and plan.budget <= 3);
        try testing.expect(bits >= 64);
        seen[@min(bits / 128, 3)] = true;
    }
    // Every band shows up: below 128 bits, 128..255, 256..383 and 384..511.
    try testing.expect(seen[0] and seen[1] and seen[2] and seen[3]);
}

test "fuzzer: known verdicts follow from the plan" {
    var plan: Plan = .{ .family = .negative };
    plan.push(.{ .kind = .integer, .mode = .saturate, .lo = 0, .hi = 3 });
    try testing.expectEqual(CheckStatus.deadlock, derive_expect(&plan).?);
    plan.deadlock = .off;
    try testing.expectEqual(CheckStatus.ok, derive_expect(&plan).?);
    plan.inv = .reach;
    try testing.expectEqual(CheckStatus.invariant, derive_expect(&plan).?);
    plan.inv = .none;
    plan.deadlock = .on;
    plan.vars[0].mode = .cycle;
    try testing.expectEqual(@as(?CheckStatus, null), derive_expect(&plan));
    try testing.expectEqual(@as(u32, 2), plan.vars[0].bits());
    try testing.expectEqual(@as(u64, 15), sequences(2, 3));
}

test "fuzzer: TLC output parsing reads the final counts and the depth" {
    const text =
        \\Progress(4) at 2026-12-01 13:46:38: 1,537 states generated, 444 distinct states found
        \\Finished computing initial states: 1 distinct state generated at 2026-12-01.
        \\1537 states generated, 444 distinct states found, 0 states left on queue.
        \\The depth of the complete state graph search is 4.
        \\
    ;
    var out: TlcObserved = .{ .exit_code = 12 };
    parse_tlc(text, &out);
    try testing.expectEqual(@as(?u64, 1537), out.generated);
    try testing.expectEqual(@as(?u64, 444), out.distinct);
    try testing.expectEqual(@as(?u32, 4), out.depth);
    var none: TlcObserved = .{ .exit_code = 150 };
    parse_tlc("Parse error\n", &none);
    try testing.expectEqual(@as(?u64, null), none.generated);
}

test "fuzzer: command-line parsing" {
    const config = try parse_config(&.{ "--seed", "0x10", "--iters", "7", "--family", "wide" });
    try testing.expectEqual(@as(u64, 16), config.seed);
    try testing.expectEqual(@as(u32, 7), config.iters);
    try testing.expectEqual(Family.wide, config.family.?);
    try testing.expectError(error.NotAbsolute, parse_config(&.{ "--tlc", "tools/tlc" }));
    try testing.expectError(error.MissingValue, parse_config(&.{"--seed"}));
    try testing.expectError(error.UnknownOption, parse_config(&.{ "--nope", "1" }));
    try testing.expectError(error.BadFamily, parse_config(&.{ "--family", "huge" }));
    const por_cfg = try parse_config(&.{ "--seed", "7", "--por-iters", "50" });
    try testing.expectEqual(@as(u32, 0), por_cfg.iters);
    try testing.expectEqual(@as(u32, 50), por_cfg.por_iters);
    const sym_cfg = try parse_config(&.{ "--symbolic-fuzz", "--symbolic-iters", "40" });
    try testing.expectEqual(@as(u32, 0), sym_cfg.iters);
    try testing.expectEqual(@as(u32, 40), sym_cfg.symbolic_iters);
    const asym_cfg = try parse_config(&.{ "--auto-symmetry-fuzz", "--auto-sym-iters", "25" });
    try testing.expectEqual(@as(u32, 0), asym_cfg.iters);
    try testing.expectEqual(@as(u32, 25), asym_cfg.auto_sym_iters);
    const vp_def = try parse_config(&.{"--vopr-plus"});
    try testing.expectEqual(@as(u32, 0), vp_def.iters);
    try testing.expectEqual(@as(u32, 500), vp_def.vopr_plus_iters);
    const vp_cfg = try parse_config(&.{ "--vopr-plus", "--vopr-plus-iters", "42" });
    try testing.expectEqual(@as(u32, 0), vp_cfg.iters);
    try testing.expectEqual(@as(u32, 42), vp_cfg.vopr_plus_iters);
}

test "fuzzer: 24 --auto-symmetry-fuzz cases agree with unreduced without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: AutoSymStats = .{};
    var i: u32 = 0;
    while (i < 24) : (i += 1) {
        const case = try generate_auto_sym_case(bufs, 0xA500 + i);
        if (check_auto_sym_case(gpa, testing.io, &case, &stats)) |why| {
            std.debug.print(
                "AUTO-SYM TEST FAIL seed={d}: {s}\n{s}\n",
                .{ case.seed, why, case.tla },
            );
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(@as(u32, 24), stats.cases);
    try testing.expect(stats.active > 0 and stats.fallback > 0);
}

test "fuzzer: 32 Mode B (--por) concurrent cases agree with Mode A without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: PorFuzzStats = .{};
    defer stats.deinit(gpa);
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const case = try generate_por_case(bufs, 0xB000 + i);
        const why = try check_por_case(gpa, testing.io, &case, (i % 8) == 0, &stats, gpa);
        if (why) |reason| {
            std.debug.print("POR TEST FAIL seed={d}: {s}\n{s}\n", .{ case.seed, reason, case.tla });
            return error.TestUnexpectedResult;
        }
        stats.cases += 1;
    }
    try testing.expectEqual(@as(u32, 32), stats.cases);
    try testing.expect(stats.active_checks > 0);
    try testing.expect(stats.reduced_checks > 0);
}

test "fuzzer: 32 seeds across all families agree on every oracle without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: Stats = .{};
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const family: Family = @fromBackingInt(@intCast(i % family_count));
        const case = try generate(bufs, 0x5eed_0000 + i, family);
        const verdict = try check_case(gpa, testing.io, &case, null);
        if (verdict.failure) |why| {
            var aw: std.Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            try print_failure(&aw.writer, &case, &verdict, why);
            std.debug.print("{s}", .{aw.written()});
            return error.TestUnexpectedResult;
        }
        stats.record(&case, &verdict);
    }
    for (stats.families) |n| try testing.expectEqual(@as(u32, 8), n);
    try testing.expect(stats.bitpack >= 8);
    try testing.expect(stats.wide_packed_total() >= 2);
    try testing.expect(stats.statuses[@backingInt(CheckStatus.property)] >= 1);
    try testing.expect(stats.live_ok >= 1);
    try testing.expect(stats.expected >= 8);
}

test "fuzzer: the oracles flag every kind of disagreement" {
    const case: Case = .{
        .seed = 1,
        .family = .negative,
        .bits = 3,
        .vars = 1,
        .expect = .deadlock,
        .tla = "x",
        .cfg = "y",
    };
    const base: Observed = .{ .status = .deadlock, .exit_code = 11, .generated = 9, .distinct = 7 };
    var v: Verdict = .{ .compare_w1 = base, .compare_w4 = base, .auto_w1 = base };
    try testing.expectEqual(@as(?[]const u8, null), engine_failure(&case, &v));
    v.compare_w4.tier_mismatch = true;
    try testing.expect(engine_failure(&case, &v) != null);
    v.compare_w4 = base;
    v.auto_w1.distinct = 8;
    try testing.expect(engine_failure(&case, &v) != null);
    v.auto_w1 = base;
    var unexpected = case;
    unexpected.expect = .ok;
    try testing.expect(engine_failure(&unexpected, &v) != null);
    v.tlc = .{ .exit_code = 11, .generated = 9, .distinct = 7, .depth = 0 };
    try testing.expectEqual(@as(?[]const u8, null), tlc_failure(&v));
    v.tlc.?.generated = 10;
    try testing.expect(tlc_failure(&v) != null);
    v.tlc = .{ .exit_code = 12, .initial_violation = true };
    try testing.expect(tlc_failure(&v) != null);
}

test "fuzzer: TLC initial-state violations print no counts and are recognized" {
    var out: TlcObserved = .{ .exit_code = 12 };
    parse_tlc("Error: Invariant Inv is violated by the initial state:\nx = 1\n", &out);
    try testing.expect(out.initial_violation);
    try testing.expectEqual(@as(?u64, null), out.generated);
    const first: Observed = .{ .status = .invariant, .exit_code = 12, .generated = 1, .depth = 1 };
    const v: Verdict = .{
        .compare_w1 = first,
        .compare_w4 = first,
        .auto_w1 = first,
        .tlc = out,
    };
    try testing.expectEqual(@as(?[]const u8, null), tlc_failure(&v));
}

test "fuzzer: 32 forced-spill -store (w=1, w=4) cases match RAM BFS without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(work_dir);
    const families = [_]Family{ .small, .wide, .negative };
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const case = try generate(bufs, 0xD15C_0000 + i, families[i % families.len]);
        if (try check_disk_case(gpa, testing.io, &case, work_dir)) |why| {
            std.debug.print("DISK FUZZ TEST FAIL seed={d}: {s}\n{s}\n", .{
                case.seed, why, case.tla,
            });
            return error.TestUnexpectedResult;
        }
    }
}

test "fuzzer: 32 Mode C (--symbolic) cases agree with Mode A without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: SymFuzzStats = .{};
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const case = try generate_sym_case(bufs, 0x57B0_0000 + i);
        if (check_sym_case(gpa, testing.io, &case, &stats)) |why| {
            std.debug.print("SYMBOLIC FUZZ TEST FAIL seed={d}: {s}\n{s}\n{s}\n", .{
                case.seed, why, case.tla, case.cfg,
            });
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(@as(u32, 32), stats.cases);
    try testing.expect(stats.ok_proved > 0);
    try testing.expect(stats.inv_found > 0 or stats.dl_found > 0);
}

test "fuzzer: VOPR++ generator covers all families and rich constructs deterministically" {
    const gpa = testing.allocator;
    const a = try gpa.create(Buffers);
    defer gpa.destroy(a);
    const b = try gpa.create(Buffers);
    defer gpa.destroy(b);
    var seen_fam: [vopr_plus_family_count]u32 = @splat(0);
    var seen_sym: u32 = 0;
    var seen_view: u32 = 0;
    var seen_act: u32 = 0;
    var seen_live: u32 = 0;
    var seen_bags: u32 = 0;
    var seen_inst: u32 = 0;
    var seen_choose: u32 = 0;
    var seen_subseq: u32 = 0;
    var i: u32 = 0;
    while (i < 60) : (i += 1) {
        const c1 = try generate_vopr_plus(a, 0x7000 + i);
        const c2 = try generate_vopr_plus(b, 0x7000 + i);
        try testing.expectEqualStrings(c1.tla, c2.tla);
        try testing.expectEqualStrings(c1.cfg, c2.cfg);
        seen_fam[@backingInt(c1.family)] += 1;
        if (c1.flags.has_symmetry) seen_sym += 1;
        if (c1.flags.has_view) seen_view += 1;
        if (c1.flags.has_action_constraint) seen_act += 1;
        if (c1.flags.has_liveness) seen_live += 1;
        if (std.mem.indexOf(u8, c1.tla, "Bags") != null) seen_bags += 1;
        if (std.mem.indexOf(u8, c1.tla, "INSTANCE VoprHelper WITH") != null) seen_inst += 1;
        if (std.mem.indexOf(u8, c1.tla, "CHOOSE ") != null) seen_choose += 1;
        if (std.mem.indexOf(u8, c1.tla, "SubSeq(") != null) seen_subseq += 1;
    }
    for (seen_fam) |n| try testing.expectEqual(@as(u32, 10), n);
    try testing.expect(seen_sym > 0 and seen_view > 0 and seen_act > 0 and seen_live > 0);
    try testing.expect(seen_bags > 0 and seen_inst > 0 and seen_choose > 0 and seen_subseq > 0);
}

test "fuzzer: 24 VOPR++ cases agree across Tier1/Tier2/w4/auto-sym/-store without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(work_dir);
    var stats: VoprPlusStats = .{};
    var i: u32 = 0;
    while (i < 24) : (i += 1) {
        const case = try generate_vopr_plus(bufs, 0x7100 + i);
        if (try check_vopr_plus_case(gpa, testing.io, &case, work_dir, null, &stats)) |why| {
            std.debug.print("VOPR++ TEST FAIL seed={d} ({s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), why, case.tla, case.cfg,
            });
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(@as(u32, 24), stats.cases);
    try testing.expectEqual(@as(u32, 24), stats.disk_checks);
    try testing.expectEqual(@as(u32, 24), stats.w4_checks);
    try testing.expect(stats.bitpack_hits > 0);
    try testing.expect(stats.auto_sym_active > 0);
    try testing.expect(stats.with_symmetry > 0 and stats.with_liveness > 0);
    try testing.expect(stats.with_action_constraint > 0);
}
