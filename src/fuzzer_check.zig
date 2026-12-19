//! Fuzzer oracles: engine and TLC runs, verdict comparison and run statistics.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const pipeline = tiger_tla.pipeline;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const CheckStatus = types.CheckStatus;
const fuzzer_plan = @import("fuzzer_plan.zig");

const Case = fuzzer_plan.Case;
const Config = fuzzer_plan.Config;
const Family = fuzzer_plan.Family;
const family_count = fuzzer_plan.family_count;
const message_capacity = fuzzer_plan.message_capacity;
const module_name = fuzzer_plan.module_name;
const packed_bits_max = fuzzer_plan.packed_bits_max;
const status_count = fuzzer_plan.status_count;
const tlc_output_max = fuzzer_plan.tlc_output_max;
const tlc_timeout_s = fuzzer_plan.tlc_timeout_s;
const wide_bits_min = fuzzer_plan.wide_bits_min;

// ==================================================================== oracles

/// What one engine run reported, copied out so the result can be freed at once.
pub const Observed = struct {
    status: CheckStatus = .ok,
    exit_code: u8 = 0,
    generated: u64 = 0,
    distinct: u64 = 0,
    depth: u32 = 0,
    used_bitpack: bool = false,
    tier_mismatch: bool = false,
    message: [message_capacity]u8 = undefined,
    message_len: usize = 0,

    fn text(o: *const Observed) []const u8 {
        assert(o.message_len <= message_capacity);
        assert(o.status != .ok or o.distinct <= o.generated);
        return o.message[0..o.message_len];
    }
};

fn same_counts(a: *const Observed, b: *const Observed) bool {
    assert(a.status == b.status);
    assert(a.distinct <= a.generated or a.status != .ok);
    return a.generated == b.generated and a.distinct == b.distinct and a.depth == b.depth;
}

fn observe(
    gpa: Allocator,
    io: std.Io,
    case: *const Case,
    workers: u32,
    tier: types.TierMode,
) Observed {
    assert(workers >= 1);
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    const opts: types.CheckOptions = .{ .workers = workers, .tier_mode = tier };
    var out = pipeline.check_buffers_outcome(gpa, io, case.tla, case.cfg, opts);
    defer out.result.deinit(gpa);
    const r = &out.result;
    var o: Observed = .{
        .status = r.status,
        .exit_code = r.exit_code(),
        .generated = r.generated,
        .distinct = r.distinct,
        .depth = r.depth,
        .used_bitpack = r.used_bitpack,
        .tier_mismatch = out.tier_mismatch,
    };
    if (r.message) |m| {
        o.message_len = @min(m.len, message_capacity);
        @memcpy(o.message[0..o.message_len], m[0..o.message_len]);
    }
    return o;
}

/// Where Java TLC lives and where its sampled cases are written.
pub const Tlc = struct {
    path: []const u8,
    work_dir: []const u8,
};

pub const TlcObserved = struct {
    exit_code: u8,
    /// TLC prints no counts when an initial state violates an invariant.
    initial_violation: bool = false,
    generated: ?u64 = null,
    distinct: ?u64 = null,
    depth: ?u32 = null,
};

pub const Verdict = struct {
    /// Why the case failed, or null when every oracle agreed.
    failure: ?[]const u8 = null,
    compare_w1: Observed,
    compare_w4: Observed,
    auto_w1: Observed,
    tlc: ?TlcObserved = null,
};

/// Checks one case against every oracle; errors are infrastructure failures (Java TLC).
pub fn check_case(gpa: Allocator, io: std.Io, case: *const Case, tlc: ?*const Tlc) !Verdict {
    assert(case.tla.len > 0);
    assert(case.bits <= packed_bits_max);
    var v: Verdict = .{
        .compare_w1 = observe(gpa, io, case, 1, .compare_tiers),
        .compare_w4 = observe(gpa, io, case, 4, .compare_tiers),
        .auto_w1 = observe(gpa, io, case, 1, .auto),
    };
    v.failure = engine_failure(case, &v);
    if (v.failure != null) return v;
    if (tlc) |t| {
        v.tlc = try run_tlc(gpa, io, t, case);
        v.failure = tlc_failure(&v);
        // A failing case keeps its directory for replay; `print_failure` names it.
        if (v.failure == null) try delete_case_dir(io, t, case);
    }
    return v;
}

pub fn engine_failure(case: *const Case, v: *const Verdict) ?[]const u8 {
    const a = &v.compare_w1;
    const b = &v.compare_w4;
    const c = &v.auto_w1;
    assert(case.tla.len > 0);
    assert(a.message_len <= message_capacity);
    if (a.tier_mismatch or b.tier_mismatch) return "the packed JIT and general tiers disagree";
    switch (a.status) {
        .ok, .invariant, .deadlock, .property => {},
        else => return "the engine failed on a valid generated spec",
    }
    if (a.status != b.status) return "workers=1 and workers=4 disagree on the verdict";
    if (a.status == .ok and !same_counts(a, b)) return "workers=1 and workers=4 disagree on counts";
    if (a.status != c.status) return "compare and auto tiers disagree on the verdict";
    if (!same_counts(a, c)) return "compare and auto tiers disagree on counts";
    if (case.expect) |e| {
        if (a.status != e) return "the verdict differs from the generator's known verdict";
    }
    return null;
}

pub fn tlc_failure(v: *const Verdict) ?[]const u8 {
    const t = v.tlc.?;
    const a = &v.compare_w1;
    assert(v.failure == null);
    assert(a.message_len <= message_capacity);
    if (t.exit_code != a.exit_code) return "the exit code differs from Java TLC";
    if (t.initial_violation) {
        if (a.status != .invariant or a.depth != 1) return "Java TLC failed an initial state";
        return null;
    }
    if (t.generated == null or t.distinct == null) return "Java TLC printed no state counts";
    if (t.depth == null) return "Java TLC printed no search depth";
    if (t.generated.? != a.generated) return "generated states differ from Java TLC";
    if (t.distinct.? != a.distinct) return "distinct states differ from Java TLC";
    if (t.depth.? != a.depth) return "the search depth differs from Java TLC";
    return null;
}

fn run_tlc(gpa: Allocator, io: std.Io, tlc: *const Tlc, case: *const Case) !TlcObserved {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    return run_tlc_raw(gpa, io, tlc, case.seed, case.tla, case.cfg);
}

pub fn run_tlc_raw(
    gpa: Allocator,
    io: std.Io,
    tlc: *const Tlc,
    seed: u64,
    tla: []const u8,
    cfg: []const u8,
) !TlcObserved {
    assert(std.fs.path.isAbsolute(tlc.path));
    assert(std.fs.path.isAbsolute(tlc.work_dir));
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&path_buf, "{s}/case-{d}", .{ tlc.work_dir, seed });
    const cwd = std.Io.Dir.cwd();
    try tiger_tla.mem_util.ensure_dir_path(io, dir_path);
    {
        var dir = try cwd.openDir(io, dir_path, .{});
        defer dir.close(io);
        try dir.writeFile(io, .{ .sub_path = module_name ++ ".tla", .data = tla });
        try dir.writeFile(io, .{ .sub_path = module_name ++ ".cfg", .data = cfg });
    }
    const argv = [_][]const u8{
        tlc.path,  "-workers",            "1",                   "-cleanup", "-noGenerateSpecTE",
        "-config", module_name ++ ".cfg", module_name ++ ".tla",
    };
    const run = try std.process.run(gpa, io, .{
        .argv = &argv,
        .cwd = .{ .path = dir_path },
        .stdout_limit = .limited(tlc_output_max),
        .stderr_limit = .limited(tlc_output_max),
        .timeout = .{ .duration = .{
            .raw = .fromSeconds(tlc_timeout_s),
            .clock = .awake,
        } },
    });
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);
    const code: u8 = switch (run.term) {
        .exited => |c| c,
        else => return error.TlcTerminatedAbnormally,
    };
    var out: TlcObserved = .{ .exit_code = code };
    parse_tlc(run.stdout, &out);
    return out;
}

fn delete_case_dir(io: std.Io, tlc: *const Tlc, case: *const Case) !void {
    assert(case.tla.len > 0);
    assert(std.fs.path.isAbsolute(tlc.work_dir));
    try delete_case_dir_seed(io, tlc, case.seed);
}

pub fn delete_case_dir_seed(io: std.Io, tlc: *const Tlc, seed: u64) !void {
    assert(std.fs.path.isAbsolute(tlc.work_dir));
    assert(tlc.work_dir.len > 0);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&path_buf, "{s}/case-{d}", .{ tlc.work_dir, seed });
    try std.Io.Dir.cwd().deleteTree(io, dir_path);
}

const depth_prefix = "The depth of the complete state graph search is ";

/// Reads the final state counts and the depth from TLC's standard output.
pub fn parse_tlc(stdout: []const u8, out: *TlcObserved) void {
    assert(out.generated == null);
    assert(out.depth == null);
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len > 0 and std.ascii.isDigit(line[0])) parse_counts(line, out);
        if (std.mem.indexOf(u8, line, " is violated by the initial state") != null) {
            out.initial_violation = true;
        }
        if (std.mem.startsWith(u8, line, depth_prefix)) {
            const rest = std.mem.trimEnd(u8, line[depth_prefix.len..], ".");
            out.depth = std.fmt.parseUnsigned(u32, rest, 10) catch null;
        }
    }
}

/// `<generated> states generated, <distinct> distinct states found, ...`
fn parse_counts(line: []const u8, out: *TlcObserved) void {
    assert(line.len > 0);
    assert(std.ascii.isDigit(line[0]));
    const generated_tag = " states generated, ";
    const at = std.mem.indexOf(u8, line, generated_tag) orelse return;
    const rest = line[at + generated_tag.len ..];
    const end = std.mem.indexOf(u8, rest, " distinct states found") orelse return;
    out.generated = std.fmt.parseUnsigned(u64, line[0..at], 10) catch null;
    out.distinct = std.fmt.parseUnsigned(u64, rest[0..end], 10) catch null;
}

// ==================================================================== reporting

pub const Stats = struct {
    cases: u32 = 0,
    families: [family_count]u32 = @splat(0),
    statuses: [status_count]u32 = @splat(0),
    bitpack: u32 = 0,
    wide: u32 = 0,
    /// Bitpack-accepted cases with layouts in 128..255, 256..383 and 384..511 bits.
    wide_packed: [3]u32 = @splat(0),
    widest_packed: u32 = 0,
    expected: u32 = 0,
    live_ok: u32 = 0,
    tlc: u32 = 0,
    distinct: u64 = 0,

    pub fn record(stats: *Stats, case: *const Case, v: *const Verdict) void {
        assert(v.failure == null);
        assert(case.bits <= packed_bits_max);
        const a = &v.compare_w1;
        stats.cases += 1;
        stats.families[@backingInt(case.family)] += 1;
        stats.statuses[@backingInt(a.status)] += 1;
        stats.distinct += a.distinct;
        if (case.expect != null) stats.expected += 1;
        if (v.tlc != null) stats.tlc += 1;
        if (case.family == .liveness and a.status == .ok) stats.live_ok += 1;
        if (case.bits >= wide_bits_min) stats.wide += 1;
        if (!a.used_bitpack) return;
        stats.bitpack += 1;
        if (case.bits < wide_bits_min) return;
        stats.wide_packed[(case.bits - wide_bits_min) / 128] += 1;
        stats.widest_packed = @max(stats.widest_packed, case.bits);
    }

    pub fn wide_packed_total(stats: *const Stats) u32 {
        const total = stats.wide_packed[0] + stats.wide_packed[1] + stats.wide_packed[2];
        assert(total <= stats.bitpack);
        assert(total <= stats.wide);
        return total;
    }
};

fn print_observed(w: *Writer, label: []const u8, o: *const Observed) Writer.Error!void {
    assert(label.len > 0);
    assert(o.message_len <= message_capacity);
    try w.print("  {s}: {s} (exit {d}), {d} generated, {d} distinct, depth {d}, bitpack {}", .{
        label,      o.status.label(), o.exit_code,    o.generated,
        o.distinct, o.depth,          o.used_bitpack,
    });
    if (o.tier_mismatch) try w.writeAll(", TIER MISMATCH");
    try w.writeAll("\n");
    if (o.message_len > 0) try w.print("    message: {s}\n", .{o.text()});
}

pub fn print_failure(w: *Writer, case: *const Case, v: *const Verdict, why: []const u8) !void {
    assert(why.len > 0);
    assert(case.tla.len > 0);
    try w.print("\nFUZZ FAILURE: {s}\n", .{why});
    try w.print("  case seed {d}, family {s}, {d} variables, {d} layout bits", .{
        case.seed, @tagName(case.family), case.vars, case.bits,
    });
    if (case.expect) |e| try w.print(", expected {s}", .{e.label()});
    try w.print("\n  replay: zig build fuzz -- --seed {d} --iters 1 --family {s}\n", .{
        case.seed, @tagName(case.family),
    });
    try print_observed(w, "compare w=1", &v.compare_w1);
    try print_observed(w, "compare w=4", &v.compare_w4);
    try print_observed(w, "auto    w=1", &v.auto_w1);
    if (v.tlc) |t| {
        try w.print("  java TLC: exit {d}, {?d} generated, {?d} distinct, depth {?d}\n", .{
            t.exit_code, t.generated, t.distinct, t.depth,
        });
        try w.writeAll("  java TLC input kept in the --work-dir case-<seed> directory\n");
    }
    try w.print("--- {s}.tla ---\n{s}--- {s}.cfg ---\n{s}---\n", .{
        module_name, case.tla, module_name, case.cfg,
    });
}

pub fn print_case(w: *Writer, case: *const Case, v: *const Verdict) Writer.Error!void {
    const a = &v.compare_w1;
    assert(v.failure == null);
    assert(case.vars >= 1);
    try w.print("case {d} {s} vars={d} bits={d}: {s} {d}/{d}/depth {d} bitpack={}{s}\n", .{
        case.seed,
        @tagName(case.family),
        case.vars,
        case.bits,
        a.status.label(),
        a.generated,
        a.distinct,
        a.depth,
        a.used_bitpack,
        if (v.tlc != null) " tlc=match" else "",
    });
}

pub fn print_summary(w: *Writer, config: *const Config, stats: *const Stats) Writer.Error!void {
    assert(stats.cases == config.iters);
    assert(stats.bitpack <= stats.cases);
    try w.print("fuzz: {d} cases from seed {d}: 0 mismatches, 0 leaks\n", .{
        stats.cases, config.seed,
    });
    try w.writeAll("  families:");
    for (stats.families, 0..) |n, f| {
        try w.print(" {s} {d}", .{ @tagName(@as(Family, @fromBackingInt(@intCast(f)))), n });
    }
    try w.writeAll("\n  verdicts:");
    for (stats.statuses, 0..) |n, s| {
        if (n > 0) {
            const st: CheckStatus = @fromBackingInt(@intCast(s));
            try w.print(" {s} {d}", .{ st.label(), n });
        }
    }
    try w.print("\n  bitpack accepted {d} cases; {d} of {d} >127-bit layouts packed ", .{
        stats.bitpack, stats.wide_packed_total(), stats.wide,
    });
    try w.print("(128-255: {d}, 256-383: {d}, 384-511: {d}), widest {d} bits\n", .{
        stats.wide_packed[0], stats.wide_packed[1], stats.wide_packed[2], stats.widest_packed,
    });
    try w.print("  known verdicts confirmed: {d}; passing liveness cases: {d}; distinct {d}\n", .{
        stats.expected, stats.live_ok, stats.distinct,
    });
    if (config.tlc_path) |p| try w.print("  java TLC ({s}): {d} cases matched exactly\n", .{
        p, stats.tlc,
    });
}
