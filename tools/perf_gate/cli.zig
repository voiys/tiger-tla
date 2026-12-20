//! Command-line parsing for perf_gate. Untrusted arguments never assert: every problem is a
//! `Usage` error carrying a message (exit code 2).

const std = @import("std");
const Allocator = std.mem.Allocator;

const max_timeout_s: f64 = 1.0e7;

pub const usage =
    \\usage: perf_gate [--tier canary|arena|wild|gpu|scale|dst-sentinel] [options]
    \\  --bin PATH            candidate ttla binary (default zig-out/bin/ttla)
    \\  --base PATH           baseline ttla binary for ABABAB duels
    \\  --baseline PATH       JSON baseline lockfile path
    \\  --examples-dir PATH   local tlaplus/Examples checkout
    \\  --cache-dir PATH      checkout cache (default $TTLA_GATE_CACHE or ~/.cache/tiger-tla-gate)
    \\  --allow-fetch         shallow-clone pinned repos if absent
    \\  --holdout-only        canary: only in-repo bench/holdout/
    \\  --structural-only     CI mode: 0%-jitter locks only
    \\  --rounds N            interleaved rounds per case
    \\  --confirm-rounds N    rounds used to confirm a flagged regression (default 5)
    \\  --workers N           ttla worker count (default 1)
    \\  --max-runtime HH:MM:SS  Arena runtime cap (default 00:01:00)
    \\  --timeout SECONDS     per-run timeout (default 120)
    \\  --allow-non-safe      permit non-ReleaseSafe candidates
    \\  --update-baseline     rewrite the baseline lockfile
    \\  --no-baseline         skip baseline structural/timing/RSS locks
    \\  --allow-new-cases     allow cases absent from a loaded baseline
    \\  --wasm PATH           check the WASM byte + zero-import budget
    \\  --json-out PATH       write the JSON report
    \\  --max-rss-mb MB       hard peak RSS ceiling
    \\  --perf-stat           Linux: attach 4-event :u perf stat
    \\  --diff-baseline BASE_JSON CAND_JSON   print a markdown scorecard
    \\  -h, --help            show this help
    \\exit codes: 0 green, 1 hard failure, 2 warnings only (usage errors also exit 2)
    \\
;

pub const Tier = enum {
    canary,
    arena,
    wild,
    gpu,
    scale,
    dst_sentinel,

    pub fn text(self: Tier) []const u8 {
        return switch (self) {
            .canary => "canary",
            .arena => "arena",
            .wild => "wild",
            .gpu => "gpu",
            .scale => "scale",
            .dst_sentinel => "dst-sentinel",
        };
    }
};

pub const Opts = struct {
    tier: Tier = .canary,
    bin: ?[]const u8 = null,
    base: ?[]const u8 = null,
    baseline: ?[]const u8 = null,
    examples_dir: ?[]const u8 = null,
    cache_dir: ?[]const u8 = null,
    allow_fetch: bool = false,
    holdout_only: bool = false,
    structural_only: bool = false,
    rounds: ?u32 = null,
    confirm_rounds: u32 = 5,
    workers: u32 = 1,
    max_runtime: []const u8 = "00:01:00",
    timeout: f64 = 120.0,
    allow_non_safe: bool = false,
    update_baseline: bool = false,
    no_baseline: bool = false,
    allow_new_cases: bool = false,
    wasm: ?[]const u8 = null,
    json_out: ?[]const u8 = null,
    max_rss_mb: ?f64 = null,
    perf_stat: bool = false,
    diff_baseline: ?[2][]const u8 = null,
    help: bool = false,
};

pub const ParseError = error{ Usage, OutOfMemory };

const Sink = *[]const u8;

fn bad(a: Allocator, why: Sink, comptime fmt: []const u8, args: anytype) ParseError {
    why.* = try std.fmt.allocPrint(a, fmt, args);
    return error.Usage;
}

fn parseTier(text: []const u8) ?Tier {
    const all = [_]Tier{ .canary, .arena, .wild, .gpu, .scale, .dst_sentinel };
    for (all) |tier| {
        if (std.mem.eql(u8, text, tier.text())) return tier;
    }
    return null;
}

fn parseCount(a: Allocator, why: Sink, name: []const u8, val: []const u8) ParseError!u32 {
    const n = std.fmt.parseInt(u32, val, 10) catch
        return bad(a, why, "argument {s}: invalid int value: '{s}'", .{ name, val });
    if (n == 0) return bad(a, why, "argument {s}: must be at least 1", .{name});
    return n;
}

fn parsePositive(a: Allocator, why: Sink, name: []const u8, val: []const u8) ParseError!f64 {
    const f = std.fmt.parseFloat(f64, val) catch
        return bad(a, why, "argument {s}: invalid float value: '{s}'", .{ name, val });
    if (!std.math.isFinite(f) or f <= 0.0 or f > max_timeout_s) {
        return bad(a, why, "argument {s}: must be a finite number in (0, {d}]", .{
            name, @as(u64, @intFromFloat(max_timeout_s)),
        });
    }
    return f;
}

const Switch = enum {
    allow_fetch,
    holdout_only,
    structural_only,
    allow_non_safe,
    update_baseline,
    no_baseline,
    allow_new_cases,
    perf_stat,
    help,
};

const switches = [_]struct { flag: []const u8, id: Switch }{
    .{ .flag = "--allow-fetch", .id = .allow_fetch },
    .{ .flag = "--holdout-only", .id = .holdout_only },
    .{ .flag = "--structural-only", .id = .structural_only },
    .{ .flag = "--allow-non-safe", .id = .allow_non_safe },
    .{ .flag = "--update-baseline", .id = .update_baseline },
    .{ .flag = "--no-baseline", .id = .no_baseline },
    .{ .flag = "--allow-new-cases", .id = .allow_new_cases },
    .{ .flag = "--perf-stat", .id = .perf_stat },
    .{ .flag = "--help", .id = .help },
    .{ .flag = "-h", .id = .help },
};

fn setSwitch(o: *Opts, id: Switch) void {
    switch (id) {
        .allow_fetch => o.allow_fetch = true,
        .holdout_only => o.holdout_only = true,
        .structural_only => o.structural_only = true,
        .allow_non_safe => o.allow_non_safe = true,
        .update_baseline => o.update_baseline = true,
        .no_baseline => o.no_baseline = true,
        .allow_new_cases => o.allow_new_cases = true,
        .perf_stat => o.perf_stat = true,
        .help => o.help = true,
    }
}

fn switchOf(name: []const u8) ?Switch {
    for (switches) |s| {
        if (std.mem.eql(u8, s.flag, name)) return s.id;
    }
    return null;
}

/// Options that take one value: paths and strings.
fn setText(o: *Opts, name: []const u8, val: []const u8) bool {
    const fields = .{
        .{ "--bin", "bin" },
        .{ "--base", "base" },
        .{ "--baseline", "baseline" },
        .{ "--examples-dir", "examples_dir" },
        .{ "--cache-dir", "cache_dir" },
        .{ "--wasm", "wasm" },
        .{ "--json-out", "json_out" },
        .{ "--max-runtime", "max_runtime" },
    };
    inline for (fields) |f| {
        if (std.mem.eql(u8, name, f[0])) {
            @field(o, f[1]) = val;
            return true;
        }
    }
    return false;
}

/// Options that take one numeric value; false when `name` is not one of them.
fn setNumber(a: Allocator, why: Sink, o: *Opts, name: []const u8, val: []const u8) ParseError!bool {
    if (std.mem.eql(u8, name, "--rounds")) {
        o.rounds = try parseCount(a, why, name, val);
    } else if (std.mem.eql(u8, name, "--confirm-rounds")) {
        o.confirm_rounds = try parseCount(a, why, name, val);
    } else if (std.mem.eql(u8, name, "--workers")) {
        o.workers = try parseCount(a, why, name, val);
    } else if (std.mem.eql(u8, name, "--timeout")) {
        o.timeout = try parsePositive(a, why, name, val);
    } else if (std.mem.eql(u8, name, "--max-rss-mb")) {
        o.max_rss_mb = try parsePositive(a, why, name, val);
    } else return false;
    return true;
}

fn setValued(a: Allocator, why: Sink, o: *Opts, name: []const u8, val: []const u8) ParseError!void {
    if (std.mem.eql(u8, name, "--tier")) {
        o.tier = parseTier(val) orelse return bad(
            a,
            why,
            "argument --tier: invalid choice: '{s}' (choose from canary, arena, wild, gpu, " ++
                "scale, dst-sentinel)",
            .{val},
        );
        return;
    }
    if (setText(o, name, val)) return;
    if (try setNumber(a, why, o, name, val)) return;
    return bad(a, why, "unrecognized arguments: {s}", .{name});
}

const valued = [_][]const u8{
    "--tier",      "--bin",    "--base",           "--baseline",   "--examples-dir",
    "--cache-dir", "--rounds", "--confirm-rounds", "--workers",    "--max-runtime",
    "--timeout",   "--wasm",   "--json-out",       "--max-rss-mb",
};

fn isValued(name: []const u8) bool {
    for (valued) |v| {
        if (std.mem.eql(u8, v, name)) return true;
    }
    return false;
}

fn isOption(arg: []const u8) bool {
    return std.mem.startsWith(u8, arg, "-") and arg.len > 1 and !std.ascii.isDigit(arg[1]);
}

/// Parse `argv` (without the program name). On `error.Usage`, `why` holds the message.
pub fn parse(a: Allocator, argv: []const []const u8, why: *[]const u8) ParseError!Opts {
    var o: Opts = .{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (!std.mem.startsWith(u8, arg, "-")) {
            return bad(a, why, "unrecognized arguments: {s}", .{arg});
        }
        const eq = std.mem.indexOfScalar(u8, arg, '=');
        const name = if (eq) |at| arg[0..at] else arg;
        if (switchOf(name)) |id| {
            if (eq != null) return bad(a, why, "argument {s}: ignored explicit argument", .{name});
            setSwitch(&o, id);
            continue;
        }
        if (std.mem.eql(u8, name, "--diff-baseline")) {
            if (eq != null or i + 2 >= argv.len or isOption(argv[i + 1]) or isOption(argv[i + 2])) {
                return bad(a, why, "argument --diff-baseline: expected 2 arguments", .{});
            }
            o.diff_baseline = .{ argv[i + 1], argv[i + 2] };
            i += 2;
            continue;
        }
        if (!isValued(name)) return bad(a, why, "unrecognized arguments: {s}", .{name});
        if (eq) |at| {
            try setValued(a, why, &o, name, arg[at + 1 ..]);
            continue;
        }
        if (i + 1 >= argv.len or isOption(argv[i + 1])) {
            return bad(a, why, "argument {s}: expected one argument", .{name});
        }
        i += 1;
        try setValued(a, why, &o, name, argv[i]);
    }
    return o;
}

fn expectUsage(argv: []const []const u8, want_in_why: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    try std.testing.expectError(error.Usage, parse(arena.allocator(), argv, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, want_in_why) != null);
}

test "defaults match the Python gate" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const o = try parse(arena.allocator(), &.{}, &why);
    try std.testing.expectEqual(Tier.canary, o.tier);
    try std.testing.expectEqual(@as(u32, 5), o.confirm_rounds);
    try std.testing.expectEqual(@as(u32, 1), o.workers);
    try std.testing.expectEqual(@as(f64, 120.0), o.timeout);
    try std.testing.expectEqualStrings("00:01:00", o.max_runtime);
    try std.testing.expect(o.rounds == null and o.bin == null and !o.allow_fetch);
    try std.testing.expect(!o.no_baseline and !o.allow_new_cases);
}

test "no-baseline and allow-new-cases switches parse and reject explicit args" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const o = try parse(arena.allocator(), &.{ "--no-baseline", "--allow-new-cases" }, &why);
    try std.testing.expect(o.no_baseline);
    try std.testing.expect(o.allow_new_cases);
    try expectUsage(&.{"--no-baseline=yes"}, "ignored explicit argument");
    try expectUsage(&.{"--allow-new-cases=yes"}, "ignored explicit argument");
}

test "every option form parses, including --opt=value and --diff-baseline" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const argv = [_][]const u8{
        "--tier",          "dst-sentinel", "--bin=/x/ttla", "--holdout-only", "--structural-only",
        "--rounds",        "4",            "--workers=8",   "--timeout",      "2.5",
        "--max-rss-mb",    "512",          "--wasm",        "a.wasm",         "--allow-fetch",
        "--perf-stat",     "--json-out",   "r.json",        "--max-runtime",  "00:02:00",
        "--diff-baseline", "b.json",       "c.json",
    };
    const o = try parse(arena.allocator(), &argv, &why);
    try std.testing.expectEqual(Tier.dst_sentinel, o.tier);
    try std.testing.expectEqualStrings("/x/ttla", o.bin.?);
    try std.testing.expect(o.holdout_only and o.structural_only and o.allow_fetch and o.perf_stat);
    try std.testing.expectEqual(@as(?u32, 4), o.rounds);
    try std.testing.expectEqual(@as(u32, 8), o.workers);
    try std.testing.expectEqual(@as(f64, 2.5), o.timeout);
    try std.testing.expectEqual(@as(?f64, 512.0), o.max_rss_mb);
    try std.testing.expectEqualStrings("a.wasm", o.wasm.?);
    try std.testing.expectEqualStrings("00:02:00", o.max_runtime);
    try std.testing.expectEqualStrings("c.json", o.diff_baseline.?[1]);
}

test "bad arguments are usage errors, never traps" {
    try expectUsage(&.{"--nope"}, "unrecognized");
    try expectUsage(&.{"stray"}, "unrecognized");
    try expectUsage(&.{"--tier"}, "expected one argument");
    try expectUsage(&.{ "--tier", "everything" }, "invalid choice");
    try expectUsage(&.{ "--workers", "many" }, "invalid int");
    try expectUsage(&.{ "--workers", "0" }, "at least 1");
    try expectUsage(&.{ "--rounds", "-3" }, "invalid int");
    try expectUsage(&.{ "--timeout", "nan" }, "finite");
    try expectUsage(&.{ "--timeout", "inf" }, "finite");
    try expectUsage(&.{ "--max-rss-mb", "0" }, "finite");
    try expectUsage(&.{ "--diff-baseline", "only-one.json" }, "expected 2 arguments");
    try expectUsage(&.{"--allow-fetch=yes"}, "ignored explicit argument");
    try expectUsage(&.{ "--bin", "--base" }, "expected one argument");
}
