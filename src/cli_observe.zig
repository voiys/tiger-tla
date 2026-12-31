//! The `ttla observe` subcommand (Issue #28: observability sufficiency analysis).

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const cli_env = @import("cli_env.zig");
const cli_opts = @import("cli_opts.zig");
const cli_parse = @import("cli_parse.zig");
const cli_trace = @import("cli_trace.zig");

const Allocator = std.mem.Allocator;
const RunEnv = cli_env.RunEnv;
const SpecPaths = cli_opts.SpecPaths;
const exit_usage = cli_opts.exit_usage;
const resolve_paths = cli_opts.resolve_paths;
const is_one_of = cli_parse.is_one_of;
const merge_library_dirs = cli_parse.merge_library_dirs;
const trace_observe = tiger_tla.trace_observe;

const observe_usage =
    \\Usage: ttla observe [options] SPEC[.tla]
    \\
    \\Analyze whether a log schema exposes protocol bugs and synthesize minimal loggable fields.
    \\
    \\  -config FILE                  legal specification .cfg (default: SPEC.cfg)
    \\  --schema FIELDS               current logged fields, comma-separated (repeatable)
    \\  --loggable-fields FIELDS      allowlist of capturable fields at logging site (repeatable)
    \\  --bad-trace FILE              buggy execution NDJSON trace (repeatable)
    \\  --fault-cfg FILE              fault-injected .cfg to auto-generate bad trace (repeatable)
    \\  --legal-trace FILE            held-out legal NDJSON trace to keep accepted (repeatable)
    \\  --on-change FIELD             sample traces at lines where FIELD changes (e.g. dbWrites)
    \\  --max-add N                   max additional fields to search (default: 3, max: 6)
    \\  --max-hidden-steps N          hidden BFS steps allowed between log lines (default: 0)
    \\  --keep-actions                preserve "action"/"args" hints during projection
    \\  --state-limit N               max frontier states per trace replay (default: 100000)
    \\  -I DIR, -DTLA-Library=DIRS    additional module library directories
    \\  -json                         emit machine-readable JSON report
    \\
;

const ParsedObserve = struct {
    spec: ?[]const u8 = null,
    config: ?[]const u8 = null,
    on_change: ?[]const u8 = null,
    help: bool = false,
    opts: trace_observe.ObserveOptions = .{},
    schema: std.ArrayList([]const u8) = .empty,
    loggable: std.ArrayList([]const u8) = .empty,
    has_loggable: bool = false,
    bad_paths: std.ArrayList([]const u8) = .empty,
    fault_cfgs: std.ArrayList([]const u8) = .empty,
    legal_paths: std.ArrayList([]const u8) = .empty,
    lib_dirs: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *ParsedObserve, gpa: Allocator) void {
        assert(self.schema.items.len <= 1024);
        assert(self.loggable.items.len <= 1024);
        self.schema.deinit(gpa);
        self.loggable.deinit(gpa);
        self.bad_paths.deinit(gpa);
        self.fault_cfgs.deinit(gpa);
        self.legal_paths.deinit(gpa);
        self.lib_dirs.deinit(gpa);
    }
};

fn append_csv_fields(
    gpa: Allocator,
    list: *std.ArrayList([]const u8),
    csv: []const u8,
) Allocator.Error!void {
    assert(list.items.len <= 1024);
    assert(csv.len <= 64 * 1024);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (trimmed.len > 0) try list.append(gpa, trimmed);
    }
}

const FlagRes = union(enum) {
    handled,
    not_matched,
    err: u8,
};

fn parse_observe_args(
    gpa: Allocator,
    argv: []const []const u8,
    out: *ParsedObserve,
    w: *std.Io.Writer,
) !?u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(out.spec == null);
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (is_one_of(arg, &.{ "--help", "-help", "-h" })) {
            out.help = true;
            return null;
        } else if (is_one_of(arg, &.{ "-json", "--json" })) {
            out.opts.json_output = true;
        } else if (std.mem.eql(u8, arg, "--keep-actions")) {
            out.opts.keep_actions = true;
        } else switch (try parse_value_flag(gpa, argv, &i, out, w)) {
            .handled => {},
            .err => |rc| return rc,
            .not_matched => if (arg.len > 0 and arg[0] == '-') {
                try w.print(
                    "Error: unsupported observe option {s}\n{s}",
                    .{ arg, observe_usage },
                );
                return exit_usage;
            } else if (out.spec == null) {
                out.spec = arg;
            } else {
                try w.print("Error: more than one input file: {s}\n", .{arg});
                return exit_usage;
            },
        }
    }
    return null;
}

fn next_val(
    argv: []const []const u8,
    idx: *usize,
    flag: []const u8,
    w: *std.Io.Writer,
) !?[]const u8 {
    assert(idx.* < argv.len);
    assert(flag.len > 0);
    if (idx.* + 1 >= argv.len) {
        try w.print("Error: missing value for {s}\n", .{flag});
        return null;
    }
    idx.* += 1;
    return argv[idx.*];
}

fn parse_value_flag(
    gpa: Allocator,
    argv: []const []const u8,
    idx: *usize,
    out: *ParsedObserve,
    w: *std.Io.Writer,
) !FlagRes {
    assert(idx.* < argv.len);
    const arg = argv[idx.*];
    assert(arg.len <= std.math.maxInt(u32));
    if (is_one_of(arg, &.{ "-config", "--config" })) {
        out.config = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
    } else if (std.mem.eql(u8, arg, "--schema")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        try append_csv_fields(gpa, &out.schema, v);
    } else if (std.mem.eql(u8, arg, "--loggable-fields")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        out.has_loggable = true;
        try append_csv_fields(gpa, &out.loggable, v);
    } else if (std.mem.eql(u8, arg, "--bad-trace")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        try out.bad_paths.append(gpa, v);
    } else if (std.mem.eql(u8, arg, "--fault-cfg")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        try out.fault_cfgs.append(gpa, v);
    } else if (std.mem.eql(u8, arg, "--legal-trace")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        try out.legal_paths.append(gpa, v);
    } else if (std.mem.eql(u8, arg, "--on-change")) {
        out.on_change = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
    } else if (std.mem.eql(u8, arg, "-I")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        try out.lib_dirs.append(gpa, v);
    } else if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
        try append_csv_fields(gpa, &out.lib_dirs, arg["-DTLA-Library=".len..]);
    } else {
        return parse_num_flag(argv, idx, out, w);
    }
    return .handled;
}

fn parse_num_flag(
    argv: []const []const u8,
    idx: *usize,
    out: *ParsedObserve,
    w: *std.Io.Writer,
) !FlagRes {
    assert(idx.* < argv.len);
    const arg = argv[idx.*];
    assert(arg.len <= std.math.maxInt(u32));
    if (std.mem.eql(u8, arg, "--max-add")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        out.opts.max_add = std.fmt.parseInt(u32, v, 10) catch {
            try w.print("Error: numeric value required for {s}: {s}\n", .{ arg, v });
            return .{ .err = exit_usage };
        };
    } else if (std.mem.eql(u8, arg, "--max-hidden-steps")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        out.opts.trace_opts.max_hidden_steps = std.fmt.parseInt(u32, v, 10) catch {
            try w.print("Error: numeric value required for {s}: {s}\n", .{ arg, v });
            return .{ .err = exit_usage };
        };
    } else if (std.mem.eql(u8, arg, "--state-limit")) {
        const v = (try next_val(argv, idx, arg, w)) orelse return .{ .err = exit_usage };
        const n = std.fmt.parseInt(u32, v, 10) catch {
            try w.print("Error: numeric value required for {s}: {s}\n", .{ arg, v });
            return .{ .err = exit_usage };
        };
        if (n == 0) {
            try w.writeAll("Error: --state-limit must be >= 1\n");
            return .{ .err = exit_usage };
        }
        out.opts.trace_opts.state_limit = n;
        out.opts.trace_opts.hidden_state_limit = n;
    } else {
        return .not_matched;
    }
    return .handled;
}

const LoadedTraces = struct {
    bad_bufs: std.ArrayList([]u8) = .empty,
    bad_views: std.ArrayList([]const u8) = .empty,
    bad_labels: std.ArrayList([]const u8) = .empty,
    legal_bufs: std.ArrayList([]u8) = .empty,
    legal_views: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *LoadedTraces, gpa: Allocator) void {
        assert(self.bad_bufs.items.len == self.bad_views.items.len);
        assert(self.legal_bufs.items.len == self.legal_views.items.len);
        for (self.bad_bufs.items) |b| gpa.free(b);
        for (self.legal_bufs.items) |b| gpa.free(b);
        self.bad_bufs.deinit(gpa);
        self.bad_views.deinit(gpa);
        self.bad_labels.deinit(gpa);
        self.legal_bufs.deinit(gpa);
        self.legal_views.deinit(gpa);
    }
};

fn maybe_sample_on_change(
    gpa: Allocator,
    raw: []u8,
    on_change: ?[]const u8,
) ![]u8 {
    assert(raw.len <= 64 * 1024 * 1024);
    const field = on_change orelse return raw;
    assert(field.len > 0);
    defer gpa.free(raw);
    return trace_observe.filter_ndjson_on_change(gpa, raw, field);
}

fn read_sampled_trace(
    gpa: Allocator,
    io: std.Io,
    path: []const u8,
    on_change: ?[]const u8,
    kind: []const u8,
    w: *std.Io.Writer,
) !?[]u8 {
    assert(path.len > 0);
    assert(kind.len > 0);
    const raw = cli_trace.read_trace_input(gpa, io, path) catch |err| {
        try w.print("Error: cannot read {s} trace {s}: {s}\n", .{ kind, path, @errorName(err) });
        return null;
    };
    return maybe_sample_on_change(gpa, raw, on_change) catch {
        try w.print("Error: invalid NDJSON in {s} trace {s}\n", .{ kind, path });
        return null;
    };
}

fn load_all_traces(
    gpa: Allocator,
    io: std.Io,
    p: *const ParsedObserve,
    paths: *const SpecPaths,
    libs: []const []const u8,
    lt: *LoadedTraces,
    w: *std.Io.Writer,
) !?u8 {
    assert(paths.spec_path.len > 0);
    assert(lt.bad_bufs.items.len == 0);
    for (p.bad_paths.items) |bp| {
        const sampled = (try read_sampled_trace(gpa, io, bp, p.on_change, "bad", w)) orelse
            return trace_observe.exit_parse_error;
        try lt.bad_bufs.append(gpa, sampled);
        try lt.bad_views.append(gpa, sampled);
        try lt.bad_labels.append(gpa, bp);
    }
    for (p.fault_cfgs.items) |fc| {
        const gen = try tiger_tla.pipeline.generate_violation_ndjson_file(
            gpa,
            io,
            paths.spec_path,
            fc,
            libs,
        );
        switch (gen) {
            .ok => |nd| {
                const sampled = maybe_sample_on_change(gpa, nd, p.on_change) catch {
                    try w.print("Error: failed sampling fault trace from {s}\n", .{fc});
                    return trace_observe.exit_runtime_error;
                };
                try lt.bad_bufs.append(gpa, sampled);
                try lt.bad_views.append(gpa, sampled);
                try lt.bad_labels.append(gpa, fc);
            },
            .err => |e| {
                defer gpa.free(e.message);
                try w.print("Error: fault config {s}: {s}\n", .{ fc, e.message });
                return e.exit_code;
            },
        }
    }
    for (p.legal_paths.items) |lp| {
        const sampled = (try read_sampled_trace(gpa, io, lp, p.on_change, "legal", w)) orelse
            return trace_observe.exit_parse_error;
        try lt.legal_bufs.append(gpa, sampled);
        try lt.legal_views.append(gpa, sampled);
    }
    return null;
}

pub fn run_observe_cli(
    gpa: Allocator,
    env: RunEnv,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(env.cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    var parsed: ParsedObserve = .{};
    defer if (!env.skip_teardown) parsed.deinit(gpa);
    if (try parse_observe_args(gpa, argv, &parsed, w)) |rc| return rc;
    if (parsed.help) {
        try w.writeAll(observe_usage);
        return 0;
    }
    const spec_arg = parsed.spec orelse {
        try w.print("Error: missing input TLA+ module.\n{s}", .{observe_usage});
        return exit_usage;
    };
    var paths = try resolve_paths(gpa, spec_arg, parsed.config);
    defer if (!env.skip_teardown) paths.deinit(gpa);
    const libs = try merge_library_dirs(gpa, parsed.lib_dirs.items, env.env_library_dirs);
    defer if (!env.skip_teardown) gpa.free(libs);

    var lt: LoadedTraces = .{};
    defer if (!env.skip_teardown) lt.deinit(gpa);
    if (try load_all_traces(gpa, env.io, &parsed, &paths, libs, &lt, w)) |rc| return rc;

    parsed.opts.base_schema = parsed.schema.items;
    parsed.opts.loggable_fields = if (parsed.has_loggable) parsed.loggable.items else null;
    var res = try tiger_tla.pipeline.observe_file(
        gpa,
        env.io,
        paths.spec_path,
        paths.config_path,
        libs,
        lt.bad_views.items,
        lt.bad_labels.items,
        lt.legal_views.items,
        parsed.opts,
    );
    defer if (!env.skip_teardown) res.deinit(gpa);
    const text = try trace_observe.format_result(gpa, &res, parsed.opts);
    defer if (!env.skip_teardown) gpa.free(text);
    try w.writeAll(text);
    if (text.len > 0 and text[text.len - 1] != '\n') try w.writeByte('\n');
    return res.exit_code;
}

test "cli_observe: LeaseFence pilot synthesizes minimal loggable fields" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const spec_path = "examples/competitors/fasttlc/benchmarks/ci_suite/LeaseFence.tla";

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const legal_cfg =
        \\INIT Init
        \\NEXT Next
        \\CONSTANTS
        \\  Workers = {"w1", "w2"}
        \\  NoWorker = "none"
        \\  MaxEpoch = 3
        \\  MaxWrites = 2
        \\  CheckWriteFence = TRUE
        \\  CheckWakeStopFence = TRUE
        \\  AllowStaleEpoch = FALSE
        \\  DropReleaseGuard = FALSE
        \\  AllowDeadlock = FALSE
        \\  AllowTypeOverflow = FALSE
        \\INVARIANTS
        \\  TypeOK
        \\  NoSplitBrainWrite
        \\  WakeStopConsistency
        \\  MonotonicDbEpoch
        \\  ReleaseOnlyByOwner
        \\
    ;
    const no_fence_cfg =
        \\INIT Init
        \\NEXT Next
        \\CONSTANTS
        \\  Workers = {"w1", "w2"}
        \\  NoWorker = "none"
        \\  MaxEpoch = 3
        \\  MaxWrites = 2
        \\  CheckWriteFence = FALSE
        \\  CheckWakeStopFence = TRUE
        \\  AllowStaleEpoch = FALSE
        \\  DropReleaseGuard = FALSE
        \\  AllowDeadlock = FALSE
        \\  AllowTypeOverflow = FALSE
        \\INVARIANTS
        \\  TypeOK
        \\  NoSplitBrainWrite
        \\  MonotonicDbEpoch
        \\
    ;
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "legal.cfg", .data = legal_cfg });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "no_fence.cfg", .data = no_fence_cfg });

    // Stale write after newer write: w2 commits at epoch 2, stalled w1 commits stale epoch 1.
    const stale_ndjson =
        \\{"dbWrites":0,"dbOwner":"none","dbEpoch":0,"leasePhase":"idle","lastWriteLeaseEpoch":0}
        \\{"dbWrites":1,"dbOwner":"w2","dbEpoch":2,"leasePhase":"active","lastWriteLeaseEpoch":2}
        \\{"dbWrites":2,"dbOwner":"w1","dbEpoch":1,"leasePhase":"active","lastWriteLeaseEpoch":2}
        \\
    ;
    // Held-out legal retry / lease handoff: w2 commits epoch 2, w1 acquires epoch 3 and commits.
    const legal_ndjson =
        \\{"dbWrites":0,"dbOwner":"none","dbEpoch":0,"leasePhase":"idle","lastWriteLeaseEpoch":0}
        \\{"dbWrites":1,"dbOwner":"w2","dbEpoch":2,"leasePhase":"active","lastWriteLeaseEpoch":2}
        \\{"dbWrites":2,"dbOwner":"w1","dbEpoch":3,"leasePhase":"active","lastWriteLeaseEpoch":3}
        \\
    ;
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "stale.ndjson", .data = stale_ndjson });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "legal.ndjson", .data = legal_ndjson });

    var p0: [256]u8 = undefined;
    var p1: [256]u8 = undefined;
    var p2: [256]u8 = undefined;
    var p3: [256]u8 = undefined;
    const legal_cfg_p = try std.fmt.bufPrint(&p0, ".zig-cache/tmp/{s}/legal.cfg", .{
        &tmp.sub_path,
    });
    const fault_p = try std.fmt.bufPrint(&p1, ".zig-cache/tmp/{s}/no_fence.cfg", .{
        &tmp.sub_path,
    });
    const stale_p = try std.fmt.bufPrint(&p2, ".zig-cache/tmp/{s}/stale.ndjson", .{
        &tmp.sub_path,
    });
    const legal_p = try std.fmt.bufPrint(&p3, ".zig-cache/tmp/{s}/legal.ndjson", .{
        &tmp.sub_path,
    });
    const env: RunEnv = .{ .io = testing.io, .cpu_count = 1, .prog_name = "ttla" };

    // A) Stale write masquerades under [dbWrites, dbOwner]; allowlist excluding ghost variables
    //    synthesizes minimal addition ["dbEpoch"] while preserving held-out legal retry.
    {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        const rc = try run_observe_cli(gpa, env, &.{
            "-config",            legal_cfg_p,
            "--schema",           "dbWrites,dbOwner",
            "--loggable-fields",  "dbWrites,dbOwner,dbEpoch,leasePhase",
            "--bad-trace",        stale_p,
            "--legal-trace",      legal_p,
            "--max-hidden-steps", "4",
            "-json",              spec_path,
        }, &out.writer);
        const txt = out.written();
        try testing.expectEqual(trace_observe.exit_ambiguous, rc);
        try testing.expect(std.mem.indexOf(u8, txt, "\"status\":\"ambiguous_fixable\"") != null);
        try testing.expect(std.mem.indexOf(u8, txt, "\"ambiguous\":true") != null);
        const want_sets = "\"minimal_field_sets\":[[\"dbEpoch\"]]";
        const want_cand = "\"candidate_fields\":[\"dbEpoch\",\"leasePhase\"]";
        const want_rec = "\"recommended_schemas\":[[\"dbEpoch\",\"dbOwner\",\"dbWrites\"]]";
        try testing.expect(std.mem.indexOf(u8, txt, want_sets) != null);
        try testing.expect(std.mem.indexOf(u8, txt, want_cand) != null);
        try testing.expect(std.mem.indexOf(u8, txt, want_rec) != null);
    }

    // B) Synthesized schema [dbWrites, dbOwner, dbEpoch] is now sufficient (exit 0).
    {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        const rc = try run_observe_cli(gpa, env, &.{
            "-config",            legal_cfg_p,
            "--schema",           "dbWrites,dbOwner,dbEpoch",
            "--bad-trace",        stale_p,
            "--legal-trace",      legal_p,
            "--max-hidden-steps", "4",
            spec_path,
        }, &out.writer);
        const txt = out.written();
        try testing.expectEqual(trace_observe.exit_sufficient, rc);
        const want_ok = "Observability sufficiency: sufficient";
        try testing.expect(std.mem.indexOf(u8, txt, want_ok) != null);
    }

    // C) Auto-generated --fault-cfg (CheckWriteFence=FALSE, split-brain write before new owner
    //    writes) sampled at --on-change dbWrites with --keep-actions: synthesizes ["owner"]!
    {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        const rc = try run_observe_cli(gpa, env, &.{
            "-config",           legal_cfg_p,
            "--schema",          "dbWrites,dbOwner",
            "--loggable-fields", "dbWrites,dbOwner,dbEpoch,owner,leasePhase",
            "--fault-cfg",       fault_p,
            "--on-change",       "dbWrites",
            "--keep-actions",    "--max-hidden-steps",
            "4",                 "-json",
            spec_path,
        }, &out.writer);
        const txt = out.written();
        try testing.expectEqual(trace_observe.exit_ambiguous, rc);
        try testing.expect(std.mem.indexOf(u8, txt, "\"status\":\"ambiguous_fixable\"") != null);
        const want_owner = "\"minimal_field_sets\":[[\"owner\"]]";
        try testing.expect(std.mem.indexOf(u8, txt, want_owner) != null);
    }
}
