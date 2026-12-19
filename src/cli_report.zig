//! TLC-compatible text report writer for check results.

const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const version = build_options.version;
const cli_env = @import("cli_env.zig");
const cli_opts = @import("cli_opts.zig");

const RunEnv = cli_env.RunEnv;
const now_timestamp = cli_env.now_timestamp;
const write_commas = cli_env.write_commas;
const write_duration = cli_env.write_duration;
const write_probability = cli_env.write_probability;
const CliOptions = cli_opts.CliOptions;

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

/// The banner and `Starting...` line that open a text-mode run (nothing under `--json`).
pub fn write_starting(
    env: RunEnv,
    opts: *const CliOptions,
    rep: Reporter,
    ts_buf: *[19]u8,
) std.Io.Writer.Error!void {
    assert(opts.workers >= 1);
    assert(env.cpu_count >= 1);
    if (opts.json) return;
    try write_header(rep, opts.workers, env.cpu_count);
    const started = now_timestamp(env, ts_buf);
    try rep.msg(2185, Reporter.cls_none, "Starting... ({s})", .{started});
    try rep.w.flush();
}

/// The closing `Finished in <duration> at (<timestamp>)` line.
pub fn write_finished(
    rep: Reporter,
    elapsed_ms: u64,
    tool: bool,
    ts: []const u8,
) std.Io.Writer.Error!void {
    assert(ts.len > 0);
    assert(elapsed_ms < 1 << 50);
    try rep.begin(2186, Reporter.cls_none);
    try rep.w.writeAll("Finished in ");
    try write_duration(rep.w, elapsed_ms, tool);
    try rep.w.print(" at ({s})", .{ts});
    try rep.end(2186);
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

pub fn write_por_notice(rep: Reporter, res: *const types.CheckResult) std.Io.Writer.Error!void {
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

pub fn write_auto_sym_notice(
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

pub fn write_symbolic_notice(
    rep: Reporter,
    res: *const types.CheckResult,
) std.Io.Writer.Error!void {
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
