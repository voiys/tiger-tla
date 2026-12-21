//! tiger-tla multi-front anti-regression gate (Zig port of `tools/perf_gate.py`).
//!
//! Rings: canary (12 in-repo holdout specs + ColdStartMicro batch + 11 Arena models), arena
//! (all official tlaplus/Examples models), wild (pinned external specs), gpu (Metal, fails
//! loud on silent CPU fallback), scale (1/4/8 workers) and dst-sentinel (DST throughput floor).
//!
//! Exit codes: 0 green, 1 hard regression / parity failure / fatal error, 2 warnings only
//! (usage errors also exit 2).

const cli = @import("cli.zig");
const gates = @import("gates.zig");
const proc = @import("proc.zig");
const std = @import("std");

const root_env = "TTLA_GATE_ROOT";
const root_marker = "bench/holdout/holdout.json";
const max_depth: usize = 256;

/// Repo root: `$TTLA_GATE_ROOT`, else the nearest ancestor of the cwd holding the marker.
fn findRoot(ctx: *const proc.Ctx) ![]const u8 {
    if (ctx.environ.get(root_env)) |forced| {
        if (!std.fs.path.isAbsolute(forced)) {
            return proc.fatal(ctx, "{s} must be an absolute path, got '{s}'", .{
                root_env, forced,
            });
        }
        return std.mem.trimEnd(u8, forced, "/");
    }
    var dir: []const u8 = try std.process.currentPathAlloc(ctx.io, ctx.a);
    var depth: usize = 0;
    while (depth < max_depth) : (depth += 1) {
        const probe = try std.fs.path.join(ctx.a, &.{ dir, root_marker });
        if (try proc.exists(ctx, probe)) return dir;
        dir = std.fs.path.dirname(dir) orelse break;
    }
    return proc.fatal(ctx, "repo root not found (no {s} above the cwd); set {s}", .{
        root_marker, root_env,
    });
}

fn usageError(ctx: *const proc.Ctx, why: []const u8) !noreturn {
    try proc.errLine(ctx, "perf_gate: error: {s}\n{s}", .{ why, cli.usage });
    std.process.exit(2);
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const raw_args = try init.minimal.args.toSlice(arena);
    const argv = try arena.alloc([]const u8, raw_args.len);
    for (raw_args, argv) |src, *dst| dst.* = src;
    var ctx: proc.Ctx = .{
        .a = arena,
        .gpa = init.gpa,
        .io = init.io,
        .environ = init.environ_map,
        .root = "",
    };
    var why: []const u8 = "";
    const opts = cli.parse(arena, if (argv.len > 0) argv[1..] else argv, &why) catch |err| {
        if (err == error.Usage) try usageError(&ctx, why);
        return err;
    };
    if (opts.help) {
        try proc.out(&ctx, "{s}", .{cli.usage});
        std.process.exit(0);
    }
    const code = run(&ctx, opts) catch |err| {
        if (err != error.Fatal) try proc.errLine(&ctx, "perf_gate: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    std.process.exit(code);
}

fn run(ctx: *proc.Ctx, opts: cli.Opts) !u8 {
    if (opts.diff_baseline == null) ctx.root = try findRoot(ctx);
    return gates.run(ctx, opts);
}

test {
    _ = @import("proc.zig");
    _ = @import("report.zig");
    _ = @import("models.zig");
    _ = @import("compare.zig");
    _ = @import("pmu.zig");
    _ = @import("sentinel.zig");
    _ = @import("scale.zig");
    _ = @import("scale_report.zig");
    _ = @import("gates.zig");
    _ = @import("cli.zig");
}
