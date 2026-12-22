//! TLAPS-Bench-style conformance runner for `ttla` (pure Zig 0.17.1, zero dependencies).
//! Usage: zig run tools/conformance/run.zig -- [--bin ./zig-out/bin/ttla]
//!        [--manifest tools/conformance/manifest.json] [--tag TAG]

const std = @import("std");
const assert = std.debug.assert;

const Allocator = std.mem.Allocator;

const Case = struct {
    id: []const u8,
    spec: []const u8,
    cfg: []const u8,
    mode: []const u8 = "check",
    expected_status: []const u8,
    distinct_states: u64 = 0,
    depth: u32 = 0,
    tags: []const []const u8 = &.{},
};

const Manifest = struct {
    schema: []const u8,
    suite: []const u8,
    cases: []const Case,
};

const CheckLine = struct {
    status: []const u8,
    distinct: u64 = 0,
    depth: u32 = 0,
};

const Args = struct {
    bin: []const u8 = "./zig-out/bin/ttla",
    manifest: []const u8 = "tools/conformance/manifest.json",
    tag: []const u8 = "",
};

fn parse_args(gpa: Allocator, init: std.process.Init.Minimal) !Args {
    var out: Args = .{};
    var it = try std.process.Args.Iterator.initAllocator(init.args, gpa);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--bin")) {
            out.bin = it.next() orelse return error.MissingBinArg;
        } else if (std.mem.eql(u8, arg, "--manifest")) {
            out.manifest = it.next() orelse return error.MissingManifestArg;
        } else if (std.mem.eql(u8, arg, "--tag")) {
            out.tag = it.next() orelse return error.MissingTagArg;
        } else {
            return error.UnknownArg;
        }
    }
    assert(out.bin.len > 0);
    assert(out.manifest.len > 0);
    return out;
}

fn has_tag(tags: []const []const u8, want: []const u8) bool {
    assert(tags.len <= 64);
    assert(want.len > 0);
    for (tags) |t| {
        if (std.mem.eql(u8, t, want)) return true;
    }
    return false;
}

fn last_json_line(text: []const u8) ?[]const u8 {
    assert(text.len <= 16 * 1024 * 1024);
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return null;
    const idx = std.mem.lastIndexOfScalar(u8, trimmed, '\n');
    const line = if (idx) |i| trimmed[i + 1 ..] else trimmed;
    assert(line.len <= trimmed.len);
    return if (line.len > 0 and line[0] == '{') line else null;
}

fn prepare_pcal(
    gpa: Allocator,
    io: std.Io,
    bin: []const u8,
    case: Case,
    tmp_dir: []const u8,
) !?[]u8 {
    assert(bin.len > 0);
    assert(tmp_dir.len > 0);
    const pcal_res = try std.process.run(gpa, io, .{
        .argv = &.{ bin, "pcal", "-nocfg", "-stdout", case.spec },
        .timeout = .{ .duration = .{ .raw = .fromSeconds(60), .clock = .awake } },
    });
    defer gpa.free(pcal_res.stdout);
    defer gpa.free(pcal_res.stderr);
    if (pcal_res.term != .exited or pcal_res.term.exited != 0) {
        std.debug.print("FAIL {s}: pcal failed: {s}\n", .{ case.id, pcal_res.stderr });
        return null;
    }
    const base = std.fs.path.basename(case.spec);
    const dst = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ tmp_dir, base });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dst, .data = pcal_res.stdout });
    return dst;
}

fn run_case(
    gpa: Allocator,
    io: std.Io,
    bin: []const u8,
    case: Case,
    tmp_dir: []const u8,
) !bool {
    assert(bin.len > 0);
    assert(case.id.len > 0);
    var run_spec = case.spec;
    var pcal_out_path: ?[]u8 = null;
    defer if (pcal_out_path) |p| gpa.free(p);

    if (std.mem.eql(u8, case.mode, "pcal_check")) {
        pcal_out_path = (try prepare_pcal(gpa, io, bin, case, tmp_dir)) orelse return false;
        run_spec = pcal_out_path.?;
    }

    const res = try std.process.run(gpa, io, .{
        .argv = &.{ bin, "-workers", "1", "-json", "-config", case.cfg, run_spec },
        .timeout = .{ .duration = .{ .raw = .fromSeconds(120), .clock = .awake } },
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);

    const line = last_json_line(res.stdout) orelse {
        std.debug.print("FAIL {s}: non-JSON output: {s}\n", .{ case.id, res.stderr });
        return false;
    };
    const parsed = try std.json.parseFromSlice(CheckLine, gpa, line, .{
        .ignore_unknown_fields = true,
    });
    defer parsed.deinit();
    const got = parsed.value;
    const status_ok = std.mem.eql(u8, got.status, case.expected_status);
    const dist_ok = case.distinct_states == 0 or got.distinct == case.distinct_states;
    const depth_ok = case.depth == 0 or got.depth == case.depth;
    if (status_ok and dist_ok and depth_ok) {
        std.debug.print(
            "PASS {s}: status={s} distinct={d} depth={d}\n",
            .{ case.id, got.status, got.distinct, got.depth },
        );
        return true;
    }
    std.debug.print(
        "FAIL {s}: got(status={s}, distinct={d}, depth={d}) " ++
            "exp(status={s}, distinct={d}, depth={d})\n",
        .{
            case.id,
            got.status,
            got.distinct,
            got.depth,
            case.expected_status,
            case.distinct_states,
            case.depth,
        },
    );
    return false;
}

pub fn main(init: std.process.Init.Minimal) !void {
    var io_threaded: std.Io.Threaded = .init(std.heap.smp_allocator, .{
        .environ = init.environ,
    });
    defer io_threaded.deinit();
    const io = io_threaded.io();
    var arena = std.heap.ArenaAllocator.init(std.heap.smp_allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    const args = try parse_args(gpa, init);
    assert(args.bin.len > 0);
    const manifest_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        args.manifest,
        gpa,
        .limited(4 * 1024 * 1024),
    );
    const parsed = try std.json.parseFromSlice(Manifest, gpa, manifest_bytes, .{
        .ignore_unknown_fields = true,
    });
    const tmp_dir = ".zig-cache/conformance-tmp";
    std.Io.Dir.cwd().createDir(io, tmp_dir, .default_dir) catch |err| switch (err) {
        error.PathAlreadyExists => {},
        else => return err,
    };
    defer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};

    var passed: u32 = 0;
    var failed: u32 = 0;
    for (parsed.value.cases) |c| {
        if (args.tag.len > 0 and !has_tag(c.tags, args.tag)) continue;
        if (try run_case(gpa, io, args.bin, c, tmp_dir)) {
            passed += 1;
        } else {
            failed += 1;
        }
    }
    assert(passed + failed > 0);
    std.debug.print("conformance: {d}/{d} passed\n", .{ passed, passed + failed });
    if (failed > 0) return error.ConformanceFailed;
}
