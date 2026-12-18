//! Shared spec + config file loader and state-diff trace formatter for `btor2.zig` and
//! `portfolio.zig`.
//!
//! Keeps `error.OutOfMemory` visible on every failure path while returning phase-tagged,
//! caller-owned diagnostic messages for parse/IO/config errors. Intentionally avoids pulling in
//! the top-level checking pipeline so callers stay lightweight and cycle-free.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const simulate = @import("simulate.zig");
const module_loader = @import("module_loader.zig");
const cfg_parser = @import("cfg_parser.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;

pub const max_cfg_bytes: usize = 1 << 20;

pub const LoadPhase = enum(u8) {
    load_spec,
    read_cfg,
    parse_cfg,
};

pub const LoadFailure = struct {
    phase: LoadPhase,
    message: []u8,
};

pub const LoadedFiles = struct {
    loaded: module_loader.Loaded,
    cfg_text: []u8,

    pub fn deinit(self: *LoadedFiles, gpa: Allocator) void {
        assert(self.cfg_text.len <= max_cfg_bytes);
        assert(self.loaded.root < invalid);
        gpa.free(self.cfg_text);
        self.loaded.deinit(gpa);
    }
};

pub const LoadOutcome = union(enum) {
    ok: LoadedFiles,
    fail: LoadFailure,
};

/// Loads `spec_path` (with `library_dirs`) and reads its companion `.cfg` (or `cfg_path_opt`).
/// When `cfg_out` is non-null, parses the config into `cfg_out` before returning.
/// Always forwards `error.OutOfMemory`; non-OOM failures come back in `.fail`.
pub fn load_spec_and_cfg(
    gpa: Allocator,
    io: std.Io,
    strings: *intern.StringPool,
    store: *ast.AstStore,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    library_dirs: []const []const u8,
    cfg_out: ?*ast.CfgSpec,
) error{OutOfMemory}!LoadOutcome {
    assert(spec_path.len > 0);
    assert(library_dirs.len < invalid);
    var loaded: module_loader.Loaded = undefined;
    var diag: module_loader.LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    module_loader.load_diag_opts(
        gpa,
        io,
        strings,
        store,
        spec_path,
        &loaded,
        &diag,
        .{ .library_dirs = library_dirs },
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(gpa, "Failed to load {s}: {s}", .{
            spec_path, @errorName(err),
        });
        return .{ .fail = .{ .phase = .load_spec, .message = msg } };
    };
    errdefer loaded.deinit(gpa);
    const cfg_res = try read_spec_cfg(gpa, io, spec_path, cfg_path_opt);
    const cfg_text = switch (cfg_res) {
        .ok => |ok| ok.text,
        .fail => |fail| {
            loaded.deinit(gpa);
            return .{ .fail = fail };
        },
    };
    const cfg_path_owned = cfg_res.ok.path;
    defer gpa.free(cfg_path_owned);
    errdefer gpa.free(cfg_text);
    if (cfg_out) |out| {
        cfg_parser.parse(gpa, strings, cfg_text, out) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(gpa, "Failed to parse config {s}: {s}", .{
                cfg_path_owned, @errorName(err),
            });
            gpa.free(cfg_text);
            loaded.deinit(gpa);
            return .{ .fail = .{ .phase = .parse_cfg, .message = msg } };
        };
    }
    return .{ .ok = .{ .loaded = loaded, .cfg_text = cfg_text } };
}

const CfgReadOk = struct {
    text: []u8,
    path: []u8,
};

const CfgReadOutcome = union(enum) {
    ok: CfgReadOk,
    fail: LoadFailure,
};

fn read_spec_cfg(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
) error{OutOfMemory}!CfgReadOutcome {
    assert(spec_path.len > 0);
    assert(cfg_path_opt == null or cfg_path_opt.?.len > 0);
    const owned_cp = if (cfg_path_opt) |p|
        try gpa.dupe(u8, p)
    else if (std.mem.endsWith(u8, spec_path, ".tla"))
        try std.mem.concat(gpa, u8, &.{ spec_path[0 .. spec_path.len - 4], ".cfg" })
    else
        try std.mem.concat(gpa, u8, &.{ spec_path, ".cfg" });
    errdefer gpa.free(owned_cp);
    const lim: std.Io.Limit = .limited(max_cfg_bytes);
    const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, owned_cp, gpa, lim) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(gpa, "Failed to read config {s}: {s}", .{
            owned_cp, @errorName(err),
        });
        gpa.free(owned_cp);
        return .{ .fail = .{ .phase = .read_cfg, .message = msg } };
    };
    return .{ .ok = .{ .text = cfg_text, .path = owned_cp } };
}

/// Formats a verified state/action trace into caller-owned text using `simulate.write_state_diff`.
pub fn format_trace_text(
    gpa: Allocator,
    env: *ModelEnv,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    diff_trace: bool,
) error{OutOfMemory}![]u8 {
    const n = env.var_count();
    assert(trace_acts.len >= 1);
    assert(trace_rows.len == trace_acts.len * n);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    for (0..trace_acts.len) |k| {
        const r = trace_rows[k * n .. (k + 1) * n];
        const nxt: ?[]const ValueId = if (k + 1 < trace_acts.len)
            trace_rows[(k + 1) * n .. (k + 2) * n]
        else
            null;
        const prev: ?[]const ValueId = if (diff_trace and k > 0)
            trace_rows[(k - 1) * n .. k * n]
        else
            null;
        try simulate.write_state_diff(gpa, env, &buf, k + 1, trace_acts[k], r, nxt, prev);
    }
    return buf.toOwnedSlice(gpa);
}
