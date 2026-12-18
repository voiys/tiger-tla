//! Shared CLI parsing, timing, and JSON/text report helpers for `mutate`, `vacuity`, and `suite`.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const json_doc = @import("json_doc.zig");

const Allocator = std.mem.Allocator;

pub const exit_usage: u8 = 1;
pub const exit_gate_failed: u8 = 24;
pub const workers_max: u32 = 1024;

/// Milliseconds since `start` (0 where there is no clock).
pub fn elapsed_ms_since(io: std.Io, start: std.Io.Timestamp) u64 {
    if (comptime builtin.target.os.tag == .freestanding) return 0;
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms < 1 << 50);
    assert(start.nanoseconds >= 0);
    return @intCast(@max(ms, 0));
}

/// Command-line state every `ttla` quality subcommand (`mutate`, `quality`, `suite`) shares.
pub const CliBase = struct {
    /// The one positional argument (a spec or a suite manifest).
    positional: ?[]const u8 = null,
    help: bool = false,
    lib_dirs: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *CliBase, gpa: Allocator) void {
        assert(self.lib_dirs.items.len <= 256);
        assert(self.positional == null or self.positional.?.len > 0);
        self.lib_dirs.deinit(gpa);
    }
};

/// What a subcommand says to the user.
pub const CliText = struct {
    usage: []const u8,
    /// Printed (followed by the usage) when the positional argument is missing.
    missing: []const u8,
    /// Printed for an empty positional argument; null: fail without a message.
    empty_positional: ?[]const u8 = null,
};

/// Parses `argv` into `cli`, whose type has a `base: CliBase`, `fn parse_flag(*Cli, arg) bool`
/// for flags without a value and `fn parse_valued(*Cli, gpa, cpu_count, arg, val, w) !bool` for
/// options with one. Returns the exit code when the command is already decided (help, bad
/// usage, missing positional), or null when `cli.base.positional` is ready to run.
pub fn start_cli(
    comptime Cli: type,
    gpa: Allocator,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
    cli: *Cli,
    text: CliText,
) !?u8 {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    for (env_libs) |d| try cli.base.lib_dirs.append(gpa, d);
    if (!try parse_cli_argv(Cli, gpa, cpu_count, argv, cli, w, text)) return exit_usage;
    if (cli.base.help) {
        try w.writeAll(text.usage);
        return 0;
    }
    if (cli.base.positional == null) {
        try w.writeAll(text.missing);
        try w.writeAll(text.usage);
        return exit_usage;
    }
    return null;
}

/// Shared entrypoint for `mutate`, `quality`, and `suite` CLI drivers.
pub fn run_tool_cli(
    comptime Cli: type,
    gpa: Allocator,
    io: std.Io,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
    text: CliText,
    comptime run_fn: anytype,
) !u8 {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    var cli: Cli = .{};
    defer cli.deinit(gpa);
    if (try start_cli(Cli, gpa, cpu_count, env_libs, argv, w, &cli, text)) |code| return code;
    assert(cli.base.positional != null);
    return run_fn(&cli, gpa, io, w);
}

fn parse_cli_argv(
    comptime Cli: type,
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    out: *Cli,
    w: *std.Io.Writer,
    text: CliText,
) !bool {
    assert(cpu_count >= 1);
    assert(out.base.positional == null);
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            out.base.help = true;
            return true;
        } else if (std.mem.eql(u8, arg, "-json") or std.mem.eql(u8, arg, "--json")) {
            out.opts.json_output = true;
        } else if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
            try append_lib_list(gpa, &out.base.lib_dirs, arg["-DTLA-Library=".len..]);
        } else if (out.parse_flag(arg)) {
            continue;
        } else if (arg.len > 0 and arg[0] == '-') {
            if (!try parse_valued_cli(Cli, gpa, cpu_count, argv, &i, out, w)) return false;
        } else if (out.base.positional == null) {
            if (arg.len == 0) {
                if (text.empty_positional) |msg| try w.writeAll(msg);
                return false;
            }
            out.base.positional = arg;
        } else {
            try w.print("Error: unexpected extra argument {s}\n", .{arg});
            return false;
        }
    }
    return true;
}

fn parse_valued_cli(
    comptime Cli: type,
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    idx: *usize,
    out: *Cli,
    w: *std.Io.Writer,
) !bool {
    const arg = argv[idx.*];
    assert(arg.len > 0);
    assert(arg[0] == '-');
    assert(cpu_count >= 1);
    if (idx.* + 1 >= argv.len) {
        try w.print("Error: missing value for option {s}\n", .{arg});
        return false;
    }
    const val = argv[idx.* + 1];
    if (std.mem.eql(u8, arg, "-DTLA-Library")) {
        try append_lib_list(gpa, &out.base.lib_dirs, val);
    } else if (std.mem.eql(u8, arg, "--workers") or std.mem.eql(u8, arg, "-workers")) {
        out.opts.workers = parse_workers(val, cpu_count) orelse {
            try w.print("Error: invalid workers value: {s}\n", .{val});
            return false;
        };
    } else if (!try out.parse_valued(gpa, cpu_count, arg, val, w)) {
        return false;
    }
    idx.* += 1;
    return true;
}

/// Checks whether `arg` is `-config`/`--config` and stores `val` into `slot` when non-empty.
pub fn parse_config_flag(arg: []const u8, val: []const u8, slot: *?[]const u8) ?bool {
    assert(arg.len > 0);
    assert(arg[0] == '-');
    if (!std.mem.eql(u8, arg, "-config") and !std.mem.eql(u8, arg, "--config")) return null;
    if (val.len == 0) return false;
    slot.* = val;
    return true;
}

/// The worker count of `--workers VAL`: `auto` or 1..`workers_max`; null when invalid.
pub fn parse_workers(val: []const u8, cpu_count: u32) ?u32 {
    assert(cpu_count >= 1);
    if (std.mem.eql(u8, val, "auto")) return @min(cpu_count, workers_max);
    const n = std.fmt.parseUnsigned(u32, val, 10) catch 0;
    const res: ?u32 = if (n == 0 or n > workers_max) null else n;
    assert(res == null or res.? >= 1);
    assert(res == null or res.? <= workers_max);
    return res;
}

/// Appends the entries of a `:`-separated (`;` on Windows) directory list.
pub fn append_lib_list(gpa: Allocator, list: *std.ArrayList([]const u8), raw: []const u8) !void {
    assert(list.items.len <= 256);
    assert(raw.len < std.math.maxInt(u32));
    const sep: u8 = if (comptime builtin.target.os.tag == .windows) ';' else ':';
    var it = std.mem.splitScalar(u8, raw, sep);
    while (it.next()) |item| {
        if (item.len > 0 and list.items.len < 256) try list.append(gpa, item);
    }
}

/// `val` as an unsigned integer; null (after reporting `--name`) when it is not one.
pub fn parse_uint_option(
    comptime T: type,
    name: []const u8,
    val: []const u8,
    w: *std.Io.Writer,
) !?T {
    assert(name.len > 0);
    assert(@typeInfo(T).int.signedness == .unsigned);
    return std.fmt.parseUnsigned(T, val, 10) catch {
        try w.print("Error: invalid --{s} value: {s}\n", .{ name, val });
        return null;
    };
}

/// Emits `res` using `mod.write_json` or `mod.write_text` and returns `res.exit_code()`.
pub fn write_report(w: *std.Io.Writer, json: bool, res: anytype, comptime mod: type) !u8 {
    comptime assert(@hasDecl(mod, "write_json"));
    comptime assert(@hasDecl(mod, "write_text"));
    assert(res.elapsed_ms < 1 << 50);
    if (json) try mod.write_json(w, res) else try mod.write_text(w, res);
    return res.exit_code();
}

/// Writes the opening `{"status":...` and optional `"message":...` JSON fields.
pub fn write_status_header_json(
    w: *std.Io.Writer,
    status_label: []const u8,
    message: ?[]const u8,
) std.Io.Writer.Error!void {
    assert(status_label.len > 0);
    assert(status_label.len <= 64);
    try w.writeAll("{\"status\":");
    try json_doc.write_json_string(w, status_label);
    try write_opt_json_field(w, "message", message);
}

/// Writes `,"key":"val"` when `val_opt` is non-null.
pub fn write_opt_json_field(
    w: *std.Io.Writer,
    key: []const u8,
    val_opt: ?[]const u8,
) std.Io.Writer.Error!void {
    assert(key.len > 0);
    assert(key.len <= 64);
    const val = val_opt orelse return;
    try w.writeAll(",\"");
    try w.writeAll(key);
    try w.writeAll("\":");
    try json_doc.write_json_string(w, val);
}
