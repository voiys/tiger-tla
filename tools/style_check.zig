const std = @import("std");
const assert = std.debug.assert;

const line_len_max: u32 = 100;
const fn_len_max: u32 = 70;

const FileStats = struct {
    fn_count: u32 = 0,
    assert_count: u32 = 0,
    long_line_count: u32 = 0,
    long_fn_count: u32 = 0,
};

pub fn main(init: std.process.Init.Minimal) !void {
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    const gpa = std.heap.smp_allocator;
    _ = init;

    const dirs = [_][]const u8{ "src", "src/pcal" };
    var total_fns: u32 = 0;
    var total_asserts: u32 = 0;
    var failed = false;

    for (dirs) |dir_path| {
        var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{
            .iterate = true,
        }) catch |err| switch (err) {
            error.FileNotFound, error.NotDir, error.AccessDenied => continue,
            else => return err,
        };
        defer dir.close(io);
        var iter = dir.iterate();
        while (try iter.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.name, ".zig")) continue;

            const src = try dir.readFileAlloc(io, entry.name, gpa, .limited(4 * 1024 * 1024));
            defer gpa.free(src);

            const stats = analyze_file(entry.name, src, io);
            total_fns += stats.fn_count;
            total_asserts += stats.assert_count;
            if (stats.long_line_count > 0 or stats.long_fn_count > 0) {
                failed = true;
            }
            if (stats.fn_count > 0 and stats.assert_count < stats.fn_count) {
                std.debug.print(
                    "STYLE WARNING {s}/{s}: low assertion density ({d} asserts / {d} fns)\n",
                    .{ dir_path, entry.name, stats.assert_count, stats.fn_count },
                );
            }
        }
    }

    assert(total_fns > 0);
    if (total_asserts < total_fns * 2) {
        std.debug.print(
            "STYLE FAIL: global assertion density {d} < 2x {d} functions\n",
            .{ total_asserts, total_fns },
        );
        failed = true;
    }

    if (failed) {
        return error.StyleViolation;
    }
    var buf: [256]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &buf);
    try w.interface.print(
        "style-check PASS: {d} functions, {d} assertions (density={d}.{d:0>2}/fn)\n",
        .{
            total_fns,
            total_asserts,
            @divFloor(total_asserts, total_fns),
            @divFloor((total_asserts % total_fns) * 100, total_fns),
        },
    );
    try w.interface.flush();
}

fn analyze_file(name: []const u8, src: []const u8, _: std.Io) FileStats {
    assert(name.len > 0);
    assert(src.len <= 4 * 1024 * 1024);

    var stats: FileStats = .{};
    var line_no: u32 = 1;
    var lines_iter = std.mem.splitScalar(u8, src, '\n');

    var in_fn = false;
    var brace_depth: i32 = 0;
    var fn_start_line: u32 = 0;
    var fn_brace_seen = false;

    while (lines_iter.next()) |raw_line| : (line_no += 1) {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len > line_len_max) {
            stats.long_line_count += 1;
            std.debug.print(
                "STYLE FAIL {s}:{d}: line length {d} > {d}\n",
                .{ name, line_no, line.len, line_len_max },
            );
        }
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "test \"")) {
            continue;
        }
        if (std.mem.indexOf(u8, trimmed, "assert(") != null) {
            stats.assert_count += 1;
        }
        if (!in_fn and is_fn_decl(trimmed) and !is_type_factory(trimmed)) {
            in_fn = true;
            fn_start_line = line_no;
            brace_depth = 0;
            fn_brace_seen = false;
            stats.fn_count += 1;
        }
        if (in_fn) {
            scan_braces(trimmed, &brace_depth, &fn_brace_seen);
            if (fn_brace_seen and brace_depth <= 0) {
                const len = line_no - fn_start_line + 1;
                if (len > fn_len_max) {
                    stats.long_fn_count += 1;
                    std.debug.print(
                        "STYLE FAIL {s}:{d}: function length {d} > {d}\n",
                        .{ name, fn_start_line, len, fn_len_max },
                    );
                }
                in_fn = false;
            }
        }
    }
    return stats;
}

fn scan_braces(trimmed: []const u8, brace_depth: *i32, fn_brace_seen: *bool) void {
    assert(trimmed.len <= 4096);
    if (std.mem.startsWith(u8, trimmed, "\\\\")) return;
    var i: usize = 0;
    while (i < trimmed.len) : (i += 1) {
        const ch = trimmed[i];
        if (ch == '/' and i + 1 < trimmed.len and trimmed[i + 1] == '/') return;
        if (ch == '"' or ch == '\'') {
            const quote = ch;
            i += 1;
            while (i < trimmed.len) : (i += 1) {
                if (trimmed[i] == '\\') {
                    i += 1;
                } else if (trimmed[i] == quote) {
                    break;
                }
            }
            continue;
        }
        if (ch == '{') {
            brace_depth.* += 1;
            fn_brace_seen.* = true;
        } else if (ch == '}') {
            brace_depth.* -= 1;
        }
    }
}

fn is_fn_decl(trimmed: []const u8) bool {
    if (std.mem.startsWith(u8, trimmed, "//")) return false;
    return std.mem.startsWith(u8, trimmed, "pub fn ") or
        std.mem.startsWith(u8, trimmed, "fn ") or
        std.mem.startsWith(u8, trimmed, "pub inline fn ") or
        std.mem.startsWith(u8, trimmed, "inline fn ") or
        std.mem.startsWith(u8, trimmed, "noinline fn ") or
        std.mem.startsWith(u8, trimmed, "pub noinline fn ") or
        std.mem.startsWith(u8, trimmed, "export fn ");
}

/// Comptime type factories (`fn Foo(comptime T: type) type {`) wrap whole structs, so their
/// own length is meaningless. They are skipped here, which leaves every method declared
/// inside the returned struct to be checked as an ordinary function.
fn is_type_factory(trimmed: []const u8) bool {
    assert(trimmed.len > 0);
    assert(is_fn_decl(trimmed));
    const code = if (std.mem.indexOf(u8, trimmed, "//")) |c| trimmed[0..c] else trimmed;
    const marker = ") type";
    const idx = std.mem.indexOf(u8, code, marker) orelse return false;
    const rest = code[idx + marker.len ..];
    return rest.len == 0 or rest[0] == ' ' or rest[0] == '{';
}
