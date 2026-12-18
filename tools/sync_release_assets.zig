//! Sync docs/stats.json from the primary benchmark table in BENCHMARKS.md (or README.md).
//! Port of bench/sync_release_assets.py; PNG card rendering is retired. Run from the repo root.
//! Exit 0 = synced, 1 = unreadable or unparsable input, 2 = bad command line.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const file_max_bytes: usize = 16 * 1024 * 1024;
const number_max_bytes: usize = 64;
const ws = " \t\n\r\x0b\x0c";
const usage = "usage: sync_release_assets [--tag <tag>] [--docs-dir <dir>] [--no-png] [--social]\n";
const social_note = "note: PNG cards are retired; synced docs/stats.json only\n";
const dnq_tokens = [_][]const u8{ "disqualified", "did not qualify", "dnq" };

const Args = struct {
    tag: ?[]const u8 = null,
    docs_dir: []const u8 = "docs",
    no_png: bool = false,
    social: bool = false,
};

/// Field order is the key order of docs/stats.json.
const Stats = struct {
    release: ?[]const u8,
    speedup_vs_tlc: []const u8,
    quick_suite: []const u8,
    suite2_total: []const u8,
    peak_ram: []const u8,
};

const Mode = enum { ranked, legacy };
const Row = struct { is_tiger: bool, stats: Stats };
const Quantity = struct { value: f64, unit: usize };

/// Parse flags after argv[0]; on error `bad` names the offending argument.
fn parseArgs(it: anytype, bad: *[]const u8) error{Usage}!Args {
    var args: Args = .{};
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--no-png")) {
            args.no_png = true;
        } else if (std.mem.eql(u8, arg, "--social")) {
            args.social = true;
        } else if (std.mem.eql(u8, arg, "--tag") or std.mem.eql(u8, arg, "--docs-dir")) {
            const val = it.next() orelse {
                bad.* = arg;
                return error.Usage;
            };
            if (val.len == 0 or std.mem.startsWith(u8, val, "--")) {
                bad.* = arg;
                return error.Usage;
            }
            if (arg[2] == 't') args.tag = val else args.docs_dir = val;
        } else {
            bad.* = arg;
            return error.Usage;
        }
    }
    return args;
}

fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, ws);
}

fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

/// Copy of `s` without any byte in `drop`.
fn dropChars(arena: Allocator, s: []const u8, drop: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (s) |c| {
        if (std.mem.findScalar(u8, drop, c) == null) try out.append(arena, c);
    }
    return out.items;
}

/// Python `re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)`: markdown links become their text.
fn stripLinks(arena: Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == '[') {
            const close = std.mem.findScalarPos(u8, s, i + 1, ']');
            if (close != null and close.? > i + 1 and close.? + 1 < s.len and
                s[close.? + 1] == '(')
            {
                const end = std.mem.findScalarPos(u8, s, close.? + 2, ')');
                if (end != null and end.? > close.? + 2) {
                    try out.appendSlice(arena, s[i + 1 .. close.?]);
                    i = end.? + 1;
                    continue;
                }
            }
        }
        try out.append(arena, s[i]);
        i += 1;
    }
    return out.items;
}

/// Python `re.sub(r"\s*\([^)]*\)", "", s)`: drops parenthesised groups and the gap before them.
fn dropParens(arena: Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == '(') {
            if (std.mem.findScalarPos(u8, s, i + 1, ')')) |end| {
                const kept = std.mem.trimEnd(u8, out.items, ws);
                out.shrinkRetainingCapacity(kept.len);
                i = end + 1;
                continue;
            }
        }
        try out.append(arena, s[i]);
        i += 1;
    }
    return out.items;
}

/// Strip markdown emphasis and code ticks, then trim.
fn cleanCell(arena: Allocator, cell: []const u8) ![]const u8 {
    return trim(try dropChars(arena, cell, "*`"));
}

fn unitAt(text: []const u8, pos: usize, unit: []const u8, fold: bool) bool {
    const rest = text[pos..];
    const hit = if (fold)
        std.ascii.startsWithIgnoreCase(rest, unit)
    else
        std.mem.startsWith(u8, rest, unit);
    if (!hit) return false;
    if (pos + unit.len == text.len) return true;
    const next = text[pos + unit.len];
    return !std.ascii.isAlphanumeric(next) and next != '_';
}

fn parseNumber(digits: []const u8) !f64 {
    var buf: [number_max_bytes]u8 = undefined;
    var n: usize = 0;
    for (digits) |c| {
        if (c == ',') continue;
        if (n == buf.len) return error.NumberTooLong;
        buf[n] = c;
        n += 1;
    }
    return std.fmt.parseFloat(f64, buf[0..n]);
}

/// First `NUMBER\s*UNIT\b` in `text`, NUMBER being `[0-9][0-9,]*(\.[0-9]+)?`.
fn findQuantity(text: []const u8, units: []const []const u8, fold: bool) !?Quantity {
    assert(units.len > 0);
    for (text, 0..) |c, start| {
        if (!isDigit(c)) continue;
        var end = start;
        while (end < text.len and (isDigit(text[end]) or text[end] == ',')) end += 1;
        if (end + 1 < text.len and text[end] == '.' and isDigit(text[end + 1])) {
            end += 1;
            while (end < text.len and isDigit(text[end])) end += 1;
        }
        var pos = end;
        while (pos < text.len and std.mem.findScalar(u8, ws, text[pos]) != null) pos += 1;
        for (units, 0..) |unit, idx| {
            if (unitAt(text, pos, unit, fold)) {
                return .{ .value = try parseNumber(text[start..end]), .unit = idx };
            }
        }
    }
    return null;
}

fn parseSeconds(arena: Allocator, cell: []const u8) !f64 {
    const clean = try dropChars(arena, cell, "*_`~");
    const q = (try findQuantity(clean, &.{ "ms", "s" }, false)) orelse return error.UnparsableTime;
    return if (q.unit == 0) q.value / 1000.0 else q.value;
}

fn checkRam(arena: Allocator, cell: []const u8) !void {
    const clean = try dropChars(arena, cell, "*_`~");
    _ = (try findQuantity(clean, &.{ "MB", "GB" }, true)) orelse return error.UnparsableMemory;
}

/// Suite-2 time as shown on the site: 2 decimals under 80 s, else 1; `*` marks a timeout.
fn displayTime(arena: Allocator, secs: f64, raw: []const u8) ![]const u8 {
    assert(secs >= 0);
    const star: []const u8 = if (std.ascii.findIgnoreCase(raw, "timeout") != null) "*" else "";
    if (secs < 80) return std.fmt.allocPrint(arena, "{d:.2} s{s}", .{ secs, star });
    return std.fmt.allocPrint(arena, "{d:.1} s{s}", .{ secs, star });
}

fn rankedQuick(arena: Allocator, cell: []const u8) ![]const u8 {
    const quick = try cleanCell(arena, cell);
    for (dnq_tokens) |tok| {
        if (std.ascii.findIgnoreCase(quick, tok) != null) return "Disqualified";
    }
    const bare = trim(try dropParens(arena, quick));
    _ = try parseSeconds(arena, bare);
    return bare;
}

/// Ranked columns: rank|name|suite2|speedup|ram|quick. Legacy: name|quick|suite2|speedup|ram.
fn parseRow(arena: Allocator, mode: Mode, cols: []const []const u8) !?Row {
    const need: usize = if (mode == .ranked) 6 else 5;
    if (cols.len < need) return null;
    const name_col = if (mode == .ranked) cols[1] else cols[0];
    const name = try cleanCell(arena, try stripLinks(arena, name_col));
    const suite2_raw = try cleanCell(arena, cols[2]);
    const speedup = try cleanCell(arena, cols[3]);
    var quick: []const u8 = undefined;
    var ram: []const u8 = undefined;
    if (mode == .ranked) {
        ram = try cleanCell(arena, cols[4]);
        quick = try rankedQuick(arena, cols[5]);
    } else {
        quick = try cleanCell(arena, cols[1]);
        _ = try parseSeconds(arena, quick);
        const slash = std.mem.findScalarLast(u8, cols[4], '/');
        const tail = if (slash) |at| cols[4][at + 1 ..] else cols[4];
        ram = try cleanCell(arena, tail);
    }
    const secs = try parseSeconds(arena, suite2_raw);
    try checkRam(arena, ram);
    return .{
        .is_tiger = std.ascii.startsWithIgnoreCase(name, "tiger-tla"),
        .stats = .{
            .release = null,
            .speedup_vs_tlc = speedup,
            .quick_suite = quick,
            .suite2_total = try displayTime(arena, secs, suite2_raw),
            .peak_ram = ram,
        },
    };
}

/// Python `^\|\s*:?---`: the markdown alignment row.
fn isSeparator(line: []const u8) bool {
    var i: usize = 1;
    while (i < line.len and std.mem.findScalar(u8, ws, line[i]) != null) i += 1;
    if (i < line.len and line[i] == ':') i += 1;
    return std.mem.startsWith(u8, line[i..], "---");
}

fn splitCols(arena: Allocator, line: []const u8) ![]const []const u8 {
    var cols: std.ArrayList([]const u8) = .empty;
    var parts = std.mem.splitScalar(u8, std.mem.trim(u8, trim(line), "|"), '|');
    while (parts.next()) |part| try cols.append(arena, trim(part));
    return cols.items;
}

/// Validate every row of the first benchmark table; return the `tiger-tla` row's stats.
fn parseBenchmarks(arena: Allocator, text: []const u8) !Stats {
    var mode: ?Mode = null;
    var tiger: ?Stats = null;
    var rows: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (std.mem.startsWith(u8, line, "| Rank | Checker |")) {
            mode = .ranked;
            continue;
        }
        if (std.mem.startsWith(u8, line, "| Checker |")) {
            mode = .legacy;
            continue;
        }
        const m = mode orelse continue;
        if (!std.mem.startsWith(u8, line, "|")) {
            if (rows > 0) break;
            continue;
        }
        if (isSeparator(line)) continue;
        const row = (try parseRow(arena, m, try splitCols(arena, line))) orelse continue;
        rows += 1;
        if (row.is_tiger and tiger == null) tiger = row.stats;
    }
    if (rows == 0) return error.NoBenchmarkRows;
    return tiger orelse error.TigerRowMissing;
}

/// Parse `text`, write `<docs_dir>/stats.json` under `root`, return the summary line.
fn sync(arena: Allocator, io: std.Io, root: std.Io.Dir, text: []const u8, args: Args) ![]const u8 {
    if (args.docs_dir.len == 0) return error.InvalidDocsDir;
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    if (args.tag) |tag| {
        if (!std.unicode.utf8ValidateSlice(tag)) return error.InvalidUtf8;
    }
    var stats = try parseBenchmarks(arena, text);
    stats.release = args.tag;
    const abs_docs = try root.realPathFileAlloc(io, args.docs_dir, arena);
    const opts: std.json.Stringify.Options = .{ .whitespace = .indent_2, .escape_unicode = true };
    const body = try std.json.Stringify.valueAlloc(arena, stats, opts);
    const json = try std.fmt.allocPrint(arena, "{s}\n", .{body});
    const sub_path = try std.fs.path.join(arena, &.{ args.docs_dir, "stats.json" });
    try root.writeFile(io, .{ .sub_path = sub_path, .data = json });
    const fmt = "Synced {s}/stats.json ({s}, {s})\n";
    return std.fmt.allocPrint(arena, fmt, .{ abs_docs, stats.speedup_vs_tlc, stats.peak_ram });
}

fn readBenchDoc(arena: Allocator, io: std.Io, root: std.Io.Dir) ![]u8 {
    const limit: std.Io.Limit = .limited(file_max_bytes);
    return root.readFileAlloc(io, "BENCHMARKS.md", arena, limit) catch |err| switch (err) {
        error.FileNotFound => try root.readFileAlloc(io, "README.md", arena, limit),
        else => return err,
    };
}

pub fn main(init: std.process.Init.Minimal) !u8 {
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    var err_w = std.Io.File.stderr().writer(io, &err_buf);
    var it = try init.args.iterateAllocator(arena);
    _ = it.next();
    var bad: []const u8 = "";
    const args = parseArgs(&it, &bad) catch {
        try err_w.interface.print("error: bad or incomplete argument '{s}'\n{s}", .{ bad, usage });
        try err_w.interface.flush();
        return 2;
    };
    const root = std.Io.Dir.cwd();
    const text = readBenchDoc(arena, io, root) catch |err| {
        try err_w.interface.print("error: cannot read benchmark doc: {s}\n", .{@errorName(err)});
        try err_w.interface.flush();
        return 1;
    };
    const line = sync(arena, io, root, text, args) catch |err| {
        try err_w.interface.print("error: {s}\n", .{@errorName(err)});
        try err_w.interface.flush();
        return 1;
    };
    try out.interface.writeAll(line);
    try out.interface.flush();
    if (args.social and !args.no_png) {
        try err_w.interface.writeAll(social_note);
        try err_w.interface.flush();
    }
    return 0;
}

const ranked_doc =
    \\| Rank | Checker | Bucket 1B | Geomean vs TLC | Peak RAM | Bucket 1A: Quick |
    \\|---:|---|---:|---:|---:|---:|
    \\| 1 | **`tiger-tla`** | **3.46 s** | **27.5×** | **227 MB** | **51.2 ms** *(17.2 MB)* |
    \\| 2 | [`tlx`](https://example.com/tlx) | 6.00 s | 14.3× | 650 MB | *Did Not Qualify (`x`)* |
    \\| *oracle* | [Java `TLC`](u) | 72.3 s *(1 timeout)* | 1.0× | 2.47 GB | 8,461.8 ms |
    \\
    \\| Rank | Checker | Bucket 1B | Geomean vs TLC | Peak RAM | Bucket 1A: Quick |
    \\| 1 | `tiger-tla v9` | 1.00 s | 1.0× | 1 MB | 1 ms |
    \\
;

const legacy_doc =
    \\| Checker | Quick | Suite 2 | Speedup | RAM |
    \\|---|---|---|---|---|
    \\| **tiger-tla v1** | 12.5 ms | 1.20 s | 9.0× | 10 MB / 99 MB |
    \\| [Java TLC](https://example.com) | 800 ms | 80.0 s (timeout) | 1.0× | 1 GB / 2 GB |
    \\
;

const SliceIter = struct {
    items: []const []const u8,
    at: usize = 0,

    fn next(self: *SliceIter) ?[]const u8 {
        if (self.at == self.items.len) return null;
        self.at += 1;
        return self.items[self.at - 1];
    }
};

fn testSync(doc: []const u8, tag: ?[]const u8, expected: []const u8) !void {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try tmp.dir.createDirPath(io, "docs");
    const line = try sync(arena, io, tmp.dir, doc, .{ .tag = tag });
    try std.testing.expect(std.mem.endsWith(u8, line, "/docs/stats.json (27.5×, 227 MB)\n") or
        std.mem.endsWith(u8, line, "/docs/stats.json (9.0×, 99 MB)\n"));
    const written = try tmp.dir.readFileAlloc(io, "docs/stats.json", arena, .limited(4096));
    try std.testing.expectEqualStrings(expected, written);
}

test "ranked table writes exact stats.json and ignores later tables" {
    try testSync(ranked_doc, "v0.13.0",
        \\{
        \\  "release": "v0.13.0",
        \\  "speedup_vs_tlc": "27.5\u00d7",
        \\  "quick_suite": "51.2 ms",
        \\  "suite2_total": "3.46 s",
        \\  "peak_ram": "227 MB"
        \\}
        \\
    );
}

test "legacy table takes quick and last ram part; missing tag is null" {
    try testSync(legacy_doc, null,
        \\{
        \\  "release": null,
        \\  "speedup_vs_tlc": "9.0\u00d7",
        \\  "quick_suite": "12.5 ms",
        \\  "suite2_total": "1.20 s",
        \\  "peak_ram": "99 MB"
        \\}
        \\
    );
}

test "missing tiger row, empty table and unparsable cells are errors" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const hdr = "| Checker | Quick | Suite 2 | Speedup | RAM |\n";
    const no_tiger = hdr ++ "|---|---|---|---|---|\n| tlx | 1 ms | 2 s | 3× | 4 MB |\n";
    try std.testing.expectError(error.TigerRowMissing, parseBenchmarks(arena, no_tiger));
    try std.testing.expectError(error.NoBenchmarkRows, parseBenchmarks(arena, "no table\n"));
    const bad = hdr ++ "| tiger-tla | 1 ms | fast | 3× | 4 MB |\n";
    try std.testing.expectError(error.UnparsableTime, parseBenchmarks(arena, bad));
}

test "markdown helpers match the python regexes" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const linked = try stripLinks(arena, "[`a`](u) and [b] ([c](d)) [e](");
    try std.testing.expectEqualStrings("`a` and [b] (c) [e](", linked);
    try std.testing.expectEqualStrings("51.2 ms", try dropParens(arena, "51.2 ms (17.2 MB) (x)"));
    try std.testing.expectEqualStrings("a (b", try dropParens(arena, "a (b"));
    const q = (try findQuantity("x 1,039.8 ms", &.{ "ms", "s" }, false)).?;
    try std.testing.expectApproxEqAbs(@as(f64, 1039.8), q.value, 1e-9);
    try std.testing.expect(try findQuantity("5 mss", &.{ "ms", "s" }, false) == null);
    try std.testing.expectEqualStrings("80.0 s*", try displayTime(arena, 80.0, "80 s timeout"));
    try std.testing.expectEqualStrings("3.46 s", try displayTime(arena, 3.456, "3.456 s"));
}

test "flags parse; unknown flags and missing values are usage errors" {
    var bad: []const u8 = "";
    const all = [_][]const u8{ "--tag", "v1", "--docs-dir", "d", "--no-png", "--social" };
    var ok: SliceIter = .{ .items = &all };
    const args = try parseArgs(&ok, &bad);
    try std.testing.expectEqualStrings("v1", args.tag.?);
    try std.testing.expectEqualStrings("d", args.docs_dir);
    try std.testing.expect(args.no_png and args.social);
    var unknown: SliceIter = .{ .items = &.{"--wat"} };
    try std.testing.expectError(error.Usage, parseArgs(&unknown, &bad));
    try std.testing.expectEqualStrings("--wat", bad);
    var dangling: SliceIter = .{ .items = &.{"--tag"} };
    try std.testing.expectError(error.Usage, parseArgs(&dangling, &bad));
    try std.testing.expectEqualStrings("--tag", bad);
}
