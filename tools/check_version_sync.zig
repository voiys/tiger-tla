//! Verify every versioned manifest and action stays in sync with build.zig.zon.
//! Port of packaging/check_version_sync.py. Run from the repo root, no arguments.
//! Exit 0 = in sync, 1 = drift (or unreadable input); messages match the Python tool.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const Value = std.json.Value;

const file_max_bytes: usize = 16 * 1024 * 1024;
const err_max: usize = 100_000;
const ref_slugs = [_][]const u8{
    "model", "evidence", "diagnose", "rewrite", "reduce", "prove", "progress", "trace", "hunt",
};
const manifest_paths = [_][]const u8{
    "packaging/npm/package.json",
    "packaging/npm-ttla/package.json",
    "sdk/js/package.json",
    "sdk/xstate/package.json",
};
const checksum_paths = [_][]const u8{
    "packaging/npm/checksums.json",
    "packaging/npm-ttla/checksums.json",
    "packaging/pypi/src/tiger_tla/checksums.json",
};
const Cap = struct { lit: []const u8, re: []const u8 };
const import_cap: Cap = .{
    .lit = "@import(\"build.zig.zon\").version",
    .re = "@import\\(\"build\\.zig\\.zon\"\\)\\.version",
};
const opts_cap: Cap = .{ .lit = "build_options.version", .re = "build_options\\.version" };
const decl_tail = "(?:\\s*:\\s*[^=]+)?\\s*=\\s*(";
const quoted_tail = "\\s*=\\s*\"([^\"]+)\"";
const skill_rel = "skills/tiger-tla/SKILL.md";
const skill_re = "^metadata:\\n\\s+version:\\s*\"?([^\\s\"]+)\"?\\s*$";

/// One regex check. `cap` set: a `const NAME ... = CAP;` declaration; else `PREFIX\s*=\s*"VER"`.
const Row = struct {
    rel: []const u8,
    prefix: []const u8,
    cap: ?Cap = null,
    anchored: bool = false,
};
const decl_rows = [_]Row{
    .{ .rel = "build.zig", .prefix = "const pkg_version", .cap = import_cap },
    .{ .rel = "src/main.zig", .prefix = "pub const version", .cap = opts_cap },
    .{ .rel = "src/pipeline.zig", .prefix = "const cache_build_version", .cap = opts_cap },
    .{ .rel = "src/skill.zig", .prefix = "pub const skill_version", .cap = opts_cap },
    .{ .rel = "src/mcp.zig", .prefix = "pub const server_version", .cap = opts_cap },
    .{ .rel = "src/lsp.zig", .prefix = "pub const server_version", .cap = opts_cap },
};
const quoted_rows = [_]Row{
    .{ .rel = "site/src/facts/identity.ts", .prefix = "export const VERSION" },
    .{ .rel = "packaging/pypi/pyproject.toml", .prefix = "version", .anchored = true },
    .{
        .rel = "packaging/pypi/src/tiger_tla/__init__.py",
        .prefix = "__version__",
        .anchored = true,
    },
};

/// Python `repr()` of a str: single quotes unless the text has `'` and no `"`.
const Repr = struct {
    s: []const u8,

    pub fn format(self: Repr, w: *Writer) Writer.Error!void {
        assert(self.s.len <= file_max_bytes);
        const has_single = std.mem.findScalar(u8, self.s, '\'') != null;
        const has_double = std.mem.findScalar(u8, self.s, '"') != null;
        const quote: u8 = if (has_single and !has_double) '"' else '\'';
        try w.writeByte(quote);
        for (self.s) |c| switch (c) {
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f, 0x7f => try w.print("\\x{x:0>2}", .{c}),
            else => {
                if (c == quote) try w.writeByte('\\');
                try w.writeByte(c);
            },
        };
        try w.writeByte(quote);
    }
};

/// Python `repr()` of `dict.get(...)`: None when missing/null. Containers are abbreviated.
const ValRepr = struct {
    v: ?Value,

    pub fn format(self: ValRepr, w: *Writer) Writer.Error!void {
        switch (self.v orelse return w.writeAll("None")) {
            .null => try w.writeAll("None"),
            .bool => |b| try w.writeAll(if (b) "True" else "False"),
            .integer => |i| try w.print("{d}", .{i}),
            .float => |f| try w.print("{d}", .{f}),
            .number_string => |s| try w.writeAll(s),
            .string => |s| try (Repr{ .s = s }).format(w),
            .array => try w.writeAll("[...]"),
            .object => try w.writeAll("{...}"),
        }
    }
};

const Ctx = struct {
    arena: Allocator,
    io: std.Io,
    root: std.Io.Dir,
    errors: std.ArrayList([]const u8) = .empty,
    ver: []const u8 = "",

    fn fail(self: *Ctx, comptime fmt: []const u8, args: anytype) !void {
        assert(fmt.len > 0);
        assert(self.errors.items.len < err_max);
        try self.errors.append(self.arena, try std.fmt.allocPrint(self.arena, fmt, args));
    }

    fn readOpt(self: *Ctx, rel: []const u8) !?[]u8 {
        assert(rel.len > 0);
        assert(rel[0] != '/');
        const limit: std.Io.Limit = .limited(file_max_bytes);
        return self.root.readFileAlloc(self.io, rel, self.arena, limit) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
    }

    fn readJson(self: *Ctx, rel: []const u8) !?Value {
        assert(rel.len > 0);
        const bytes = (try self.readOpt(rel)) orelse return null;
        assert(bytes.len <= file_max_bytes);
        const opts: std.json.ParseOptions = .{ .parse_numbers = false };
        return try std.json.parseFromSliceLeaky(Value, self.arena, bytes, opts);
    }
};

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
}

fn skipSpace(text: []const u8, start: usize) usize {
    assert(start <= text.len);
    var i = start;
    while (i < text.len and isSpace(text[i])) i += 1;
    assert(i >= start);
    assert(i <= text.len);
    return i;
}

fn digitRun(text: []const u8, start: usize) usize {
    assert(start <= text.len);
    var i = start;
    while (i < text.len and text[i] >= '0' and text[i] <= '9') i += 1;
    assert(i >= start);
    assert(i <= text.len);
    return i;
}

/// Python `(^)?PREFIX\s*=\s*"([^"]+)"` with re.search; returns the capture.
fn matchQuoted(text: []const u8, prefix: []const u8, anchored: bool) ?[]const u8 {
    assert(prefix.len > 0);
    assert(text.len <= file_max_bytes);
    var from: usize = 0;
    while (std.mem.find(u8, text[from..], prefix)) |rel| {
        const pos = from + rel;
        from = pos + 1;
        if (anchored and pos > 0 and text[pos - 1] != '\n') continue;
        var i = skipSpace(text, pos + prefix.len);
        if (i >= text.len or text[i] != '=') continue;
        i = skipSpace(text, i + 1);
        if (i >= text.len or text[i] != '"') continue;
        const close = std.mem.findScalar(u8, text[i + 1 ..], '"') orelse continue;
        if (close > 0) return text[i + 1 .. i + 1 + close];
    }
    return null;
}

/// Python `PREFIX(?:\s*:\s*[^=]+)?\s*=\s*(CAP);` with re.search; returns the capture.
fn matchDecl(text: []const u8, prefix: []const u8, cap: []const u8) ?[]const u8 {
    assert(prefix.len > 0);
    assert(cap.len > 0);
    var from: usize = 0;
    while (std.mem.find(u8, text[from..], prefix)) |rel| {
        const pos = from + rel;
        from = pos + 1;
        var i = skipSpace(text, pos + prefix.len);
        if (i < text.len and text[i] == ':') {
            const eq = std.mem.findScalar(u8, text[i + 1 ..], '=') orelse continue;
            if (eq == 0) continue;
            i = i + 1 + eq;
        }
        if (i >= text.len or text[i] != '=') continue;
        i = skipSpace(text, i + 1);
        if (!std.mem.startsWith(u8, text[i..], cap)) continue;
        const end = i + cap.len;
        if (end < text.len and text[end] == ';') return text[i..end];
    }
    return null;
}

/// Python `^metadata:\n\s+version:\s*"?([^\s"]+)"?\s*$` (MULTILINE).
fn matchSkillVersion(text: []const u8) ?[]const u8 {
    const head = "metadata:\n";
    const key = "version:";
    assert(text.len <= file_max_bytes);
    var from: usize = 0;
    while (std.mem.find(u8, text[from..], head)) |rel| {
        const pos = from + rel;
        from = pos + 1;
        if (pos > 0 and text[pos - 1] != '\n') continue;
        const ws_end = skipSpace(text, pos + head.len);
        if (ws_end == pos + head.len) continue;
        if (!std.mem.startsWith(u8, text[ws_end..], key)) continue;
        var i = skipSpace(text, ws_end + key.len);
        if (i < text.len and text[i] == '"') i += 1;
        const cap_start = i;
        while (i < text.len and !isSpace(text[i]) and text[i] != '"') i += 1;
        if (i == cap_start) continue;
        const cap_end = i;
        if (i < text.len and text[i] == '"') i += 1;
        const tail_end = skipSpace(text, i);
        const nl = std.mem.findScalar(u8, text[i..tail_end], '\n');
        if (tail_end == text.len or nl != null) return text[cap_start..cap_end];
    }
    return null;
}

/// Python `default:\s*['"]?v[0-9]+\.[0-9]+` with re.search.
fn hasHardcodedDefault(text: []const u8) bool {
    const key = "default:";
    assert(text.len <= file_max_bytes);
    var from: usize = 0;
    while (std.mem.find(u8, text[from..], key)) |rel| {
        const pos = from + rel;
        from = pos + 1;
        var i = skipSpace(text, pos + key.len);
        if (i < text.len and (text[i] == '\'' or text[i] == '"')) i += 1;
        if (i >= text.len or text[i] != 'v') continue;
        const major_end = digitRun(text, i + 1);
        if (major_end == i + 1) continue;
        if (major_end >= text.len or text[major_end] != '.') continue;
        if (digitRun(text, major_end + 1) > major_end + 1) return true;
    }
    return false;
}

/// `dict.get(key)`: null when missing or JSON null; error when `v` is not an object.
fn objGet(v: Value, key: []const u8) !?Value {
    assert(key.len > 0);
    if (v != .object) return error.NotJsonObject;
    const x = v.object.get(key) orelse return null;
    return if (x == .null) null else x;
}

fn strEq(v: ?Value, s: []const u8) bool {
    assert(s.len <= file_max_bytes);
    const x = v orelse return false;
    return x == .string and std.mem.eql(u8, x.string, s);
}

fn isTruthy(v: ?Value) bool {
    return switch (v orelse return false) {
        .null => false,
        .bool => |b| b,
        .integer => |i| i != 0,
        .float => |f| f != 0,
        .string => |s| s.len > 0,
        .array => |a| a.items.len > 0,
        .object => |o| o.count() > 0,
        .number_string => true,
    };
}

/// Deep structural equality (iterative; no recursion). Null equals only null.
fn jsonEqual(arena: Allocator, a: ?Value, b: ?Value) !bool {
    const x0 = a orelse return b == null;
    const y0 = b orelse return false;
    var stack: std.ArrayList([2]Value) = .empty;
    try stack.append(arena, .{ x0, y0 });
    while (stack.pop()) |pair| {
        const x, const y = pair;
        if (std.meta.activeTag(x) != std.meta.activeTag(y)) return false;
        switch (x) {
            .null => {},
            .bool => |v| if (v != y.bool) return false,
            .integer => |v| if (v != y.integer) return false,
            .float => |v| if (v != y.float) return false,
            .number_string => |v| if (!std.mem.eql(u8, v, y.number_string)) return false,
            .string => |v| if (!std.mem.eql(u8, v, y.string)) return false,
            .array => |v| {
                if (v.items.len != y.array.items.len) return false;
                for (v.items, y.array.items) |p, q| try stack.append(arena, .{ p, q });
            },
            .object => |v| {
                if (v.count() != y.object.count()) return false;
                var it = v.iterator();
                while (it.next()) |e| {
                    const other = y.object.get(e.key_ptr.*) orelse return false;
                    try stack.append(arena, .{ e.value_ptr.*, other });
                }
            },
        }
    }
    return true;
}

fn report(ctx: *Ctx, rel: []const u8, pat: []const u8, got: ?[]const u8, want: []const u8) !void {
    assert(rel.len > 0);
    assert(pat.len > 0);
    const found = got orelse {
        return ctx.fail("{s}: pattern {f} not found", .{ rel, Repr{ .s = pat } });
    };
    if (!std.mem.eql(u8, found, want)) {
        try ctx.fail("{s}: expected {f}, got {f}", .{ rel, Repr{ .s = want }, Repr{ .s = found } });
    }
}

fn checkRow(ctx: *Ctx, row: Row) !void {
    assert(row.prefix.len > 0);
    assert(ctx.ver.len > 0);
    const text = (try ctx.readOpt(row.rel)) orelse return ctx.fail("{s}: missing file", .{row.rel});
    if (row.cap) |cap| {
        const parts = .{ row.prefix, decl_tail, cap.re };
        const decl_pat = try std.fmt.allocPrint(ctx.arena, "{s}{s}{s});", parts);
        return report(ctx, row.rel, decl_pat, matchDecl(text, row.prefix, cap.lit), cap.lit);
    }
    const caret: []const u8 = if (row.anchored) "^" else "";
    const pat = try std.fmt.allocPrint(ctx.arena, "{s}{s}{s}", .{ caret, row.prefix, quoted_tail });
    try report(ctx, row.rel, pat, matchQuoted(text, row.prefix, row.anchored), ctx.ver);
}

fn checkSources(ctx: *Ctx) !void {
    assert(ctx.ver.len > 0);
    assert(ctx.errors.items.len == 0);
    for (decl_rows) |row| try checkRow(ctx, row);
    if (try ctx.readOpt(skill_rel)) |text| {
        try report(ctx, skill_rel, skill_re, matchSkillVersion(text), ctx.ver);
    } else try ctx.fail("{s}: missing file", .{skill_rel});
    for (ref_slugs) |slug| {
        const fmt = "skills/tiger-tla/references/{s}.md";
        const rel = try std.fmt.allocPrint(ctx.arena, fmt, .{slug});
        if ((try ctx.readOpt(rel)) == null) try ctx.fail("{s}: missing guide file", .{rel});
    }
    for (quoted_rows) |row| try checkRow(ctx, row);
}

fn checkActionYml(ctx: *Ctx) !void {
    assert(ctx.ver.len > 0);
    const text = (try ctx.readOpt("action.yml")) orelse return error.FileNotFound;
    if (hasHardcodedDefault(text)) {
        try ctx.fail("action.yml: hardcoded vX.Y default found; must auto-resolve " ++
            "from github.action_ref", .{});
    }
    if (std.mem.find(u8, text, "github.action_ref") == null) {
        try ctx.fail("action.yml: must reference github.action_ref for automatic " ++
            "tag matching", .{});
    }
}

/// npm-only checks: `mcpName` matches server.json and no `bin` path starts with "./".
fn checkNpmFields(ctx: *Ctx, rel: []const u8, data: Value, mcp_name: ?Value) !void {
    assert(rel.len > 0);
    assert(data == .object);
    const got = try objGet(data, "mcpName");
    if (!try jsonEqual(ctx.arena, got, mcp_name)) {
        const want_repr: ValRepr = .{ .v = mcp_name };
        const fmt = "{s}: expected mcpName {f}, got {f}";
        try ctx.fail(fmt, .{ rel, want_repr, ValRepr{ .v = got } });
    }
    const bin = try objGet(data, "bin");
    if (!isTruthy(bin)) return;
    if (bin.? != .object) return error.InvalidBin;
    var it = bin.?.object.iterator();
    while (it.next()) |e| {
        const bpath = e.value_ptr.*;
        if (bpath != .string) return error.InvalidBinPath;
        if (!std.mem.startsWith(u8, bpath.string, "./")) continue;
        const fmt = "{s}: bin[{f}] has leading './' ({f})";
        try ctx.fail(fmt, .{ rel, Repr{ .s = e.key_ptr.* }, Repr{ .s = bpath.string } });
    }
}

fn checkManifests(ctx: *Ctx, mcp_name: ?Value, names: *std.ArrayList([]const u8)) !void {
    assert(ctx.ver.len > 0);
    assert(names.items.len == 0);
    for (manifest_paths) |rel| {
        const data = (try ctx.readJson(rel)) orelse {
            try ctx.fail("{s}: missing file", .{rel});
            continue;
        };
        const got = try objGet(data, "version");
        if (!strEq(got, ctx.ver)) {
            const fmt = "{s}: expected version {f}, got {f}";
            try ctx.fail(fmt, .{ rel, Repr{ .s = ctx.ver }, ValRepr{ .v = got } });
        }
        if (std.mem.startsWith(u8, rel, "packaging/npm")) {
            try checkNpmFields(ctx, rel, data, mcp_name);
        }
        const name = (try objGet(data, "name")) orelse return error.MissingPackageName;
        if (name != .string) return error.InvalidPackageName;
        try names.append(ctx.arena, name.string);
    }
}

fn checkPackages(ctx: *Ctx, server: Value, names: []const []const u8) !void {
    assert(ctx.ver.len > 0);
    assert(server == .object);
    const pk = (try objGet(server, "packages")) orelse return;
    if (pk != .array) return error.InvalidPackages;
    for (pk.array.items) |entry| {
        const ident = try objGet(entry, "identifier");
        const got = try objGet(entry, "version");
        if (!strEq(got, ctx.ver)) {
            const fmt = "server.json: package {f} version {f} != {f}";
            const args = .{ ValRepr{ .v = ident }, ValRepr{ .v = got }, Repr{ .s = ctx.ver } };
            try ctx.fail(fmt, args);
        }
        if (!strEq(try objGet(entry, "registryType"), "npm")) continue;
        var found = false;
        for (names) |n| found = found or strEq(ident, n);
        if (found) continue;
        const fmt = "server.json: npm identifier {f} not found in repo manifests";
        try ctx.fail(fmt, .{ValRepr{ .v = ident }});
    }
}

fn checkServer(ctx: *Ctx) !void {
    assert(ctx.ver.len > 0);
    assert(ctx.errors.items.len < err_max);
    const server = (try ctx.readJson("server.json")) orelse return error.FileNotFound;
    const got = try objGet(server, "version");
    if (!strEq(got, ctx.ver)) {
        const fmt = "server.json: expected version {f}, got {f}";
        try ctx.fail(fmt, .{ Repr{ .s = ctx.ver }, ValRepr{ .v = got } });
    }
    const mcp_name = try objGet(server, "name");
    if (!isTruthy(mcp_name)) try ctx.fail("server.json: missing top-level 'name'", .{});
    var names: std.ArrayList([]const u8) = .empty;
    try checkManifests(ctx, mcp_name, &names);
    try checkPackages(ctx, server, names.items);
}

/// All three checksums.json files must be structurally equal to the first one present.
fn checkChecksums(ctx: *Ctx) !void {
    assert(ctx.ver.len > 0);
    var base_rel: []const u8 = "";
    var base: ?Value = null;
    for (checksum_paths) |rel| {
        const data = (try ctx.readJson(rel)) orelse {
            try ctx.fail("{s}: missing file", .{rel});
            continue;
        };
        if (base == null) {
            base = data;
            base_rel = rel;
        } else if (!try jsonEqual(ctx.arena, data, base)) {
            try ctx.fail("{s}: checksums.json differs from {s}", .{ rel, base_rel });
        }
    }
}

fn checkLauncher(ctx: *Ctx) !void {
    const rel_a = "packaging/npm/bin/ttla.mjs";
    const rel_b = "packaging/npm-ttla/bin/ttla.mjs";
    assert(ctx.ver.len > 0);
    const bin_a = (try ctx.readOpt(rel_a)) orelse return error.FileNotFound;
    const bin_b = (try ctx.readOpt(rel_b)) orelse return ctx.fail("{s}: missing file", .{rel_b});
    if (!std.mem.eql(u8, bin_a, bin_b)) try ctx.fail("{s}: drifted from {s}", .{ rel_b, rel_a });
}

fn collect(ctx: *Ctx) !void {
    assert(ctx.errors.items.len == 0);
    assert(ctx.ver.len == 0);
    const zon = (try ctx.readOpt("build.zig.zon")) orelse return error.FileNotFound;
    ctx.ver = matchQuoted(zon, ".version", false) orelse return error.VersionNotFoundInZon;
    try checkSources(ctx);
    try checkActionYml(ctx);
    try checkServer(ctx);
    try checkChecksums(ctx);
    try checkLauncher(ctx);
}

pub fn main(init: std.process.Init.Minimal) !u8 {
    _ = init;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena_state.deinit();
    var out_buf: [4096]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    var err_w = std.Io.File.stderr().writer(io, &err_buf);
    var ctx: Ctx = .{ .arena = arena_state.allocator(), .io = io, .root = std.Io.Dir.cwd() };
    collect(&ctx) catch |err| {
        try err_w.interface.print("error: {s}\n", .{@errorName(err)});
        try err_w.interface.flush();
        return 1;
    };
    const ver = ctx.ver;
    if (ctx.errors.items.len == 0) {
        const ok = "version-sync OK: all manifests, skills, MCP server.json, " ++
            "and action.yml match {s}\n";
        try out.interface.print(ok, .{ver});
        try out.interface.flush();
        return 0;
    }
    const head = "version-sync FAILED (canonical build.zig.zon = {s}, tag = v{s}):\n";
    try err_w.interface.print(head, .{ ver, ver });
    for (ctx.errors.items) |e| try err_w.interface.print("  - {s}\n", .{e});
    try err_w.interface.flush();
    return 1;
}

fn putFile(dir: std.Io.Dir, io: std.Io, path: []const u8, data: []const u8) !void {
    assert(path.len > 0);
    if (std.fs.path.dirname(path)) |parent| try dir.createDirPath(io, parent);
    try dir.writeFile(io, .{ .sub_path = path, .data = data });
}

fn expectHas(errors: []const []const u8, want: []const u8) !void {
    for (errors) |e| if (std.mem.eql(u8, e, want)) return;
    std.debug.print("missing error: {s}\n", .{want});
    return error.TestExpectedError;
}

test "drift, missing files and structural mismatches are reported" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const d = tmp.dir;
    try putFile(d, io, "build.zig.zon", ".{ .name = .x, .version = \"1.2.3\", }\n");
    try putFile(d, io, "build.zig", "const pkg_version = other;\n");
    try putFile(d, io, "src/main.zig", "pub const version: []const u8 = build_options.version;\n");
    try putFile(d, io, "action.yml", "inputs:\n  version:\n    default: 'v0.5'\n");
    const srv = "{\"name\":\"n\",\"version\":\"9\",\"packages\":[{\"registryType\":\"npm\"," ++
        "\"identifier\":\"zz\",\"version\":\"1.2.3\"}]}";
    try putFile(d, io, "server.json", srv);
    try putFile(d, io, "packaging/npm/checksums.json", "{\"a\":[1],\"b\":2}");
    try putFile(d, io, "packaging/npm-ttla/checksums.json", "{\"b\":2,\"a\":[1]}");
    try putFile(d, io, "packaging/pypi/src/tiger_tla/checksums.json", "{\"a\":[2],\"b\":2}");
    try putFile(d, io, "packaging/npm/bin/ttla.mjs", "x\n");
    try putFile(d, io, "packaging/npm-ttla/bin/ttla.mjs", "y\n");
    var ctx: Ctx = .{ .arena = arena_state.allocator(), .io = io, .root = d };
    try collect(&ctx);
    const got = ctx.errors.items;
    try std.testing.expectEqualStrings("1.2.3", ctx.ver);
    try expectHas(got, "src/lsp.zig: missing file");
    try expectHas(got, "skills/tiger-tla/references/trace.md: missing guide file");
    try expectHas(got, "sdk/js/package.json: missing file");
    try expectHas(
        got,
        "build.zig: pattern 'const pkg_version(?:\\\\s*:\\\\s*[^=]+)?\\\\s*=\\\\s*" ++
            "(@import\\\\(\"build\\\\.zig\\\\.zon\"\\\\)\\\\.version);' not found",
    );
    try expectHas(got, "server.json: expected version '1.2.3', got '9'");
    try expectHas(got, "server.json: npm identifier 'zz' not found in repo manifests");
    try expectHas(got, "action.yml: hardcoded vX.Y default found; must auto-resolve from " ++
        "github.action_ref");
    try expectHas(got, "packaging/pypi/src/tiger_tla/checksums.json: checksums.json differs " ++
        "from packaging/npm/checksums.json");
    try expectHas(got, "packaging/npm-ttla/bin/ttla.mjs: drifted from " ++
        "packaging/npm/bin/ttla.mjs");
    for (got) |e| try std.testing.expect(!std.mem.startsWith(u8, e, "src/main.zig"));
}

test "matchers follow the python regexes and repr quotes like python" {
    const zon = ".{ .version =\n \"0.5.0\", }";
    try std.testing.expectEqualStrings("0.5.0", matchQuoted(zon, ".version", false).?);
    try std.testing.expect(matchQuoted("  version = \"1\"", "version", true) == null);
    try std.testing.expectEqualStrings("1", matchQuoted("x\nversion=\"1\"", "version", true).?);
    try std.testing.expectEqualStrings("3", matchDecl("const v: u8 = 3;", "const v", "3").?);
    try std.testing.expect(matchDecl("const v := a;", "const v", "a") == null);
    const skill = "metadata:\n  version: \"2.0\"\n";
    try std.testing.expectEqualStrings("2.0", matchSkillVersion(skill).?);
    try std.testing.expect(matchSkillVersion("metadata:\nversion: 2\n") == null);
    try std.testing.expect(hasHardcodedDefault("default: 'v0.5'"));
    try std.testing.expect(!hasHardcodedDefault("default: ${{ github.action_ref }}"));
    var buf: [64]u8 = undefined;
    const a = try std.fmt.bufPrint(&buf, "{f}", .{Repr{ .s = "it's" }});
    try std.testing.expectEqualStrings("\"it's\"", a);
    const b = try std.fmt.bufPrint(&buf, "{f}", .{Repr{ .s = "a\\n" }});
    try std.testing.expectEqualStrings("'a\\\\n'", b);
}
