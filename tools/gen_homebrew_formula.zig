//! Update Formula/tiger-tla.rb, flake.nix, npm/pypi/MCP manifests, and skills from a release
//! SHA256SUMS.txt. Port of packaging/gen_homebrew_formula.py. Run from the repo root:
//!   gen_homebrew_formula <version-tag, e.g. v0.5.0> <SHA256SUMS.txt>
//! Unlike the Python tool it never downloads SHA256SUMS.txt; the file argument is required.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

const file_max_bytes: usize = 16 * 1024 * 1024;
const repo_slug = "voiys/tiger-tla";
const required = [_][]const u8{
    "tiger-tla-aarch64-macos.tar.gz",
    "tiger-tla-x86_64-macos.tar.gz",
    "tiger-tla-aarch64-linux-musl.tar.gz",
    "tiger-tla-x86_64-linux-musl.tar.gz",
    "tiger-tla-x86_64-windows.zip",
};
const tar_suffix = ".tar.gz";
const smoke_cmd = "#{bin}/ttla -workers 1 #{testpath}/Smoke.tla";
const pc_path = "lib/pkgconfig/tiger_tla.pc";
const checksum_dirs = [_][]const u8{
    "packaging/npm",
    "packaging/npm-ttla",
    "packaging/pypi/src/tiger_tla",
};
const package_jsons = [_][]const u8{
    "packaging/npm/package.json",
    "packaging/npm-ttla/package.json",
    "sdk/js/package.json",
};

const Sum = struct { name: []const u8, hex: []const u8 };

/// `PREFIX\s*=\s*"[^"]+"` (flex) or `PREFIX = "[^"]+"` (not flex), optionally followed by `;`.
const Assign = struct {
    prefix: []const u8,
    flex: bool = true,
    anchored: bool = false,
    semi: bool = false,
};
const Span = struct { start: usize, end: usize };

const Ctx = struct {
    arena: Allocator,
    io: std.Io,
    root: std.Io.Dir,
    ver: []const u8 = "",

    fn readOpt(self: *Ctx, rel: []const u8) !?[]u8 {
        assert(rel.len > 0);
        assert(rel[0] != '/');
        const limit: std.Io.Limit = .limited(file_max_bytes);
        return self.root.readFileAlloc(self.io, rel, self.arena, limit) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
    }

    fn write(self: *Ctx, rel: []const u8, data: []const u8) !void {
        assert(rel.len > 0);
        assert(data.len > 0);
        try self.root.writeFile(self.io, .{ .sub_path = rel, .data = data });
    }

    fn dirExists(self: *Ctx, rel: []const u8) !bool {
        assert(rel.len > 0);
        assert(rel[0] != '/');
        self.root.access(self.io, rel, .{}) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        };
        return true;
    }
};

/// Python `splitlines()` + `strip().split()`; keeps lines with exactly two tokens (last wins).
fn parseSums(arena: Allocator, text: []const u8) ![]Sum {
    assert(text.len <= file_max_bytes);
    var list: std.ArrayList(Sum) = .empty;
    var lines = std.mem.tokenizeAny(u8, text, "\n\r\x0b\x0c\x1c\x1d\x1e");
    while (lines.next()) |line| {
        var toks = std.mem.tokenizeAny(u8, line, " \t\x1f");
        const hex = toks.next() orelse continue;
        const name = toks.next() orelse continue;
        if (toks.next() != null) continue;
        try list.append(arena, .{ .name = name, .hex = hex });
    }
    return list.items;
}

fn lookup(sums: []const Sum, name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    assert(sums.len < file_max_bytes);
    var i = sums.len;
    while (i > 0) {
        i -= 1;
        if (std.mem.eql(u8, sums[i].name, name)) return sums[i].hex;
    }
    return null;
}

fn hexToSri(arena: Allocator, hex: []const u8) ![]u8 {
    const prefix = "sha256-";
    assert(hex.len <= file_max_bytes);
    const raw = try arena.alloc(u8, hex.len / 2);
    const bytes = std.fmt.hexToBytes(raw, hex) catch return error.InvalidHexDigest;
    const enc = std.base64.standard.Encoder;
    const out = try arena.alloc(u8, prefix.len + enc.calcSize(bytes.len));
    @memcpy(out[0..prefix.len], prefix);
    const tail = enc.encode(out[prefix.len..], bytes);
    assert(prefix.len + tail.len == out.len);
    return out;
}

fn renderFormula(arena: Allocator, tag: []const u8, ver: []const u8, sums: []const Sum) ![]u8 {
    assert(tag.len > 0);
    assert(sums.len >= 4);
    const dl = "https://github.com/{s}/releases/download/{s}";
    const base = try std.fmt.allocPrint(arena, dl, .{ repo_slug, tag });
    const arm_mac = lookup(sums, required[0]) orelse return error.MissingChecksum;
    const x64_mac = lookup(sums, required[1]) orelse return error.MissingChecksum;
    const arm_linux = lookup(sums, required[2]) orelse return error.MissingChecksum;
    const x64_linux = lookup(sums, required[3]) orelse return error.MissingChecksum;
    return std.fmt.allocPrint(arena, formula_tpl, .{
        .ver = ver,
        .base = base,
        .pc = pc_path,
        .smoke = smoke_cmd,
        .sha_arm_mac = arm_mac,
        .sha_x64_mac = x64_mac,
        .sha_arm_linux = arm_linux,
        .sha_x64_linux = x64_linux,
    });
}

/// First match of `a` in `text` (Python re.search); null when absent.
fn findAssign(text: []const u8, a: Assign) ?Span {
    assert(a.prefix.len > 0);
    assert(text.len <= file_max_bytes);
    var from: usize = 0;
    while (std.mem.find(u8, text[from..], a.prefix)) |rel| {
        const pos = from + rel;
        from = pos + 1;
        if (a.anchored and pos > 0 and text[pos - 1] != '\n') continue;
        var i = pos + a.prefix.len;
        if (a.flex) {
            i = skipSpace(text, i);
            if (i >= text.len or text[i] != '=') continue;
            i = skipSpace(text, i + 1);
        } else {
            if (!std.mem.startsWith(u8, text[i..], " = ")) continue;
            i += 3;
        }
        if (i >= text.len or text[i] != '"') continue;
        const close = std.mem.findScalar(u8, text[i + 1 ..], '"') orelse continue;
        if (close == 0) continue;
        var end = i + close + 2;
        if (a.semi) {
            if (end >= text.len or text[end] != ';') continue;
            end += 1;
        }
        return .{ .start = pos, .end = end };
    }
    return null;
}

fn skipSpace(text: []const u8, start: usize) usize {
    assert(start <= text.len);
    var i = start;
    while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
    assert(i >= start);
    assert(i <= text.len);
    return i;
}

/// Python `re.sub(PATTERN, 'PREFIX = "VER"[;]', text, count=1)`.
fn subVersion(arena: Allocator, text: []const u8, a: Assign, ver: []const u8) ![]u8 {
    assert(ver.len > 0);
    const m = findAssign(text, a) orelse return arena.dupe(u8, text);
    const semi: []const u8 = if (a.semi) ";" else "";
    const fmt = "{s}{s} = \"{s}\"{s}{s}";
    const parts = .{ text[0..m.start], a.prefix, ver, semi, text[m.end..] };
    return std.fmt.allocPrint(arena, fmt, parts);
}

/// Python `re.sub(r'(asset = "ASSET";\s*sha256 = )"[^"]+";', r'\1"SRI";', text)` (all matches).
fn subFlakeSha(arena: Allocator, text: []const u8, asset: []const u8, sri: []const u8) ![]u8 {
    const key = "sha256 = ";
    assert(asset.len > 0);
    assert(sri.len > 0);
    const needle = try std.fmt.allocPrint(arena, "asset = \"{s}\";", .{asset});
    var out: std.ArrayList(u8) = .empty;
    var copied: usize = 0;
    var from: usize = 0;
    while (std.mem.find(u8, text[from..], needle)) |rel| {
        const at = from + rel;
        from = at + 1;
        const i = skipSpace(text, at + needle.len);
        if (!std.mem.startsWith(u8, text[i..], key)) continue;
        const q = i + key.len;
        if (q >= text.len or text[q] != '"') continue;
        const close = std.mem.findScalar(u8, text[q + 1 ..], '"') orelse continue;
        const end = q + close + 2;
        if (close == 0 or end >= text.len or text[end] != ';') continue;
        try out.appendSlice(arena, text[copied..q]);
        try out.print(arena, "\"{s}\";", .{sri});
        copied = end + 1;
        from = copied;
    }
    try out.appendSlice(arena, text[copied..]);
    return out.items;
}

fn checksumJson(arena: Allocator, tag: []const u8, sums: []const Sum) ![]u8 {
    assert(tag.len > 0);
    assert(sums.len >= required.len);
    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    const opts: std.json.Stringify.Options = .{ .escape_unicode = true };
    try w.writeAll("{\n  \"tag\": ");
    try std.json.Stringify.encodeJsonString(tag, opts, w);
    try w.print(",\n  \"repo\": \"{s}\",\n  \"sha256\": {{", .{repo_slug});
    for (required, 0..) |name, i| {
        const hex = lookup(sums, name) orelse return error.MissingChecksum;
        try w.writeAll(if (i == 0) "\n    " else ",\n    ");
        try std.json.Stringify.encodeJsonString(name, opts, w);
        try w.writeAll(": ");
        try std.json.Stringify.encodeJsonString(hex, opts, w);
    }
    try w.writeAll("\n  }\n}\n");
    return aw.toOwnedSlice();
}

/// Set `version` (and each `packages[].version`) and re-dump like json.dumps(indent=2).
fn bumpJson(ctx: *Ctx, rel: []const u8, with_packages: bool) !void {
    assert(ctx.ver.len > 0);
    assert(rel.len > 0);
    const bytes = (try ctx.readOpt(rel)) orelse return;
    const parse_opts: std.json.ParseOptions = .{ .parse_numbers = false };
    var data = try std.json.parseFromSliceLeaky(Value, ctx.arena, bytes, parse_opts);
    if (data != .object) return error.NotJsonObject;
    try data.object.put(ctx.arena, "version", .{ .string = ctx.ver });
    if (with_packages) {
        if (data.object.getPtr("packages")) |pk| {
            if (pk.* != .array) return error.InvalidPackages;
            for (pk.array.items) |*entry| {
                if (entry.* != .object) return error.InvalidPackages;
                try entry.object.put(ctx.arena, "version", .{ .string = ctx.ver });
            }
        }
    }
    const json_opts: std.json.Stringify.Options = .{
        .whitespace = .indent_2,
        .escape_unicode = true,
    };
    const text = try std.json.Stringify.valueAlloc(ctx.arena, data, json_opts);
    try ctx.write(rel, try std.fmt.allocPrint(ctx.arena, "{s}\n", .{text}));
}

fn substFile(ctx: *Ctx, rel: []const u8, a: Assign) !void {
    assert(ctx.ver.len > 0);
    assert(rel.len > 0);
    const text = (try ctx.readOpt(rel)) orelse return;
    try ctx.write(rel, try subVersion(ctx.arena, text, a, ctx.ver));
}

fn updateFlake(ctx: *Ctx, sums: []const Sum) !void {
    assert(ctx.ver.len > 0);
    assert(sums.len >= 4);
    var text = (try ctx.readOpt("flake.nix")) orelse return;
    const ver_assign: Assign = .{ .prefix = "version", .flex = false, .semi = true };
    text = try subVersion(ctx.arena, text, ver_assign, ctx.ver);
    for (required[0..4]) |archive| {
        const hex = lookup(sums, archive) orelse return error.MissingChecksum;
        const sri = try hexToSri(ctx.arena, hex);
        text = try subFlakeSha(ctx.arena, text, archive[0 .. archive.len - tar_suffix.len], sri);
    }
    try ctx.write("flake.nix", text);
}

/// Rewrite every managed file; `sums` must already contain all `required` names.
fn generate(ctx: *Ctx, tag: []const u8, sums: []const Sum) !void {
    assert(sums.len >= required.len);
    const ver = std.mem.trimStart(u8, tag, "v");
    if (tag.len == 0 or ver.len == 0) return error.InvalidTag;
    ctx.ver = ver;
    try ctx.root.createDirPath(ctx.io, "Formula");
    try ctx.write("Formula/tiger-tla.rb", try renderFormula(ctx.arena, tag, ctx.ver, sums));
    try updateFlake(ctx, sums);
    const payload = try checksumJson(ctx.arena, tag, sums);
    for (checksum_dirs) |dir| {
        if (!try ctx.dirExists(dir)) continue;
        try ctx.write(try std.fmt.allocPrint(ctx.arena, "{s}/checksums.json", .{dir}), payload);
    }
    for (package_jsons) |rel| try bumpJson(ctx, rel, false);
    try bumpJson(ctx, "server.json", true);
    try substFile(ctx, "packaging/pypi/pyproject.toml", .{ .prefix = "version", .anchored = true });
    const init_py = "packaging/pypi/src/tiger_tla/__init__.py";
    try substFile(ctx, init_py, .{ .prefix = "__version__", .anchored = true });
    try substFile(ctx, "site/src/facts/identity.ts", .{ .prefix = "export const VERSION" });
}

pub fn main(init: std.process.Init.Minimal) !u8 {
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena_state.deinit();
    var out_buf: [1024]u8 = undefined;
    var err_buf: [1024]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    var err_w = std.Io.File.stderr().writer(io, &err_buf);
    var args = try init.args.iterateAllocator(arena_state.allocator());
    _ = args.next();
    const tag = args.next() orelse {
        const usage = "usage: gen_homebrew_formula <version-tag, e.g. v0.5.0> <SHA256SUMS.txt>\n";
        try err_w.interface.writeAll(usage);
        try err_w.interface.flush();
        return 2;
    };
    if (tag.len == 0 or std.mem.trimStart(u8, tag, "v").len == 0) {
        try err_w.interface.print("error: invalid version tag '{s}'\n", .{tag});
        try err_w.interface.flush();
        return 2;
    }
    const sums_path = args.next() orelse {
        try err_w.interface.writeAll("error: SHA256SUMS.txt path is required (no network fetch)\n");
        try err_w.interface.flush();
        return 2;
    };
    var ctx: Ctx = .{ .arena = arena_state.allocator(), .io = io, .root = std.Io.Dir.cwd() };
    const limit: std.Io.Limit = .limited(file_max_bytes);
    const text = try ctx.root.readFileAlloc(io, sums_path, ctx.arena, limit);
    const sums = try parseSums(ctx.arena, text);
    for (required) |name| {
        if (lookup(sums, name) != null) continue;
        try err_w.interface.print("error: missing {s} in SHA256SUMS.txt\n", .{name});
        try err_w.interface.flush();
        return 1;
    }
    try generate(&ctx, tag, sums);
    const done = "Updated Formula/tiger-tla.rb, flake.nix, npm/pypi/MCP manifests, " ++
        "and skills for {s}\n";
    try out.interface.print(done, .{tag});
    try out.interface.flush();
    return 0;
}

const formula_tpl =
    \\class TigerTla < Formula
    \\  desc "TLA+ and PlusCal model checker, compatible with TLC"
    \\  homepage "https://github.com/voiys/tiger-tla"
    \\  version "{[ver]s}"
    \\  license :cannot_represent
    \\
    \\  on_macos do
    \\    if Hardware::CPU.arm?
    \\      url "{[base]s}/tiger-tla-aarch64-macos.tar.gz"
    \\      sha256 "{[sha_arm_mac]s}"
    \\    else
    \\      url "{[base]s}/tiger-tla-x86_64-macos.tar.gz"
    \\      sha256 "{[sha_x64_mac]s}"
    \\    end
    \\  end
    \\
    \\  on_linux do
    \\    if Hardware::CPU.arm?
    \\      url "{[base]s}/tiger-tla-aarch64-linux-musl.tar.gz"
    \\      sha256 "{[sha_arm_linux]s}"
    \\    else
    \\      url "{[base]s}/tiger-tla-x86_64-linux-musl.tar.gz"
    \\      sha256 "{[sha_x64_linux]s}"
    \\    end
    \\  end
    \\
    \\  def install
    \\    if File.exist?("ttla")
    \\      bin.install "ttla"
    \\    else
    \\      bin.install "tiger-tla" => "ttla"
    \\    end
    \\    bin.install_symlink "ttla" => "tiger-tla"
    \\    lib.install "lib/libtiger_tla.a" if File.exist?("lib/libtiger_tla.a")
    \\    lib.install Dir["lib/libtiger_tla*.dylib", "lib/libtiger_tla*.so*"]
    \\    (lib/"pkgconfig").install "{[pc]s}" if File.exist?("{[pc]s}")
    \\    include.install "include/tiger_tla.h" if File.exist?("include/tiger_tla.h")
    \\    include.install "include/tiger_tla.hpp" if File.exist?("include/tiger_tla.hpp")
    \\  end
    \\
    \\  test do
    \\    assert_match "tiger-tla", shell_output("#{{bin}}/ttla --version")
    \\    assert_match "tiger-tla", shell_output("#{{bin}}/tiger-tla --version")
    \\    (testpath/"Smoke.tla").write <<~TLA
    \\      ---- MODULE Smoke ----
    \\      EXTENDS Naturals
    \\      VARIABLE x
    \\      Init == x = 0
    \\      Next == x < 3 /\\ x' = x + 1
    \\      Inv == x <= 3
    \\      ====
    \\    TLA
    \\    (testpath/"Smoke.cfg").write <<~CFG
    \\      INIT Init
    \\      NEXT Next
    \\      INVARIANT Inv
    \\      CHECK_DEADLOCK FALSE
    \\    CFG
    \\    assert_match "4 distinct states", shell_output("{[smoke]s}")
    \\  end
    \\end
++ "\n";

const hx = [_][]const u8{
    "1111111111111111111111111111111111111111111111111111111111111111",
    "2222222222222222222222222222222222222222222222222222222222222222",
    "3333333333333333333333333333333333333333333333333333333333333333",
    "4444444444444444444444444444444444444444444444444444444444444444",
    "5555555555555555555555555555555555555555555555555555555555555555",
};
const sums_txt = hx[0] ++ "  tiger-tla-aarch64-macos.tar.gz\n" ++
    hx[1] ++ "  tiger-tla-x86_64-macos.tar.gz\r\n" ++
    hx[2] ++ "  tiger-tla-aarch64-linux-musl.tar.gz\n" ++
    hx[3] ++ "  tiger-tla-x86_64-linux-musl.tar.gz\n" ++
    hx[4] ++ "  tiger-tla-x86_64-windows.zip\n";

fn putFile(dir: std.Io.Dir, io: std.Io, path: []const u8, data: []const u8) !void {
    assert(path.len > 0);
    if (std.fs.path.dirname(path)) |parent| try dir.createDirPath(io, parent);
    try dir.writeFile(io, .{ .sub_path = path, .data = data });
}

fn has(hay: []const u8, needle: []const u8) bool {
    return std.mem.find(u8, hay, needle) != null;
}

fn expectFile(ctx: *Ctx, rel: []const u8, want: []const u8) !void {
    const got = (try ctx.readOpt(rel)) orelse return error.TestExpectedFile;
    try std.testing.expectEqualStrings(want, got);
}

test "parseSums keeps two-token lines and the last duplicate" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const sums = try parseSums(arena_state.allocator(), "a  x\r\nbad\nc d e\n\n  b\tx  \n");
    try std.testing.expectEqual(@as(usize, 2), sums.len);
    try std.testing.expectEqualStrings("b", lookup(sums, "x").?);
    try std.testing.expect(lookup(sums, "d") == null);
}

test "hexToSri matches python base64 of the raw digest" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const zeros = "0000000000000000000000000000000000000000000000000000000000000000";
    const zeros_sri = "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
    try std.testing.expectEqualStrings("sha256-//8=", try hexToSri(arena, "ffff"));
    try std.testing.expectEqualStrings(zeros_sri, try hexToSri(arena, zeros));
    try std.testing.expectError(error.InvalidHexDigest, hexToSri(arena, "zz"));
}

test "renderFormula fills the template byte-for-byte" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const sums = try parseSums(arena, sums_txt);
    const out = try renderFormula(arena, "v9.8.7", "9.8.7", sums);
    const dl = "https://github.com/voiys/tiger-tla/releases/download/v9.8.7/";
    try std.testing.expect(has(out, "  version \"9.8.7\"\n"));
    try std.testing.expect(has(out, "url \"" ++ dl ++ "tiger-tla-x86_64-macos.tar.gz\"\n"));
    try std.testing.expect(has(out, "      sha256 \"" ++ hx[2] ++ "\"\n"));
    try std.testing.expect(has(out, "shell_output(\"#{bin}/ttla --version\")"));
    try std.testing.expect(has(out, "shell_output(\"" ++ smoke_cmd ++ "\")"));
    try std.testing.expect(has(out, "Next == x < 3 /\\\\ x' = x + 1\n"));
    try std.testing.expect(!has(out, hx[4]));
    try std.testing.expect(std.mem.endsWith(u8, out, "  end\nend\n"));
    try std.testing.expectEqual(@as(usize, 61), std.mem.count(u8, out, "\n"));
}

test "flake and version substitutions follow the python regexes" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const flake = "version = \"0.1\";\nversion = \"0.2\";\n" ++
        "{ asset = \"a-b\";\n  sha256 = \"old\"; }\n{ asset = \"a-b-c\";\n  sha256 = \"keep\"; }\n";
    const lit: Assign = .{ .prefix = "version", .flex = false, .semi = true };
    const v = try subVersion(arena, flake, lit, "9");
    try std.testing.expect(std.mem.startsWith(u8, v, "version = \"9\";\nversion = \"0.2\";\n"));
    const s = try subFlakeSha(arena, v, "a-b", "sha256-NEW=");
    try std.testing.expect(has(s, "asset = \"a-b\";\n  sha256 = \"sha256-NEW=\"; }"));
    try std.testing.expect(has(s, "sha256 = \"keep\""));
    const flex: Assign = .{ .prefix = "version", .anchored = true };
    const py = try subVersion(arena, "x = 1\n  version  =\n \"1.0\"\nversion=\"2\"\n", flex, "7");
    try std.testing.expectEqualStrings("x = 1\n  version  =\n \"1.0\"\nversion = \"7\"\n", py);
    try std.testing.expectEqualStrings("no match", try subVersion(arena, "no match", flex, "7"));
}

test "generate rewrites every managed file and skips absent ones" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const d = tmp.dir;
    try putFile(d, io, "flake.nix", "{\n  version = \"0.1.0\";\n" ++
        "  x = { asset = \"tiger-tla-aarch64-macos\";\n    sha256 = \"old\"; };\n}\n");
    const pkg = "{\"name\":\"a\",\"version\":\"0\",\"list\":[],\"o\":{}}";
    try putFile(d, io, "packaging/npm/package.json", pkg);
    const srv_in = "{\"version\":\"0\",\"packages\":[{\"version\":\"0\",\"x\":\"\\u00e9\"}]}";
    try putFile(d, io, "server.json", srv_in);
    try putFile(d, io, "packaging/pypi/pyproject.toml", "[project]\nversion = \"0.0.1\"\n");
    try putFile(d, io, "packaging/pypi/src/tiger_tla/__init__.py", "__version__ = \"0.0.1\"\n");
    try putFile(d, io, "site/src/facts/identity.ts", "export const VERSION=\"0.0.1\";\n");
    var ctx: Ctx = .{ .arena = arena_state.allocator(), .io = io, .root = d };
    try generate(&ctx, "v1.2.3", try parseSums(ctx.arena, sums_txt));
    try std.testing.expectEqualStrings("1.2.3", ctx.ver);
    const pkg_want = "{\n  \"name\": \"a\",\n  \"version\": \"1.2.3\",\n" ++
        "  \"list\": [],\n  \"o\": {}\n}\n";
    try expectFile(&ctx, "packaging/npm/package.json", pkg_want);
    const srv = (try ctx.readOpt("server.json")).?;
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, srv, "\"version\": \"1.2.3\""));
    try std.testing.expect(has(srv, "\"x\": \"\\u00e9\""));
    const sri = try hexToSri(ctx.arena, hx[0]);
    const flake = (try ctx.readOpt("flake.nix")).?;
    try std.testing.expect(has(flake, "version = \"1.2.3\";"));
    const sha_line = try std.fmt.allocPrint(ctx.arena, "sha256 = \"{s}\";", .{sri});
    try std.testing.expect(has(flake, sha_line));
    try expectFile(&ctx, "packaging/pypi/pyproject.toml", "[project]\nversion = \"1.2.3\"\n");
    try expectFile(&ctx, "packaging/pypi/src/tiger_tla/__init__.py", "__version__ = \"1.2.3\"\n");
    try expectFile(&ctx, "site/src/facts/identity.ts", "export const VERSION = \"1.2.3\";\n");
    const want = "{\n  \"tag\": \"v1.2.3\",\n  \"repo\": \"voiys/tiger-tla\",\n  \"sha256\": {\n" ++
        "    \"tiger-tla-aarch64-macos.tar.gz\": \"" ++ hx[0] ++ "\",\n" ++
        "    \"tiger-tla-x86_64-macos.tar.gz\": \"" ++ hx[1] ++ "\",\n" ++
        "    \"tiger-tla-aarch64-linux-musl.tar.gz\": \"" ++ hx[2] ++ "\",\n" ++
        "    \"tiger-tla-x86_64-linux-musl.tar.gz\": \"" ++ hx[3] ++ "\",\n" ++
        "    \"tiger-tla-x86_64-windows.zip\": \"" ++ hx[4] ++ "\"\n  }\n}\n";
    try expectFile(&ctx, "packaging/npm/checksums.json", want);
    try expectFile(&ctx, "packaging/pypi/src/tiger_tla/checksums.json", want);
    try std.testing.expect(try ctx.readOpt("packaging/npm-ttla/checksums.json") == null);
    try std.testing.expect(try ctx.readOpt("sdk/js/package.json") == null);
}
