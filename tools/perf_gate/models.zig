//! Model tables and manifest loading: holdout / Arena / wild / GPU cases, the subtier
//! performance hierarchy, and the pinned-repo checkout helper behind `--allow-fetch`.

const proc = @import("proc.zig");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Ctx = proc.Ctx;
const Json = proc.Json;

pub const examples_url = "https://github.com/tlaplus/Examples.git";
pub const examples_sha = "59fd4c8af32d7e4d6787a5547a8955a0e0aa893e";

/// Exact Arena manifest rule (mirrors soasme/tlaplus-arena src/arena/examples.py).
const arena_skip = "specifications/ewd998/EWD998ChanTrace.cfg";
const arena_prefix = "specifications/";
const git_sha_shown: usize = 12;
const no_runtime = "99:99:99";

/// 14 diverse Arena canary models spanning every engine tier and hotspot.
pub const arena_canary_ids = [_][]const u8{
    "CheckpointCoordination/MCCheckpointCoordination",
    "SlushProtocol/SlushMedium",
    "ewd998/EWD998PCal",
    "KeyValueStore/MCKVsnap",
    "Huang/Huang",
    "cf1s-folklore/cf1s_folklore",
    "Bakery-Boulangerie/MCBoulanger",
    "transaction_commit/TwoPhase",
    "lamport_mutex/MCLamportMutex",
    "transaction_commit/PaxosCommit",
    "LeastCircularSubstring/MCLeastCircularSubstringMedium",
    "Bakery-Boulangerie/MCBakery",
    "GameOfLife/GameOfLife",
    "CoffeeCan/CoffeeCan1000Beans",
};

const SubtierRank = struct { name: []const u8, rank: i64 };

/// Explicit subtier performance hierarchy (higher is faster; promotion is always allowed).
const subtier_ranks = [_]SubtierRank{
    .{ .name = "unknown", .rank = 0 },
    .{ .name = "general_ast", .rank = 20 },
    .{ .name = "general_unpacked_vm", .rank = 40 },
    .{ .name = "general_packed_vm", .rank = 50 },
    .{ .name = "general_packed_jit", .rank = 60 },
    .{ .name = "jit_host_rt", .rank = 85 },
    .{ .name = "jit_pure", .rank = 90 },
    .{ .name = "gpu_sim", .rank = 92 },
    .{ .name = "gpu_metal_hash", .rank = 95 },
    .{ .name = "gpu_metal_dense", .rank = 100 },
    .{ .name = "gpu_hip_hash", .rank = 95 },
    .{ .name = "gpu_hip_dense", .rank = 100 },
    .{ .name = "symbolic", .rank = 80 },
    .{ .name = "simulate", .rank = 50 },
};

const violation_statuses = [_][]const u8{
    "invariant", "deadlock", "property", "action_property", "assumption", "assertion",
};

/// `SUBTIER_RANK.get(name, 0)`: names missing from the table rank as `unknown`.
pub fn subtierRank(name: []const u8) i64 {
    for (subtier_ranks) |entry| {
        if (std.mem.eql(u8, entry.name, name)) return entry.rank;
    }
    return 0;
}

pub fn isViolation(status: []const u8) bool {
    for (violation_statuses) |v| {
        if (std.mem.eql(u8, v, status)) return true;
    }
    return false;
}

pub fn isSafeMode(mode: ?[]const u8) bool {
    const m = mode orelse return false;
    return std.mem.eql(u8, m, "safe") or std.mem.eql(u8, m, "ReleaseSafe");
}

/// What an Arena model is expected to produce.
pub const Kind = enum { ok, violation };

pub const Case = struct {
    name: []const u8,
    spec: []const u8,
    cfg: ?[]const u8,
    expect_exact: ?[]const u8 = null,
    expect_kind: ?Kind = null,
    expect_distinct: ?i64 = null,
    arena_id: []const u8 = "",
};

pub fn holdoutDir(ctx: *const Ctx) ![]const u8 {
    return std.fs.path.join(ctx.a, &.{ ctx.root, "bench", "holdout" });
}

pub const Files = struct {
    spec: []const u8,
    cfg: []const u8,
};

/// `<holdout>/<stem>.tla` and `.cfg`.
pub fn holdoutFiles(ctx: *const Ctx, holdout: []const u8, stem: []const u8) !Files {
    return .{
        .spec = try std.fmt.allocPrint(ctx.a, "{s}/{s}.tla", .{ holdout, stem }),
        .cfg = try std.fmt.allocPrint(ctx.a, "{s}/{s}.cfg", .{ holdout, stem }),
    };
}

pub fn defaultCacheDir(ctx: *const Ctx) ![]const u8 {
    if (ctx.environ.get("TTLA_GATE_CACHE")) |env| {
        if (env.len > 0) return env;
    }
    const home = ctx.environ.get("HOME") orelse
        return proc.fatal(ctx, "HOME is unset; pass --cache-dir or set TTLA_GATE_CACHE", .{});
    return std.fs.path.join(ctx.a, &.{ home, ".cache", "tiger-tla-gate" });
}

fn arrItems(v: ?Json) []const Json {
    const val = v orelse return &.{};
    return switch (val) {
        .array => |arr| arr.items,
        else => &.{},
    };
}

fn needStr(ctx: *const Ctx, v: Json, key: []const u8, what: []const u8) ![]const u8 {
    return proc.strField(v, key) orelse
        return proc.fatal(ctx, "{s}: missing string field '{s}'", .{ what, key });
}

fn optInt(ctx: *const Ctx, v: Json, key: []const u8, what: []const u8) !?i64 {
    const raw = proc.objGet(v, key) orelse return null;
    if (raw == .null) return null;
    return proc.intOf(raw) orelse
        return proc.fatal(ctx, "{s}: field '{s}' is not an integer", .{ what, key });
}

/// `config` is optional; an empty string counts as absent (Python truthiness).
fn optPath(ctx: *const Ctx, root: []const u8, v: Json) !?[]const u8 {
    const cfg = proc.strField(v, "config") orelse return null;
    if (cfg.len == 0) return null;
    return try std.fs.path.join(ctx.a, &.{ root, cfg });
}

pub fn loadHoldoutCases(ctx: *const Ctx) ![]Case {
    const dir = try holdoutDir(ctx);
    const manifest = try std.fs.path.join(ctx.a, &.{ dir, "holdout.json" });
    const data = try proc.parseJsonFile(ctx, manifest);
    var out: std.ArrayList(Case) = .empty;
    for (arrItems(proc.objGet(data, "cases"))) |c| {
        const name = try needStr(ctx, c, "name", manifest);
        try out.append(ctx.a, .{
            .name = try std.fmt.allocPrint(ctx.a, "holdout/{s}", .{name}),
            .spec = try std.fs.path.join(ctx.a, &.{ dir, try needStr(ctx, c, "spec", manifest) }),
            .cfg = try optPath(ctx, dir, c),
            .expect_exact = try needStr(ctx, c, "expect", manifest),
            .expect_distinct = try optInt(ctx, c, "min_distinct", manifest),
        });
    }
    return out.items;
}

/// Fixed GPU ring: the verdicts and distinct counts the Metal path must reproduce.
pub fn gpuCases(ctx: *const Ctx) ![]const Case {
    const dir = try holdoutDir(ctx);
    const cases = [_]struct { name: []const u8, stem: []const u8, distinct: i64 }{
        .{ .name = "gpu/TokenBucketRateLimit", .stem = "TokenBucketRateLimit", .distinct = 13464 },
        .{ .name = "gpu/ColdStartMicro", .stem = "ColdStartMicro", .distinct = 4 },
    };
    const out = try ctx.a.alloc(Case, cases.len);
    for (cases, out) |c, *slot| {
        slot.* = .{
            .name = c.name,
            .spec = try std.fmt.allocPrint(ctx.a, "{s}/{s}.tla", .{ dir, c.stem }),
            .cfg = try std.fmt.allocPrint(ctx.a, "{s}/{s}.cfg", .{ dir, c.stem }),
            .expect_exact = "ok",
            .expect_distinct = c.distinct,
        };
    }
    return out;
}

// ---------------------------------------------------------------------------
// Arena (tlaplus/Examples manifests)
// ---------------------------------------------------------------------------

pub fn arenaExpect(result: []const u8) ?Kind {
    if (std.mem.eql(u8, result, "success")) return .ok;
    if (std.mem.eql(u8, result, "safety failure")) return .violation;
    if (std.mem.eql(u8, result, "liveness failure")) return .violation;
    return null;
}

/// `specifications/Foo/Bar.cfg` -> `Foo/Bar`.
fn arenaId(path: []const u8) []const u8 {
    const rest = if (std.mem.startsWith(u8, path, arena_prefix)) path[arena_prefix.len..] else path;
    return if (std.mem.endsWith(u8, rest, ".cfg")) rest[0 .. rest.len - ".cfg".len] else rest;
}

fn hasFeature(module: Json, feature: []const u8) bool {
    for (arrItems(proc.objGet(module, "features"))) |f| {
        if (proc.jsonStr(f)) |s| {
            if (std.mem.eql(u8, s, feature)) return true;
        }
    }
    return false;
}

const KeepError = error{ BadRuntime, MissingPath };

const Selected = struct { path: []const u8, kind: Kind };

/// The Arena inclusion rule: exhaustive search, known verdict, bounded runtime.
fn arenaSelect(module: Json, model: Json, max_runtime: []const u8) KeepError!?Selected {
    const mode = proc.strField(model, "mode") orelse return null;
    if (!std.mem.eql(u8, mode, "exhaustive search")) return null;
    const result = proc.strField(model, "result") orelse return null;
    const kind = arenaExpect(result) orelse return null;
    const runtime: []const u8 = if (proc.objGet(model, "runtime")) |r|
        proc.jsonStr(r) orelse return error.BadRuntime
    else
        no_runtime;
    if (std.mem.eql(u8, runtime, "unknown")) return null;
    if (std.mem.order(u8, runtime, max_runtime) == .gt) return null;
    if (hasFeature(module, "action composition")) return null;
    const path = proc.strField(model, "path") orelse return error.MissingPath;
    if (std.mem.eql(u8, path, arena_skip)) return null;
    return .{ .path = path, .kind = kind };
}

fn lessStr(_: void, l: []const u8, r: []const u8) bool {
    return std.mem.order(u8, l, r) == .lt;
}

fn nextEntry(ctx: *const Ctx, it: *std.Io.Dir.Iterator, base: []const u8) !?std.Io.Dir.Entry {
    return it.next(ctx.io) catch |e|
        return proc.fatal(ctx, "cannot list {s}: {s}", .{ base, @errorName(e) });
}

/// Sorted names of the sub-directories of `<examples>/specifications` holding a manifest.
fn manifestDirs(ctx: *const Ctx, examples_dir: []const u8) ![]const []const u8 {
    const base = try std.fs.path.join(ctx.a, &.{ examples_dir, "specifications" });
    var dir = std.Io.Dir.cwd().openDir(ctx.io, base, .{ .iterate = true }) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => return &.{},
        else => return proc.fatal(ctx, "cannot open {s}: {s}", .{ base, @errorName(e) }),
    };
    defer dir.close(ctx.io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try nextEntry(ctx, &it, base)) |entry| {
        if (entry.kind != .directory or std.mem.startsWith(u8, entry.name, ".")) continue;
        const manifest = try std.fs.path.join(ctx.a, &.{ base, entry.name, "manifest.json" });
        if (try proc.exists(ctx, manifest)) try names.append(ctx.a, try ctx.a.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, names.items, {}, lessStr);
    return names.items;
}

fn arenaCase(
    ctx: *const Ctx,
    examples_dir: []const u8,
    module: Json,
    sel: Selected,
    model: Json,
) !Case {
    const what = "Arena manifest model";
    const mid = arenaId(sel.path);
    const module_path = try needStr(ctx, module, "path", what);
    return .{
        .name = try std.fmt.allocPrint(ctx.a, "arena/{s}", .{mid}),
        .arena_id = mid,
        .spec = try std.fs.path.join(ctx.a, &.{ examples_dir, module_path }),
        .cfg = try std.fs.path.join(ctx.a, &.{ examples_dir, sel.path }),
        .expect_kind = sel.kind,
        .expect_distinct = try optInt(ctx, model, "distinctStates", what),
    };
}

fn selectOrFatal(
    ctx: *const Ctx,
    manifest: []const u8,
    module: Json,
    model: Json,
    max_runtime: []const u8,
) !?Selected {
    return arenaSelect(module, model, max_runtime) catch |e| switch (e) {
        error.BadRuntime => {
            return proc.fatal(ctx, "{s}: model runtime is not a string", .{manifest});
        },
        error.MissingPath => return proc.fatal(ctx, "{s}: model has no path", .{manifest}),
    };
}

pub fn loadArenaModels(
    ctx: *const Ctx,
    examples_dir: []const u8,
    max_runtime: []const u8,
) ![]Case {
    var found: std.ArrayList(Case) = .empty;
    for (try manifestDirs(ctx, examples_dir)) |name| {
        const manifest = try std.fs.path.join(
            ctx.a,
            &.{ examples_dir, "specifications", name, "manifest.json" },
        );
        const data = try proc.parseJsonFile(ctx, manifest);
        for (arrItems(proc.objGet(data, "modules"))) |module| {
            for (arrItems(proc.objGet(module, "models"))) |model| {
                const sel = try selectOrFatal(ctx, manifest, module, model, max_runtime);
                const picked = sel orelse continue;
                try found.append(ctx.a, try arenaCase(ctx, examples_dir, module, picked, model));
            }
        }
    }
    return found.items;
}

// ---------------------------------------------------------------------------
// wild corpus + pinned checkouts
// ---------------------------------------------------------------------------

fn git(ctx: *const Ctx, args: []const []const u8) !proc.Plain {
    const argv = try std.mem.concat(ctx.a, []const u8, &.{ &.{"git"}, args });
    return proc.runPlain(ctx, argv, null) catch |e|
        return proc.fatal(ctx, "git {s} failed to run: {s}", .{ args[0], @errorName(e) });
}

fn gitOk(ctx: *const Ctx, args: []const []const u8) !void {
    const r = try git(ctx, args);
    if (r.code == 0) return;
    const text = std.mem.trim(u8, r.stderr, proc.trim_set);
    return proc.fatal(ctx, "git {s} exited {d}: {s}", .{ args[0], r.code, text });
}

fn headIs(ctx: *const Ctx, dest: []const u8, sha: []const u8) !bool {
    const r = try git(ctx, &.{ "-C", dest, "rev-parse", "HEAD" });
    return r.code == 0 and std.mem.eql(u8, std.mem.trim(u8, r.stdout, proc.trim_set), sha);
}

/// A checkout of `url` at exactly `sha` under `dest`, fetching only when `allow_fetch`.
pub fn ensureGitCheckout(
    ctx: *const Ctx,
    url: []const u8,
    sha: []const u8,
    dest: []const u8,
    allow_fetch: bool,
) ![]const u8 {
    if (try proc.exists(ctx, dest) and try headIs(ctx, dest, sha)) return dest;
    if (!allow_fetch) {
        return proc.fatal(
            ctx,
            "Missing pinned repo checkout at {s} ({s}@{s}); pass --allow-fetch or --examples-dir.",
            .{ dest, url, sha[0..@min(sha.len, git_sha_shown)] },
        );
    }
    if (std.fs.path.dirname(dest)) |parent| try proc.ensureDir(ctx, parent);
    if (!try proc.exists(ctx, dest)) {
        try gitOk(ctx, &.{ "init", "-q", dest });
        try gitOk(ctx, &.{ "-C", dest, "remote", "add", "origin", url });
    }
    try gitOk(ctx, &.{ "-C", dest, "fetch", "--depth", "1", "origin", sha });
    try gitOk(ctx, &.{ "-C", dest, "checkout", "-q", "--detach", sha });
    return dest;
}

const RepoPath = struct { name: []const u8, path: []const u8 };

fn wildRepos(
    ctx: *const Ctx,
    data: Json,
    cache_dir: []const u8,
    allow_fetch: bool,
) ![]const RepoPath {
    const repos = proc.objGet(data, "repos") orelse .null;
    if (repos != .object) return proc.fatal(ctx, "wild manifest: 'repos' is not an object", .{});
    var out: std.ArrayList(RepoPath) = .empty;
    for (repos.object.keys(), repos.object.values()) |name, info| {
        const dest = try std.fs.path.join(ctx.a, &.{ cache_dir, "wild", name });
        const url = try needStr(ctx, info, "url", name);
        const sha = try needStr(ctx, info, "sha", name);
        const path = try ensureGitCheckout(ctx, url, sha, dest, allow_fetch);
        try out.append(ctx.a, .{ .name = name, .path = path });
    }
    return out.items;
}

fn repoRoot(repos: []const RepoPath, name: []const u8) ?[]const u8 {
    for (repos) |r| {
        if (std.mem.eql(u8, r.name, name)) return r.path;
    }
    return null;
}

pub fn loadWildCases(ctx: *const Ctx, cache_dir: []const u8, allow_fetch: bool) ![]Case {
    const manifest = try std.fs.path.join(ctx.a, &.{ ctx.root, "bench", "wild_holdout.json" });
    const data = try proc.parseJsonFile(ctx, manifest);
    const repos = try wildRepos(ctx, data, cache_dir, allow_fetch);
    var out: std.ArrayList(Case) = .empty;
    for (arrItems(proc.objGet(data, "cases"))) |c| {
        const repo = try needStr(ctx, c, "repo", manifest);
        const root = repoRoot(repos, repo) orelse
            return proc.fatal(ctx, "{s}: case references unknown repo '{s}'", .{ manifest, repo });
        const name = try needStr(ctx, c, "name", manifest);
        try out.append(ctx.a, .{
            .name = try std.fmt.allocPrint(ctx.a, "wild/{s}", .{name}),
            .spec = try std.fs.path.join(ctx.a, &.{ root, try needStr(ctx, c, "spec", manifest) }),
            .cfg = try optPath(ctx, root, c),
        });
    }
    return out.items;
}

fn parse(a: Allocator, text: []const u8) !Json {
    return std.json.parseFromSliceLeaky(Json, a, text, .{});
}

test "subtier ranks keep promotions upward and unknown names at zero" {
    try std.testing.expectEqual(@as(i64, 100), subtierRank("gpu_metal_dense"));
    try std.testing.expectEqual(@as(i64, 90), subtierRank("jit_pure"));
    try std.testing.expect(subtierRank("jit_pure") > subtierRank("general_packed_jit"));
    try std.testing.expect(subtierRank("symbolic") < subtierRank("jit_host_rt"));
    try std.testing.expectEqual(subtierRank("simulate"), subtierRank("general_packed_vm"));
    try std.testing.expectEqual(@as(i64, 0), subtierRank("brand_new_tier"));
}

test "verdict and build-mode helpers" {
    try std.testing.expect(isViolation("deadlock"));
    try std.testing.expect(isViolation("action_property"));
    try std.testing.expect(!isViolation("ok"));
    try std.testing.expect(isSafeMode("safe") and isSafeMode("ReleaseSafe"));
    try std.testing.expect(!isSafeMode("fast") and !isSafeMode(null));
    try std.testing.expectEqual(@as(?Kind, .violation), arenaExpect("liveness failure"));
    try std.testing.expect(arenaExpect("unknown result") == null);
}

test "arenaId strips the specifications prefix and cfg suffix" {
    try std.testing.expectEqualStrings("Huang/Huang", arenaId("specifications/Huang/Huang.cfg"));
    try std.testing.expectEqualStrings("a/b", arenaId("a/b"));
}

test "arenaSelect applies the exact manifest rules" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const head = "{\"mode\":\"exhaustive search\",\"result\":\"success\",";
    const tail = "\"path\":\"specifications/X/X.cfg\"}";
    const plain = try parse(a, "{\"path\":\"specifications/X/X.tla\"}");
    const composed = try parse(a, "{\"features\":[\"pluscal\",\"action composition\"]}");
    const ok = try parse(a, head ++ "\"runtime\":\"00:00:05\"," ++ tail);
    const slow = try parse(a, head ++ "\"runtime\":\"00:02:00\"," ++ tail);
    const unknown = try parse(a, head ++ "\"runtime\":\"unknown\"," ++ tail);
    const skipped = try parse(a, head ++ "\"runtime\":\"00:00:05\",\"path\":\"" ++
        arena_skip ++ "\"}");
    const bad = try parse(a, head ++ "\"runtime\":5}");
    const picked = (try arenaSelect(plain, ok, "00:01:00")).?;
    try std.testing.expectEqual(Kind.ok, picked.kind);
    try std.testing.expectEqualStrings("specifications/X/X.cfg", picked.path);
    try std.testing.expect(try arenaSelect(plain, slow, "00:01:00") == null);
    try std.testing.expect(try arenaSelect(plain, unknown, "00:01:00") == null);
    try std.testing.expect(try arenaSelect(composed, ok, "00:01:00") == null);
    try std.testing.expect(try arenaSelect(plain, skipped, "00:01:00") == null);
    try std.testing.expectError(error.BadRuntime, arenaSelect(plain, bad, "00:01:00"));
}
