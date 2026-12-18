//! jscpd duplication plumbing and the refactor-safe precommit ratchet.
//!
//! Precommit runs Type-1 (exact) and Type-2 (`--ignore-identifiers=consistent
//! --ignore-literals`, import blocks filtered) clone detection over `src/` in parallel and
//! passes only if neither the total nor any target file's unique duplicated-line count
//! grew past the committed baseline. The sweep report lives in `jscpd_sweep.zig`.
//!
//! Everything fails loud: missing baseline, missing jscpd, unexpected jscpd exit,
//! unresolvable clone file names, timeouts.

const std = @import("std");
const proc = @import("proc.zig");
const jsonx = @import("jsonx.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;
const Json = proc.Json;

pub const src_dir = "src";
const companion_name = "hygiene-baseline.json";
pub const update_hint = "tiger-lint --mode jscpd-ratchet --update-baseline";
pub const err_prefix = "jscpd_ratchet: ERROR: ";
const jscpd_timeout_s: i64 = 60;
/// Oldest jscpd this runner supports; older builds lack flags or change the report format.
const min_version = [3]u32{ 5, 4, 4 };
const min_version_text = "5.4.4";
const max_listed: usize = 25;
/// Largest line/token/count value accepted from jscpd or baseline JSON; keeps all later
/// arithmetic (sums, `tokens * 2`) far from `i64` overflow.
const max_report_int: i64 = 1 << 40;

const Strs = []const []const u8;

pub const fail_on_empty = "--fail-on-empty";
const base_flags = [_][]const u8{
    "--format",    "zig",
    "--max-size",  "10mb",
    "--max-lines", "100000",
    fail_on_empty,
};
const ignore_flags = [_][]const u8{ "--ignore-identifiers=consistent", "--ignore-literals" };
pub const t1_flags = base_flags ++ [_][]const u8{ "-l", "10", "-k", "100" };
const t2_flags = t1_flags ++ ignore_flags;
pub const t3_flags = base_flags ++ [_][]const u8{ "-l", "7", "-k", "60" } ++ ignore_flags ++
    [_][]const u8{ "--max-gap-lines", "5" };

const clones = @import("jscpd_clones.zig");
const Hit = clones.Hit;
const FileCount = clones.FileCount;
const perFileUnique = clones.perFileUnique;
const sumCounts = clones.sumCounts;
const countOf = clones.countOf;
const filterT2 = clones.filterT2;
const testHit = clones.testHit;

// ---------------------------------------------------------------------------
// running jscpd
// ---------------------------------------------------------------------------

/// `jscpd <major>.<minor>.<patch>` (surrounding whitespace ignored) as numbers, else null.
fn parseVersion(text: []const u8) ?[3]u32 {
    const prefix = "jscpd ";
    const body = std.mem.trim(u8, text, " \t\r\n");
    if (!std.mem.startsWith(u8, body, prefix)) return null;
    var out: [3]u32 = undefined;
    var parts = std.mem.splitScalar(u8, body[prefix.len..], '.');
    for (&out) |*slot| {
        const piece = parts.next() orelse return null;
        slot.* = std.fmt.parseInt(u32, piece, 10) catch return null;
    }
    if (parts.next() != null) return null;
    return out;
}

fn versionOk(text: []const u8) bool {
    const v = parseVersion(text) orelse return false;
    return std.mem.order(u32, &v, &min_version) != .lt;
}

/// Fail loud unless `exe --version` reports jscpd >= 5.4.4 (a stale PATH entry lacks flags).
pub fn checkVersion(job: *Job, exe: []const u8) !void {
    assert(exe.len > 0);
    const r = try proc.run(job, &.{ exe, "--version" }, .{ .timeout_s = jscpd_timeout_s });
    const got = std.mem.trim(u8, r.stdout, " \t\r\n");
    if (r.code == 0 and versionOk(got)) return;
    return job.fail(
        err_prefix ++ "jscpd >= " ++ min_version_text ++ " required (got '{s}' from {s}, " ++
            "exit {d}); run 'mise use jscpd@" ++ min_version_text ++
            "' or remove stale PATH entry",
        .{ got, exe, r.code },
    );
}

/// Run jscpd with the JSON reporter into `out_dir` and return its parsed report.
fn runJscpd(job: *Job, flags: Strs, paths: Strs, out_dir: []const u8, cwd: []const u8) !Json {
    assert(paths.len > 0);
    assert(out_dir.len > 0);
    const a = job.alloc();
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.append(a, try proc.needTool(job, "jscpd"));
    try argv.appendSlice(a, flags);
    try argv.appendSlice(a, &.{ "--silent", "--no-tips", "--reporters", "json" });
    try argv.appendSlice(a, &.{ "--output", out_dir });
    try argv.appendSlice(a, paths);
    const r = try proc.run(job, argv.items, .{ .cwd = cwd, .timeout_s = jscpd_timeout_s });
    if (r.code != 0) {
        const cmd = try std.mem.join(a, " ", argv.items);
        return job.fail(err_prefix ++ "jscpd exited {d}: {s}\n{s}{s}", .{
            r.code, cmd, r.stdout, r.stderr,
        });
    }
    const report = try std.fs.path.join(a, &.{ out_dir, "jscpd-report.json" });
    if (!try proc.isFile(job, report)) {
        return job.fail(err_prefix ++ "jscpd produced no report at {s}\n{s}{s}", .{
            report, r.stdout, r.stderr,
        });
    }
    const text = try proc.readFile(job, report);
    return std.json.parseFromSliceLeaky(Json, a, text, .{}) catch |e|
        return job.fail(err_prefix ++ "unparsable {s} ({s})", .{ report, @errorName(e) });
}

/// A jscpd run on its own thread with its own `Job` (arena + output).
pub const Scan = struct {
    job: Job,
    flags: Strs,
    paths: Strs,
    out_dir: []const u8,
    cwd: []const u8,
    report: ?Json = null,
    err: ?anyerror = null,
    thread: ?std.Thread = null,

    pub fn init(ctx: *const proc.Ctx, flags: Strs, paths: Strs, dirs: [2][]const u8) Scan {
        assert(paths.len > 0);
        assert(dirs[0].len > 0);
        return .{
            .job = Job.init(ctx),
            .flags = flags,
            .paths = paths,
            .out_dir = dirs[0],
            .cwd = dirs[1],
        };
    }

    fn work(self: *Scan) void {
        assert(self.report == null);
        assert(self.err == null);
        const outcome = runJscpd(&self.job, self.flags, self.paths, self.out_dir, self.cwd);
        self.report = outcome catch |e| {
            self.err = e;
            return;
        };
    }

    pub fn start(self: *Scan) !void {
        assert(self.thread == null);
        assert(self.paths.len > 0);
        self.thread = try std.Thread.spawn(.{}, work, .{self});
    }

    pub fn join(self: *Scan) void {
        assert(self.err == null or self.report == null);
        const t = self.thread orelse return;
        t.join();
        self.thread = null;
    }

    /// The report; a child failure becomes a failure of `parent` with the child's message.
    pub fn result(self: *Scan, parent: *Job) !Json {
        assert(self.thread == null);
        assert(self.report != null or self.err != null);
        if (self.err) |e| {
            if (e == error.ToolFailure) return parent.fail("{s}", .{self.job.out.items});
            return e;
        }
        return self.report.?;
    }

    pub fn deinit(self: *Scan) void {
        self.join();
        assert(self.thread == null);
        assert(self.paths.len > 0);
        self.job.deinit();
    }
};

/// Bounded non-negative integer field `key` of a jscpd report object; fails loud when
/// absent, not an integer or out of range (malformed external JSON is never coerced to a number).
pub fn requireField(job: *Job, obj: Json, key: []const u8, what: []const u8) !i64 {
    assert(key.len > 0);
    assert(what.len > 0);
    const v = proc.objGet(obj, key) orelse
        return job.fail(err_prefix ++ "{s} lacks '{s}'", .{ what, key });
    const n = jsonx.optIntStrict(v) orelse
        return job.fail(err_prefix ++ "{s}: '{s}' is not an integer", .{ what, key });
    if (n < 0 or n > max_report_int) {
        return job.fail(err_prefix ++ "{s}: '{s}' out of range ({d})", .{ what, key, n });
    }
    return n;
}

/// `statistics.total.<key>` of a jscpd report as an integer.
pub fn reportTotal(job: *Job, report: Json, key: []const u8) !i64 {
    assert(key.len > 0);
    if (report != .object) return job.fail(err_prefix ++ "jscpd report: expected JSON object", .{});
    const stats = proc.objGet(report, "statistics") orelse
        return job.fail(err_prefix ++ "jscpd report has no statistics", .{});
    const total = proc.objGet(stats, "total") orelse
        return job.fail(err_prefix ++ "jscpd report has no statistics.total", .{});
    if (proc.objGet(total, key) == null) {
        return job.fail(err_prefix ++ "jscpd report lacks statistics.total.{s}", .{key});
    }
    return requireField(job, total, key, "jscpd statistics.total");
}

const Side = struct {
    name: []const u8,
    s: i64,
    e: i64,
};

fn sideOf(job: *Job, d: Json, key: []const u8, scan_root: []const u8) !Side {
    assert(key.len > 0);
    assert(scan_root.len > 0);
    const side = proc.objGet(d, key) orelse
        return job.fail(err_prefix ++ "clone entry lacks {s}", .{key});
    const name = proc.jsonStr(proc.objGet(side, "name"), "");
    const on_disk = try std.fs.path.join(job.alloc(), &.{ scan_root, name });
    if (name.len == 0 or !try proc.isFile(job, on_disk)) {
        return job.fail(err_prefix ++ "jscpd reported unknown file '{s}' (scan root {s})", .{
            name, scan_root,
        });
    }
    return .{
        .name = name,
        .s = try requireField(job, side, "start", "jscpd clone side"),
        .e = try requireField(job, side, "end", "jscpd clone side"),
    };
}

/// Clones of a report, re-rooted under `src/`; every named file must exist in `scan_root`.
pub fn hitsFromReport(job: *Job, report: Json, scan_root: []const u8) ![]const Hit {
    assert(scan_root.len > 0);
    if (report != .object) return job.fail(err_prefix ++ "jscpd report: expected JSON object", .{});
    const a = job.alloc();
    var out: std.ArrayList(Hit) = .empty;
    for (proc.jsonArr(proc.objGet(report, "duplicates"))) |d| {
        const x = try sideOf(job, d, "firstFile", scan_root);
        const y = try sideOf(job, d, "secondFile", scan_root);
        const flag = proc.objGet(d, "isNew");
        const hit: Hit = .{
            .f1 = try std.fmt.allocPrint(a, src_dir ++ "/{s}", .{x.name}),
            .s1 = x.s,
            .e1 = x.e,
            .f2 = try std.fmt.allocPrint(a, src_dir ++ "/{s}", .{y.name}),
            .s2 = y.s,
            .e2 = y.e,
            .lines = try requireField(job, d, "lines", "jscpd clone entry"),
            .tokens = try requireField(job, d, "tokens", "jscpd clone entry"),
            .is_new = flag != null and flag.? == .bool and flag.?.bool,
        };
        try out.append(a, hit.normalized());
    }
    return out.items;
}

// ---------------------------------------------------------------------------
// baselines and the dual precommit scan
// ---------------------------------------------------------------------------

pub fn companionPath(a: Allocator, baseline: []const u8) ![]const u8 {
    assert(baseline.len > 0);
    const dir = std.fs.path.dirname(baseline) orelse ".";
    assert(dir.len < baseline.len or std.mem.eql(u8, dir, "."));
    return std.fs.path.join(a, &.{ dir, companion_name });
}

/// The companion baseline document; null when absent and not `require`d.
pub fn loadCompanion(job: *Job, baseline: []const u8, require: bool) !?Json {
    assert(baseline.len > 0);
    if (!std.mem.endsWith(u8, baseline, ".json")) {
        return job.fail(err_prefix ++ "jscpd: baseline must end in .json: {s}", .{baseline});
    }
    const a = job.alloc();
    const comp = try companionPath(a, baseline);
    const have_base = try proc.isFile(job, baseline);
    const have_comp = try proc.isFile(job, comp);
    if (!have_base or !have_comp) {
        if (!require) return null;
        const missing = if (!have_base and !have_comp)
            try std.fmt.allocPrint(a, "{s}, {s}", .{ baseline, comp })
        else if (!have_base) baseline else comp;
        return job.fail(err_prefix ++ "baseline missing ({s}). Generate it explicitly: {s}", .{
            missing, update_hint,
        });
    }
    const text = try proc.readFile(job, comp);
    return std.json.parseFromSliceLeaky(Json, a, text, .{}) catch |e|
        return job.fail(err_prefix ++ "unparsable {s} ({s})", .{ comp, @errorName(e) });
}

/// `{file: int}` baseline JSON object as counts; absent is empty, anything malformed fails.
fn fileCounts(job: *Job, v: ?Json) ![]const FileCount {
    const val = v orelse return &.{};
    if (val != .object) {
        return job.fail(err_prefix ++ "baseline per-file counts: not an object", .{});
    }
    var out: std.ArrayList(FileCount) = .empty;
    for (val.object.keys(), val.object.values()) |k, n| {
        if (k.len == 0) return job.fail(err_prefix ++ "baseline per-file counts: empty name", .{});
        const count = jsonx.optIntStrict(n) orelse
            return job.fail(err_prefix ++ "baseline count for '{s}' is not an integer", .{k});
        if (count < 0 or count > max_report_int) {
            return job.fail(err_prefix ++ "baseline count for '{s}' out of range", .{k});
        }
        try out.append(job.alloc(), .{ .file = k, .n = count });
    }
    return out.items;
}

const Dual = struct {
    t1_net: i64,
    t1: []const Hit,
    t2: []const Hit,
};

/// Run Type-1 (with the baseline file) and Type-2 jscpd over `src_dir` concurrently.
pub fn dualScan(job: *Job, baseline: []const u8, extra_t1: Strs, root: []const u8) !Dual {
    assert(baseline.len > 0);
    assert(root.len > 0);
    try checkVersion(job, try proc.needTool(job, "jscpd")); // once, before the parallel scans
    const a = job.alloc();
    const tmp = try proc.makeTemp(job, "hygiene-pre-");
    defer proc.removeTree(job, tmp);
    var t1: std.ArrayList([]const u8) = .empty;
    try t1.appendSlice(a, &t1_flags);
    try t1.appendSlice(a, &.{ "--baseline", baseline });
    try t1.appendSlice(a, extra_t1);
    const paths: Strs = &.{src_dir};
    const out1 = try std.fs.path.join(a, &.{ tmp, "t1" });
    const out2 = try std.fs.path.join(a, &.{ tmp, "t2" });
    var s1 = Scan.init(job.ctx, t1.items, paths, .{ out1, root });
    defer s1.deinit();
    var s2 = Scan.init(job.ctx, &t2_flags, paths, .{ out2, root });
    defer s2.deinit();
    try s1.start();
    s2.start() catch |e| {
        s1.join();
        return e;
    };
    s1.join();
    s2.join();
    const r1 = try s1.result(job);
    const r2 = try s2.result(job);
    const scan_root = try std.fs.path.join(a, &.{ root, src_dir });
    const t2_raw = try hitsFromReport(job, r2, scan_root);
    return .{
        .t1_net = try reportTotal(job, r1, "duplicatedLines"),
        .t1 = try hitsFromReport(job, r1, scan_root),
        .t2 = (try filterT2(job, t2_raw, root)).kept,
    };
}

// ---------------------------------------------------------------------------
// precommit ratchet
// ---------------------------------------------------------------------------

/// `src/**/*.zig` entries of `files`, repo-relative (leading `./` stripped); absolute paths
/// must lie under `root` (the scan root, `job.ctx.root` when empty).
fn normalizeTargets(job: *Job, files: Strs, root: []const u8) !Strs {
    assert(job.ctx.root.len > 0);
    const a = job.alloc();
    const base = std.mem.trimEnd(u8, if (root.len > 0) root else job.ctx.root, "/");
    var out: std.ArrayList([]const u8) = .empty;
    for (files) |f| {
        var rel: []const u8 = f;
        if (std.fs.path.isAbsolute(f)) {
            const prefix = try std.fmt.allocPrint(a, "{s}/", .{base});
            if (!std.mem.startsWith(u8, f, prefix)) {
                return job.fail(err_prefix ++ "--files entry outside the repo: {s}", .{f});
            }
            rel = f[prefix.len..];
        }
        while (std.mem.startsWith(u8, rel, "./")) rel = rel[2..];
        const in_src = std.mem.startsWith(u8, rel, src_dir ++ "/");
        if (!in_src or !std.mem.endsWith(u8, rel, ".zig")) continue;
        for (out.items) |seen| {
            if (std.mem.eql(u8, seen, rel)) break;
        } else try out.append(a, rel);
    }
    return out.items;
}

fn strLess(_: void, l: []const u8, r: []const u8) bool {
    return std.mem.order(u8, l, r) == .lt;
}

/// Sorted unique file names to check: the explicit targets, else both count lists.
fn checkSet(a: Allocator, targets: ?Strs, cur: []const FileCount, base: []const FileCount) !Strs {
    var all: std.ArrayList([]const u8) = .empty;
    if (targets) |picked| {
        try all.appendSlice(a, picked);
    } else {
        for (cur) |c| try all.append(a, c.file);
        for (base) |b| try all.append(a, b.file);
    }
    std.mem.sort([]const u8, all.items, {}, strLess);
    var out: std.ArrayList([]const u8) = .empty;
    for (all.items) |f| {
        if (out.items.len == 0 or !std.mem.eql(u8, out.items[out.items.len - 1], f)) {
            try out.append(a, f);
        }
    }
    return out.items;
}

const Tier = struct {
    label: []const u8,
    net: i64,
    base_net: i64,
    cur: []const FileCount,
    base: []const FileCount,
    hits: []const Hit,
    targets: ?Strs,
};

const TierResult = struct {
    problems: Strs,
    listing: []const Hit,
};

fn checkTier(a: Allocator, t: Tier) !TierResult {
    assert(t.label.len > 0);
    const check = try checkSet(a, t.targets, t.cur, t.base);
    var problems: std.ArrayList([]const u8) = .empty;
    var grown: std.ArrayList([]const u8) = .empty;
    if (t.net > t.base_net) {
        try problems.append(a, try std.fmt.allocPrint(
            a,
            "[{s}] total duplicated lines grew {d} -> {d} (+{d})",
            .{ t.label, t.base_net, t.net, t.net - t.base_net },
        ));
    }
    for (check) |f| {
        const b = countOf(t.base, f);
        const c = countOf(t.cur, f);
        if (c <= b) continue;
        try grown.append(a, f);
        try problems.append(a, try std.fmt.allocPrint(
            a,
            "[{s}] {s}: unique duplicated lines grew {d} -> {d} (+{d})",
            .{ t.label, f, b, c, c - b },
        ));
    }
    if (problems.items.len == 0) return .{ .problems = &.{}, .listing = &.{} };
    const scope = if (grown.items.len > 0) grown.items else check;
    var fresh: std.ArrayList(Hit) = .empty;
    var all: std.ArrayList(Hit) = .empty;
    for (t.hits) |h| {
        if (!h.touches(scope)) continue;
        try all.append(a, h);
        if (h.is_new) try fresh.append(a, h);
    }
    const listing = if (fresh.items.len > 0) fresh.items else all.items;
    return .{ .problems = problems.items, .listing = listing };
}

fn hitOrder(_: void, l: Hit, r: Hit) bool {
    assert(l.f1.len > 0);
    assert(r.f1.len > 0);
    if (l.is_new != r.is_new) return l.is_new;
    if (l.lines != r.lines) return l.lines > r.lines;
    const order = std.mem.order(u8, l.f1, r.f1);
    if (order != .eq) return order == .lt;
    return l.s1 < r.s1;
}

fn printListing(job: *Job, label: []const u8, listing: []const Hit) !void {
    assert(label.len > 0);
    if (listing.len == 0) return;
    const a = job.alloc();
    try job.say("  {s} clones touching target files:\n", .{label});
    const ordered = try a.dupe(Hit, listing);
    std.mem.sort(Hit, ordered, {}, hitOrder);
    for (ordered[0..@min(ordered.len, max_listed)]) |h| {
        try job.say("    {s}{s}\n", .{ if (h.is_new) "NEW " else "", try h.fmt(a) });
    }
    if (ordered.len > max_listed) try job.say("    ... +{d} more\n", .{ordered.len - max_listed});
}

fn requireInt(job: *Job, doc: Json, key: []const u8) !i64 {
    assert(key.len > 0);
    const v = proc.objGet(doc, key) orelse
        return job.fail(
            err_prefix ++ "companion baseline lacks '{s}'; run: {s}",
            .{ key, update_hint },
        );
    return jsonx.optIntStrict(v) orelse
        return job.fail(
            err_prefix ++ "companion baseline '{s}' is not an integer; run: {s}",
            .{ key, update_hint },
        );
}

/// Precommit ratchet: false (with the report in `job.out`) when duplication grew.
pub fn precommit(job: *Job, baseline: []const u8, files: ?Strs, root: []const u8) !bool {
    assert(baseline.len > 0);
    assert(root.len > 0);
    const a = job.alloc();
    const comp = (try loadCompanion(job, baseline, true)).?;
    if (proc.objGet(comp, "t2_precommit_dup_lines") == null or
        proc.objGet(comp, "t2_precommit_per_file_unique_dup") == null)
    {
        return job.fail(
            err_prefix ++ "outdated companion baseline (missing T2 precommit fields); run: {s}",
            .{update_hint},
        );
    }
    const targets: ?Strs = if (files) |f| try normalizeTargets(job, f, root) else null;
    if (targets != null and targets.?.len == 0) {
        try job.say("jscpd-ratchet: no src/**/*.zig targets, nothing to check", .{});
        return true;
    }
    const dual = try dualScan(job, baseline, &.{}, root);
    const t1_pf = try perFileUnique(a, dual.t1);
    const t2_pf = try perFileUnique(a, dual.t2);
    const t2_net = sumCounts(t2_pf);
    const base_t1 = try requireInt(job, comp, "total_dup_lines");
    const base_t2 = try requireInt(job, comp, "t2_precommit_dup_lines");
    const r1 = try checkTier(a, .{
        .label = "T1-exact",
        .net = dual.t1_net,
        .base_net = base_t1,
        .cur = t1_pf,
        .base = try fileCounts(job, proc.objGet(comp, "per_file_unique_dup")),
        .hits = dual.t1,
        .targets = targets,
    });
    const r2 = try checkTier(a, .{
        .label = "T2-renamed",
        .net = t2_net,
        .base_net = base_t2,
        .cur = t2_pf,
        .base = try fileCounts(job, proc.objGet(comp, "t2_precommit_per_file_unique_dup")),
        .hits = dual.t2,
        .targets = targets,
    });
    if (r1.problems.len + r2.problems.len > 0) {
        try reportFailure(job, r1, r2);
        return false;
    }
    try job.say("jscpd-ratchet: ok (T1 {d} <= {d}, T2 {d} <= {d}", .{
        dual.t1_net, base_t1, t2_net, base_t2,
    });
    if (dual.t1_net < base_t1 or t2_net < base_t2) {
        try job.say("; improved, run `{s}` to lock it in", .{update_hint});
    }
    try job.say(")", .{});
    return true;
}

fn reportFailure(job: *Job, r1: TierResult, r2: TierResult) !void {
    assert(r1.problems.len + r2.problems.len > 0);
    try job.say("jscpd-ratchet: FAIL\n", .{});
    for (r1.problems) |p| try job.say("  - {s}\n", .{p});
    for (r2.problems) |p| try job.say("  - {s}\n", .{p});
    try printListing(job, "T1-exact", r1.listing);
    try printListing(job, "T2-renamed", r2.listing);
    try job.say(
        "  fix: extract the duplicated block into one shared function (or comptime-generic " ++
            "helper) and call it from every site; do not rename vars/literals to dodge the " ++
            "detector. If you removed duplication elsewhere, lock it in with `{s}`.",
        .{update_hint},
    );
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

test "jscpd version parser accepts only jscpd x.y.z at or above the minimum" {
    try std.testing.expectEqual([3]u32{ 5, 4, 4 }, parseVersion("jscpd 5.4.4\n").?);
    try std.testing.expectEqual(min_version, parseVersion("jscpd " ++ min_version_text).?);
    const good = [_][]const u8{ "jscpd 5.4.4\n", "jscpd 5.5.0\n", "jscpd 6.0.0\n" };
    const bad = [_][]const u8{ "jscpd 5.4.3\n", "garbage", "jscpd 5.4\n", "jscpd 5.4.4.1\n" };
    for (good) |text| try std.testing.expect(versionOk(text));
    for (bad) |text| try std.testing.expect(!versionOk(text));
}

test "check tier flags total and per-file growth, passes equal and shrinking" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hit = testHit("src/a.zig", .{ 1, 12 }, "src/b.zig", .{ 1, 12 }, true);
    const cur = [_]FileCount{
        .{ .file = "src/a.zig", .n = 12 },
        .{ .file = "src/b.zig", .n = 12 },
    };
    const base = [_]FileCount{.{ .file = "src/a.zig", .n = 4 }};
    const grew = try checkTier(a, .{
        .label = "T1-exact",
        .net = 24,
        .base_net = 4,
        .cur = &cur,
        .base = &base,
        .hits = &.{hit},
        .targets = null,
    });
    try std.testing.expectEqual(@as(usize, 3), grew.problems.len);
    try std.testing.expect(std.mem.indexOf(u8, grew.problems[0], "grew 4 -> 24 (+20)") != null);
    try std.testing.expectEqual(@as(usize, 1), grew.listing.len);
    const scoped = try checkTier(a, .{
        .label = "T2-renamed",
        .net = 24,
        .base_net = 24,
        .cur = &cur,
        .base = &cur,
        .hits = &.{hit},
        .targets = &.{"src/a.zig"},
    });
    try std.testing.expectEqual(@as(usize, 0), scoped.problems.len);
    const only_a = try checkTier(a, .{
        .label = "T1-exact",
        .net = 12,
        .base_net = 12,
        .cur = &cur,
        .base = &base,
        .hits = &.{hit},
        .targets = &.{"src/a.zig"},
    });
    try std.testing.expectEqual(@as(usize, 1), only_a.problems.len);
}

test "flag sets compose the documented jscpd thresholds" {
    try std.testing.expectEqual(@as(usize, 11), t1_flags.len);
    try std.testing.expectEqualStrings("--ignore-literals", t2_flags[t2_flags.len - 1]);
    try std.testing.expectEqualStrings("--max-gap-lines", t3_flags[t3_flags.len - 2]);
    try std.testing.expectEqualStrings("7", t3_flags[8]);
}

test "normalize targets strips ./ and checks absolute paths against the scan root" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/repo" };
    var job = Job.init(&ctx);
    defer job.deinit();
    const picked = try normalizeTargets(&job, &.{
        "./src/foo.zig", "src/foo.zig", "././src/baz.zig", "/work/src/bar.zig",
        "./README.md",   "./src/x.txt", "tools/y.zig",
    }, "/work/");
    try std.testing.expectEqual(@as(usize, 3), picked.len);
    try std.testing.expectEqualStrings("src/foo.zig", picked[0]);
    try std.testing.expectEqualStrings("src/baz.zig", picked[1]);
    try std.testing.expectEqualStrings("src/bar.zig", picked[2]);
    const empty_root = try normalizeTargets(&job, &.{"/repo/src/a.zig"}, "");
    try std.testing.expectEqualStrings("src/a.zig", empty_root[0]);
    const outside = normalizeTargets(&job, &.{"/repo/src/a.zig"}, "/work");
    try std.testing.expectError(error.ToolFailure, outside);
    try std.testing.expect(std.mem.indexOf(u8, job.out.items, "outside the repo") != null);
}

test "malformed jscpd json fails loud instead of coercing to zero" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/repo" };
    var job = Job.init(&ctx);
    defer job.deinit();
    const parse = std.json.parseFromSliceLeaky;
    const good = try parse(Json, a, "{\"statistics\":{\"total\":{\"clones\":3}}}", .{});
    try std.testing.expectEqual(@as(i64, 3), try reportTotal(&job, good, "clones"));
    const bad = try parse(Json, a, "{\"statistics\":{\"total\":{\"clones\":\"x\"}}}", .{});
    try std.testing.expectError(error.ToolFailure, reportTotal(&job, bad, "clones"));
    try std.testing.expect(std.mem.indexOf(u8, job.out.items, "not an integer") != null);
    try std.testing.expectError(error.ToolFailure, reportTotal(&job, good, "missing"));
    const array = try parse(Json, a, "[]", .{});
    try std.testing.expectError(error.ToolFailure, reportTotal(&job, array, "clones"));
    try std.testing.expectError(error.ToolFailure, hitsFromReport(&job, array, "/tmp"));
    const frac = try parse(Json, a, "{\"a.zig\":1.5}", .{});
    try std.testing.expectError(error.ToolFailure, fileCounts(&job, frac));
    const neg = try parse(Json, a, "{\"statistics\":{\"total\":{\"clones\":-1}}}", .{});
    try std.testing.expectError(error.ToolFailure, reportTotal(&job, neg, "clones"));
    const counts = try parse(Json, a, "{\"a.zig\":4}", .{});
    try std.testing.expectEqual(@as(i64, 4), (try fileCounts(&job, counts))[0].n);
    try std.testing.expectError(error.ToolFailure, loadCompanion(&job, "/tmp/base.txt", true));
    try std.testing.expect(std.mem.indexOf(u8, job.out.items, "must end in .json") != null);
}
