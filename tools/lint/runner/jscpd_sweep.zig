//! jscpd sweep: prod-only (test blocks blanked, line numbers preserved) Type-1 plus
//! aggressive Type-3-med clone analysis with consolidation targets, N-way clusters and bloat
//! hotspots, plus non-Zig AST similarity and the baseline rewrite (`--update-baseline`).
//! Also scans a tests-only copy (T3, raw totals) and `tools/` (T1) for duplication visibility.

const std = @import("std");
const proc = @import("proc.zig");
const lex = @import("jscpd_lex.zig");
const jscpd = @import("jscpd.zig");
const clones = @import("jscpd_clones.zig");
const cluster = @import("jscpd_cluster.zig");
const radar = @import("jscpd_radar.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;
const Json = proc.Json;
const Hit = clones.Hit;
const Span = clones.Span;
const Strs = []const []const u8;
pub const Cluster = cluster.Cluster;
pub const ComplexityRow = radar.ComplexityRow;

pub const big_file_prod_loc: i64 = 2000;
pub const deep_nest: i64 = 5;
pub const deep_fn_weight: i64 = 20;
const test_src_dir = "test_src";
const tools_dir = "tools";
const tools_ignore = [_][]const u8{ "--ignore", "**/zig-pkg/**,**/zig-out/**,**/.zig-cache/**" };
const non_zig_dirs = [_][]const u8{ "sdk", "tools", "include", "site/src" };
const non_zig_flags = [_][]const u8{
    "--similarity=0.75",
    "--format",
    "typescript,javascript,python,c",
    "--ignore",
    "**/node_modules/**,**/dist/**,**/.zig-cache/**,**/zig-out/**,**/tools/lint/**,**/*.gen.ts",
    "--max-size",
    "10mb",
    "--max-lines",
    "100000",
};

const FileInfo = struct {
    rel: []const u8,
    prod_loc: i64,
    test_loc: i64,
    fns: []const lex.DeepFn,
};

pub const Pair = struct {
    file1: []const u8,
    file2: []const u8,
    hits: usize,
    unique_side1: i64,
    unique_side2: i64,
    roi: i64,
    largest: []const u8,
};

pub const Hotspot = struct {
    file: []const u8,
    prod_loc: i64,
    t3_dup_lines: i64,
    t3_density: f64,
    deep_functions: usize,
    deepest: i64,
    over_2000: bool,
    score: i64,
};

const DeepRow = struct {
    file: []const u8,
    name: []const u8,
    line: usize,
    depth: i64,
};

const NonZigHit = struct {
    format: []const u8,
    kind: []const u8,
    lines: i64,
    tokens: i64,
    a: []const u8,
    b: []const u8,
};

pub const NonZig = struct {
    clones: i64,
    duplicated_lines: i64,
    hits: []const NonZigHit,
};

const LocPair = struct {
    prod_loc: i64,
    test_loc: i64,
};

/// Field order is the JSON key order of `--json-out`.
pub const Sweep = struct {
    prod_loc: i64,
    test_loc: i64,
    files_over_2000_prod_loc: Strs,
    deep_functions: []const DeepRow,
    t1_prod_dup_lines: i64,
    t1_prod_clones: i64,
    t3_raw_clones: usize,
    t3_self_overlap_dropped: usize,
    t3_low_density_dropped: usize,
    t3_import_blocks_dropped: usize,
    t3_dup_lines: i64,
    t3_per_file_unique_dup: std.json.ArrayHashMap(i64),
    pairs: []const Pair,
    clusters: []const Cluster,
    hotspots: []const Hotspot,
    complexity_summary: []const ComplexityRow,
    non_zig_similarity: NonZig,
    per_file_loc: std.json.ArrayHashMap(LocPair),
    test_dup_lines: i64,
    test_clones: i64,
    tools_dup_lines: i64,
    tools_clones: i64,
};

/// `statistics.total` of one scan.
const Totals = struct {
    lines: i64,
    clones: i64,
};

// ---------------------------------------------------------------------------
// prod copy
// ---------------------------------------------------------------------------

/// Spans covering every byte of `[0, len)` outside the sorted, disjoint `spans`.
fn complement(a: Allocator, spans: []const lex.Span, len: usize) ![]const lex.Span {
    assert(len < proc.max_file_bytes);
    var out: std.ArrayList(lex.Span) = .empty;
    var at: usize = 0;
    for (spans) |sp| {
        assert(sp.start >= at);
        if (sp.start > at) try out.append(a, .{ .start = at, .end = sp.start });
        at = sp.end;
    }
    if (at < len) try out.append(a, .{ .start = at, .end = len });
    return out.items;
}

/// Write line-preserving copies of `src/`: test blocks blanked into `dests[0]` (prod), all
/// non-test code blanked into `dests[1]` (tests only).
fn buildProdCopy(job: *Job, dests: [2][]const u8) ![]const FileInfo {
    assert(dests[0].len > 0);
    assert(std.fs.path.isAbsolute(dests[1]));
    const a = job.alloc();
    const src_root = try std.fs.path.join(a, &.{ job.ctx.root, jscpd.src_dir });
    if (!try proc.isDir(job, src_root)) {
        return job.fail(jscpd.err_prefix ++ "{s} does not exist", .{src_root});
    }
    var files: std.ArrayList(FileInfo) = .empty;
    for (try proc.listTree(job, src_root, &.{".zig"}, &.{})) |abs| {
        const rel = abs[src_root.len + 1 ..];
        const shown = try std.fmt.allocPrint(a, jscpd.src_dir ++ "/{s}", .{rel});
        const text = try proc.readFile(job, abs);
        const toks = try lex.tokenize(a, text);
        const spans = try lex.findTestSpans(a, text, toks, try lex.matchPairs(job, toks, shown));
        const stripped = try lex.blankSpans(a, text, spans);
        const only_tests = try lex.blankSpans(a, text, try complement(a, spans, text.len));
        for ([2][]const u8{ stripped, only_tests }, dests) |body, dest| {
            const out_path = try std.fs.path.join(a, &.{ dest, rel });
            try proc.makeParent(job, out_path);
            try proc.writeFile(job, out_path, body);
        }
        if (std.mem.count(u8, stripped, "\n") != std.mem.count(u8, text, "\n")) {
            return job.fail(jscpd.err_prefix ++ "{s}: stripping changed the line count", .{shown});
        }
        const s_toks = try lex.tokenize(a, stripped);
        const s_pairs = try lex.matchPairs(job, s_toks, shown);
        const prod: i64 = @intCast(lex.countLoc(stripped));
        try files.append(a, .{
            .rel = shown,
            .prod_loc = prod,
            .test_loc = @as(i64, @intCast(lex.countLoc(text))) - prod,
            .fns = try lex.deepFunctions(a, stripped, s_toks, s_pairs),
        });
    }
    if (files.items.len == 0) {
        return job.fail(jscpd.err_prefix ++ "no .zig files found under src/", .{});
    }
    return files.items;
}

// ---------------------------------------------------------------------------
// ROI pairs and clusters
// ---------------------------------------------------------------------------

fn pairKeyLess(_: void, l: Hit, r: Hit) bool {
    assert(l.f1.len > 0);
    assert(r.f1.len > 0);
    const o1 = std.mem.order(u8, l.f1, r.f1);
    if (o1 != .eq) return o1 == .lt;
    return std.mem.order(u8, l.f2, r.f2) == .lt;
}

fn pairRoiLess(_: void, l: Pair, r: Pair) bool {
    assert(l.roi >= 0);
    assert(r.roi >= 0);
    if (l.roi != r.roi) return l.roi > r.roi;
    const o1 = std.mem.order(u8, l.file1, r.file1);
    if (o1 != .eq) return o1 == .lt;
    return std.mem.order(u8, l.file2, r.file2) == .lt;
}

/// Consolidation targets: clones grouped by file pair, ranked by min unique lines per side.
fn roiPairs(a: Allocator, hits: []const Hit) ![]const Pair {
    assert(hits.len == 0 or hits[0].f1.len > 0);
    const sorted = try a.dupe(Hit, hits);
    std.mem.sort(Hit, sorted, {}, pairKeyLess);
    var out: std.ArrayList(Pair) = .empty;
    var i: usize = 0;
    while (i < sorted.len) {
        var side1: std.ArrayList(Span) = .empty;
        var side2: std.ArrayList(Span) = .empty;
        var big = sorted[i];
        var j = i;
        while (j < sorted.len and !pairKeyLess({}, sorted[i], sorted[j]) and
            !pairKeyLess({}, sorted[j], sorted[i])) : (j += 1)
        {
            try side1.append(a, .{ .s = sorted[j].s1, .e = sorted[j].e1 });
            try side2.append(a, .{ .s = sorted[j].s2, .e = sorted[j].e2 });
            if (sorted[j].lines > big.lines) big = sorted[j];
        }
        const len1 = clones.unionLen(side1.items);
        const len2 = clones.unionLen(side2.items);
        try out.append(a, .{
            .file1 = sorted[i].f1,
            .file2 = sorted[i].f2,
            .hits = j - i,
            .unique_side1 = len1,
            .unique_side2 = len2,
            .roi = @min(len1, len2),
            .largest = try big.fmt(a),
        });
        i = j;
    }
    std.mem.sort(Pair, out.items, {}, pairRoiLess);
    return out.items;
}

// ---------------------------------------------------------------------------
// analysis
// ---------------------------------------------------------------------------

fn lessDeep(_: void, l: DeepRow, r: DeepRow) bool {
    assert(l.file.len > 0);
    assert(r.file.len > 0);
    if (l.depth != r.depth) return l.depth > r.depth;
    const o = std.mem.order(u8, l.file, r.file);
    if (o != .eq) return o == .lt;
    return l.line < r.line;
}

fn lessHotspot(_: void, l: Hotspot, r: Hotspot) bool {
    assert(l.file.len > 0);
    assert(r.file.len > 0);
    if (l.score != r.score) return l.score > r.score;
    return std.mem.order(u8, l.file, r.file) == .lt;
}

fn hotspotsOf(
    a: Allocator,
    files: []const FileInfo,
    t3_pf: []const clones.FileCount,
) ![]const Hotspot {
    assert(files.len > 0);
    var out: std.ArrayList(Hotspot) = .empty;
    for (files) |f| {
        var deep_n: usize = 0;
        var deepest: i64 = 0;
        for (f.fns) |fun| {
            if (fun.depth < deep_nest) continue;
            deep_n += 1;
            deepest = @max(deepest, fun.depth);
        }
        const dup = clones.countOf(t3_pf, f.rel);
        const density: f64 = if (f.prod_loc > 0)
            @as(f64, @floatFromInt(dup)) / @as(f64, @floatFromInt(f.prod_loc))
        else
            0.0;
        const big = @max(0, f.prod_loc - big_file_prod_loc);
        const score = dup + deep_fn_weight * @as(i64, @intCast(deep_n)) + @divFloor(big, 10);
        if (score == 0) continue;
        try out.append(a, .{
            .file = f.rel,
            .prod_loc = f.prod_loc,
            .t3_dup_lines = dup,
            .t3_density = @round(density * 10000.0) / 10000.0,
            .deep_functions = deep_n,
            .deepest = deepest,
            .over_2000 = f.prod_loc > big_file_prod_loc,
            .score = score,
        });
    }
    std.mem.sort(Hotspot, out.items, {}, lessHotspot);
    return out.items;
}

fn nonZigFromReport(job: *Job, report: Json) !NonZig {
    if (report != .object) {
        return job.fail(jscpd.err_prefix ++ "non-Zig report: expected object", .{});
    }
    const a = job.alloc();
    var hits: std.ArrayList(NonZigHit) = .empty;
    for (proc.jsonArr(proc.objGet(report, "duplicates"))) |d| {
        const what = "non-Zig clone entry";
        try hits.append(a, .{
            .format = try a.dupe(u8, proc.jsonStr(proc.objGet(d, "format"), "?")),
            .kind = try a.dupe(u8, proc.jsonStr(proc.objGet(d, "kind"), "exact")),
            .lines = try jscpd.requireField(job, d, "lines", what),
            .tokens = try jscpd.requireField(job, d, "tokens", what),
            .a = try sideText(job, d, "firstFile"),
            .b = try sideText(job, d, "secondFile"),
        });
    }
    std.mem.sort(NonZigHit, hits.items, {}, lessNonZig);
    return .{
        .clones = try jscpd.reportTotal(job, report, "clones"),
        .duplicated_lines = try jscpd.reportTotal(job, report, "duplicatedLines"),
        .hits = hits.items[0..@min(hits.items.len, 10)],
    };
}

fn sideText(job: *Job, entry: Json, key: []const u8) ![]const u8 {
    assert(key.len > 0);
    const side = proc.objGet(entry, key) orelse
        return job.fail(jscpd.err_prefix ++ "non-Zig clone entry lacks {s}", .{key});
    const what = "non-Zig clone side";
    return std.fmt.allocPrint(job.alloc(), "{s}:{d}-{d}", .{
        proc.jsonStr(proc.objGet(side, "name"), "?"),
        try jscpd.requireField(job, side, "start", what),
        try jscpd.requireField(job, side, "end", what),
    });
}

fn lessNonZig(_: void, l: NonZigHit, r: NonZigHit) bool {
    assert(l.lines >= 0);
    assert(r.lines >= 0);
    if (l.lines != r.lines) return l.lines > r.lines;
    return std.mem.order(u8, l.a, r.a) == .lt;
}

pub fn countsMap(a: Allocator, counts: []const clones.FileCount) !std.json.ArrayHashMap(i64) {
    assert(counts.len == 0 or counts[0].file.len > 0);
    var out: std.json.ArrayHashMap(i64) = .{};
    for (counts) |c| try out.map.put(a, c.file, c.n);
    return out;
}

/// Existing non-Zig source dirs under the repo root.
fn existingNonZigDirs(job: *Job) !Strs {
    assert(job.ctx.root.len > 0);
    const a = job.alloc();
    var out: std.ArrayList([]const u8) = .empty;
    for (non_zig_dirs) |d| {
        const full = try std.fs.path.join(a, &.{ job.ctx.root, d });
        if (try proc.isDir(job, full)) try out.append(a, d);
    }
    return out.items;
}

fn newScan(job: *Job, tmp: []const u8, name: []const u8, flags: Strs, paths: Strs) !jscpd.Scan {
    assert(name.len > 0);
    assert(paths.len > 0);
    const out = try std.fs.path.join(job.alloc(), &.{ tmp, name });
    return jscpd.Scan.init(job.ctx, flags, paths, .{ out, job.ctx.root });
}

/// `flags` minus `--fail-on-empty` (these trees may hold no matching files or clones) plus `extra`.
fn lenientFlags(a: Allocator, flags: Strs, extra: Strs) !Strs {
    assert(flags.len > 0);
    var out: std.ArrayList([]const u8) = .empty;
    for (flags) |f| {
        if (!std.mem.eql(u8, f, jscpd.fail_on_empty)) try out.append(a, f);
    }
    try out.appendSlice(a, extra);
    return out.items;
}

/// Duplicated lines and clones of a report; zero when the scan did not run.
fn totalsOf(job: *Job, report: ?Json) !Totals {
    assert(job.ctx.root.len > 0);
    const r = report orelse return .{ .lines = 0, .clones = 0 };
    return .{
        .lines = try jscpd.reportTotal(job, r, "duplicatedLines"),
        .clones = try jscpd.reportTotal(job, r, "clones"),
    };
}

pub fn analyze(job: *Job) !Sweep {
    assert(job.ctx.root.len > 0);
    assert(job.out.items.len == 0);
    try jscpd.checkVersion(job, try proc.needTool(job, "jscpd"));
    const a = job.alloc();
    const tmp = try proc.makeTemp(job, "hygiene-sweep-");
    defer proc.removeTree(job, tmp);
    const prod_src = try std.fs.path.join(a, &.{ tmp, jscpd.src_dir });
    const test_src = try std.fs.path.join(a, &.{ tmp, test_src_dir });
    const files = try buildProdCopy(job, .{ prod_src, test_src });
    const dirs = try existingNonZigDirs(job);
    const tools_abs = try std.fs.path.join(a, &.{ job.ctx.root, tools_dir });
    const prod_paths: Strs = &.{prod_src};
    const test_paths: Strs = &.{test_src};
    var s1 = try newScan(job, tmp, "t1", &jscpd.t1_flags, prod_paths);
    defer s1.deinit();
    var s3 = try newScan(job, tmp, "t3", &jscpd.t3_flags, prod_paths);
    defer s3.deinit();
    var st = try newScan(job, tmp, "test", try lenientFlags(a, &jscpd.t3_flags, &.{}), test_paths);
    defer st.deinit();
    var scx = try newScan(job, tmp, "cx", &radar.cx_flags, &.{jscpd.src_dir});
    defer scx.deinit();
    var sz: ?jscpd.Scan = if (dirs.len > 0)
        try newScan(job, tmp, "nonzig", &non_zig_flags, dirs)
    else
        null;
    defer if (sz) |*scan| scan.deinit();
    const tools_flags = try lenientFlags(a, &jscpd.t1_flags, &tools_ignore);
    var sl: ?jscpd.Scan = if (try proc.isDir(job, tools_abs))
        try newScan(job, tmp, "tools", tools_flags, &.{tools_dir})
    else
        null;
    defer if (sl) |*scan| scan.deinit();
    const opt_nz: ?*jscpd.Scan = if (sz) |*scan| scan else null;
    const opt_tools: ?*jscpd.Scan = if (sl) |*scan| scan else null;
    try startAll(&.{ &s1, &s3, &st, &scx, opt_nz, opt_tools });
    const r1 = try s1.result(job);
    const r3 = try s3.result(job);
    const r_test = try st.result(job);
    const r_cx = try scx.result(job);
    const r_tools: ?Json = if (sl) |*scan| try scan.result(job) else null;
    const non_zig: NonZig = if (sz) |*scan|
        try nonZigFromReport(job, try scan.result(job))
    else
        .{ .clones = 0, .duplicated_lines = 0, .hits = &.{} };
    const t3_raw = try jscpd.hitsFromReport(job, r3, prod_src);
    const filt = try clones.filterT2(job, t3_raw, tmp);
    return assemble(job, files, .{
        .filt = filt,
        .raw = t3_raw.len,
        .r1 = r1,
        .complexity = try radar.parseComplexity(job, r_cx),
        .non_zig = non_zig,
        .test_t3 = try totalsOf(job, r_test),
        .tools_t1 = try totalsOf(job, r_tools),
    });
}

/// Start every scan that exists; join all before returning.
fn startAll(scans: []const ?*jscpd.Scan) !void {
    assert(scans.len >= 3);
    var started: usize = 0;
    var failure: ?anyerror = null;
    for (scans) |slot| {
        const s = slot orelse continue;
        s.start() catch |e| {
            failure = e;
            break;
        };
        started += 1;
    }
    for (scans) |slot| if (slot) |s| s.join();
    if (failure) |e| return e;
    assert(started >= 3);
}

const Inputs = struct {
    filt: clones.Filtered,
    raw: usize,
    r1: Json,
    complexity: []const ComplexityRow,
    non_zig: NonZig,
    test_t3: Totals,
    tools_t1: Totals,
};

fn assemble(job: *Job, files: []const FileInfo, in: Inputs) !Sweep {
    assert(files.len > 0);
    const filt = in.filt;
    const a = job.alloc();
    const t3_pf = try clones.perFileUnique(a, filt.kept);
    const t1 = try totalsOf(job, in.r1);
    var prod: i64 = 0;
    var tests: i64 = 0;
    var over: std.ArrayList([]const u8) = .empty;
    var deep: std.ArrayList(DeepRow) = .empty;
    var loc: std.json.ArrayHashMap(LocPair) = .{};
    for (files) |f| {
        prod += f.prod_loc;
        tests += f.test_loc;
        if (f.prod_loc > big_file_prod_loc) try over.append(a, f.rel);
        try loc.map.put(a, f.rel, .{ .prod_loc = f.prod_loc, .test_loc = f.test_loc });
        for (f.fns) |fun| {
            if (fun.depth < deep_nest) continue;
            try deep.append(a, .{
                .file = f.rel,
                .name = fun.name,
                .line = fun.line,
                .depth = fun.depth,
            });
        }
    }
    std.mem.sort(DeepRow, deep.items, {}, lessDeep);
    return .{
        .prod_loc = prod,
        .test_loc = tests,
        .files_over_2000_prod_loc = over.items,
        .deep_functions = deep.items,
        .t1_prod_dup_lines = t1.lines,
        .t1_prod_clones = t1.clones,
        .t3_raw_clones = in.raw,
        .t3_self_overlap_dropped = filt.self_overlap,
        .t3_low_density_dropped = filt.low_density,
        .t3_import_blocks_dropped = filt.import_blocks,
        .t3_dup_lines = clones.sumCounts(t3_pf),
        .t3_per_file_unique_dup = try countsMap(a, t3_pf),
        .pairs = try roiPairs(a, filt.kept),
        .clusters = try cluster.buildClusters(a, filt.kept),
        .hotspots = try hotspotsOf(a, files, t3_pf),
        .complexity_summary = in.complexity,
        .non_zig_similarity = in.non_zig,
        .per_file_loc = loc,
        .test_dup_lines = in.test_t3.lines,
        .test_clones = in.test_t3.clones,
        .tools_dup_lines = in.tools_t1.lines,
        .tools_clones = in.tools_t1.clones,
    };
}

test "roi pairs group by file pair and rank by min unique side" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hits = [_]Hit{
        clones.testHit("src/a.zig", .{ 1, 10 }, "src/b.zig", .{ 5, 14 }, false),
        clones.testHit("src/a.zig", .{ 8, 20 }, "src/b.zig", .{ 30, 42 }, false),
        clones.testHit("src/c.zig", .{ 1, 30 }, "src/d.zig", .{ 1, 30 }, false),
    };
    const pairs = try roiPairs(a, &hits);
    try std.testing.expectEqual(@as(usize, 2), pairs.len);
    try std.testing.expectEqualStrings("src/c.zig", pairs[0].file1);
    try std.testing.expectEqual(@as(i64, 30), pairs[0].roi);
    try std.testing.expectEqual(@as(usize, 2), pairs[1].hits);
    try std.testing.expectEqual(@as(i64, 20), pairs[1].unique_side1);
    try std.testing.expectEqual(@as(i64, 23), pairs[1].unique_side2);
}

test "non-zig report parsing fails loud instead of defaulting to zero" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(a);
    const ctx: proc.Ctx = .{ .gpa = a, .io = std.testing.io, .environ = &env, .root = "/repo" };
    var job = Job.init(&ctx);
    defer job.deinit();
    const side = "{\"name\":\"a.c\",\"start\":1,\"end\":5}";
    const stats = "\"statistics\":{\"total\":{\"clones\":1,\"duplicatedLines\":5}}";
    const entry = "{\"format\":\"c\",\"lines\":5,\"tokens\":50,\"firstFile\":" ++ side ++
        ",\"secondFile\":" ++ side ++ "}";
    const good_text = "{\"duplicates\":[" ++ entry ++ "]," ++ stats ++ "}";
    const good = try std.json.parseFromSliceLeaky(Json, a, good_text, .{});
    const got = try nonZigFromReport(&job, good);
    try std.testing.expectEqual(@as(i64, 5), got.duplicated_lines);
    try std.testing.expectEqualStrings("a.c:1-5", got.hits[0].a);
    const array = try std.json.parseFromSliceLeaky(Json, a, "[]", .{});
    try std.testing.expectError(error.ToolFailure, nonZigFromReport(&job, array));
    const empty = try std.json.parseFromSliceLeaky(Json, a, "{}", .{});
    try std.testing.expectError(error.ToolFailure, nonZigFromReport(&job, empty));
    const no_lines = "{\"duplicates\":[{\"firstFile\":" ++ side ++ "}]," ++ stats ++ "}";
    const bad = try std.json.parseFromSliceLeaky(Json, a, no_lines, .{});
    try std.testing.expectError(error.ToolFailure, nonZigFromReport(&job, bad));
    try std.testing.expect(std.mem.indexOf(u8, job.out.items, "lacks 'lines'") != null);
}

test "complement spans cover exactly the bytes outside the test blocks" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tests = [_]lex.Span{ .{ .start = 2, .end = 4 }, .{ .start = 6, .end = 7 } };
    const rest = try complement(a, &tests, 10);
    try std.testing.expectEqual(@as(usize, 3), rest.len);
    try std.testing.expectEqual(@as(usize, 4), rest[1].start);
    try std.testing.expectEqual(@as(usize, 10), rest[2].end);
    const none = try complement(a, &.{}, 5);
    try std.testing.expectEqual(@as(usize, 1), none.len);
    try std.testing.expectEqual(@as(usize, 5), none[0].end);
}

test "lenient flags drop only fail-on-empty and append the extras" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const got = try lenientFlags(arena.allocator(), &jscpd.t1_flags, &tools_ignore);
    try std.testing.expectEqual(jscpd.t1_flags.len - 1 + tools_ignore.len, got.len);
    for (got) |f| try std.testing.expect(!std.mem.eql(u8, f, jscpd.fail_on_empty));
    try std.testing.expectEqualStrings("--ignore", got[got.len - 2]);
}

test {
    _ = cluster;
    _ = radar;
}
