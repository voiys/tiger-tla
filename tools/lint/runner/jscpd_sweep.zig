//! jscpd sweep: prod-only (test blocks blanked, line numbers preserved) Type-1 plus
//! aggressive Type-3-med clone analysis with consolidation targets, N-way clusters and bloat
//! hotspots, plus non-Zig AST similarity and the baseline rewrite (`--update-baseline`).

const std = @import("std");
const proc = @import("proc.zig");
const lex = @import("jscpd_lex.zig");
const jscpd = @import("jscpd.zig");
const clones = @import("jscpd_clones.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;
const Json = proc.Json;
const Hit = clones.Hit;
const Span = clones.Span;
const Strs = []const []const u8;

pub const big_file_prod_loc: i64 = 2000;
pub const deep_nest: i64 = 5;
pub const deep_fn_weight: i64 = 20;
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

pub const Cluster = struct {
    copies: usize,
    avg_lines: f64,
    score: f64,
    locations: Strs,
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
    non_zig_similarity: NonZig,
    per_file_loc: std.json.ArrayHashMap(LocPair),
};

fn round1(x: f64) f64 {
    assert(!std.math.isNan(x));
    assert(!std.math.isInf(x));
    return @round(x * 10.0) / 10.0;
}

// ---------------------------------------------------------------------------
// prod copy
// ---------------------------------------------------------------------------

/// Write a test-stripped, line-preserving copy of `src/` into `dest_src`.
fn buildProdCopy(job: *Job, dest_src: []const u8) ![]const FileInfo {
    assert(dest_src.len > 0);
    assert(std.fs.path.isAbsolute(dest_src));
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
        const out_path = try std.fs.path.join(a, &.{ dest_src, rel });
        try proc.makeParent(job, out_path);
        try proc.writeFile(job, out_path, stripped);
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

/// Disjoint-set over clone regions (iterative find with path halving).
const Dsu = struct {
    parent: std.ArrayList(u32) = .empty,

    fn add(self: *Dsu, a: Allocator) !u32 {
        assert(self.parent.items.len < std.math.maxInt(u32));
        const id: u32 = @intCast(self.parent.items.len);
        try self.parent.append(a, id);
        return id;
    }

    fn find(self: *Dsu, x: u32) u32 {
        assert(x < self.parent.items.len);
        var cur = x;
        while (self.parent.items[cur] != cur) {
            self.parent.items[cur] = self.parent.items[self.parent.items[cur]];
            cur = self.parent.items[cur];
        }
        return cur;
    }

    fn join(self: *Dsu, x: u32, y: u32) void {
        assert(x < self.parent.items.len);
        assert(y < self.parent.items.len);
        const rx = self.find(x);
        const ry = self.find(y);
        if (rx != ry) self.parent.items[rx] = ry;
    }
};

const Node = struct {
    file: []const u8,
    s: i64,
    e: i64,
    id: u32,
};

/// Clone regions interned by `(file, start, end)` with their disjoint-set ids.
const Graph = struct {
    dsu: Dsu = .{},
    nodes: std.ArrayList(Node) = .empty,
    seen: std.StringHashMapUnmanaged(u32) = .empty,

    fn intern(self: *Graph, a: Allocator, file: []const u8, s: i64, e: i64) !u32 {
        assert(file.len > 0);
        assert(s <= e);
        const key = try std.fmt.allocPrint(a, "{s}:{d}:{d}", .{ file, s, e });
        const slot = try self.seen.getOrPut(a, key);
        if (slot.found_existing) return slot.value_ptr.*;
        const id = try self.dsu.add(a);
        slot.value_ptr.* = id;
        try self.nodes.append(a, .{ .file = file, .s = s, .e = e, .id = id });
        return id;
    }
};

fn nodeFileLess(_: void, l: Node, r: Node) bool {
    assert(l.file.len > 0);
    assert(r.file.len > 0);
    const o = std.mem.order(u8, l.file, r.file);
    if (o != .eq) return o == .lt;
    if (l.s != r.s) return l.s < r.s;
    if (l.e != r.e) return l.e < r.e;
    return l.id < r.id;
}

/// Union regions of one file that overlap by at least half of the smaller region.
fn unionOverlaps(dsu: *Dsu, nodes: []const Node) void {
    assert(nodes.len == 0 or nodes[0].s <= nodes[nodes.len - 1].s);
    assert(nodes.len == 0 or std.mem.eql(u8, nodes[0].file, nodes[nodes.len - 1].file));
    var i: usize = 0;
    while (i < nodes.len) : (i += 1) {
        var j = i + 1;
        while (j < nodes.len and std.mem.eql(u8, nodes[j].file, nodes[i].file)) : (j += 1) {
            if (nodes[j].s > nodes[i].e) break;
            const overlap = @min(nodes[i].e, nodes[j].e) - nodes[j].s + 1;
            const shorter = @min(nodes[i].e - nodes[i].s + 1, nodes[j].e - nodes[j].s + 1);
            if (overlap * 2 >= shorter) dsu.join(nodes[i].id, nodes[j].id);
        }
    }
}

const RootNode = struct {
    root: u32,
    node: Node,
};

fn rootNodeLess(_: void, l: RootNode, r: RootNode) bool {
    assert(l.node.file.len > 0);
    assert(r.node.file.len > 0);
    if (l.root != r.root) return l.root < r.root;
    return nodeFileLess({}, l.node, r.node);
}

fn clusterLess(_: void, l: Cluster, r: Cluster) bool {
    assert(l.locations.len > 0);
    assert(r.locations.len > 0);
    if (l.score != r.score) return l.score > r.score;
    return std.mem.order(u8, l.locations[0], r.locations[0]) == .lt;
}

/// One cluster from a run of same-root nodes (sorted by file, then span).
fn makeCluster(a: Allocator, run: []const RootNode) !?Cluster {
    assert(run.len > 0);
    assert(run[0].node.file.len > 0);
    var locs: std.ArrayList([]const u8) = .empty;
    var total: i64 = 0;
    var i: usize = 0;
    while (i < run.len) {
        var spans: std.ArrayList(Span) = .empty;
        const file = run[i].node.file;
        while (i < run.len and std.mem.eql(u8, run[i].node.file, file)) : (i += 1) {
            try spans.append(a, .{ .s = run[i].node.s, .e = run[i].node.e });
        }
        for (try clones.mergeSpans(a, spans.items)) |m| {
            total += m.e - m.s + 1;
            try locs.append(a, try std.fmt.allocPrint(a, "{s}:{d}-{d}", .{ file, m.s, m.e }));
        }
    }
    if (locs.items.len < 2) return null;
    const copies: f64 = @floatFromInt(locs.items.len);
    const avg = @as(f64, @floatFromInt(total)) / copies;
    return .{
        .copies = locs.items.len,
        .avg_lines = round1(avg),
        .score = round1(avg * (copies - 1.0)),
        .locations = locs.items,
    };
}

/// N-way clone clusters, ranked by `avg_lines * (copies - 1)`.
fn buildClusters(a: Allocator, hits: []const Hit) ![]const Cluster {
    assert(hits.len == 0 or hits[0].f1.len > 0);
    var g: Graph = .{};
    for (hits) |h| {
        const x = try g.intern(a, h.f1, h.s1, h.e1);
        const y = try g.intern(a, h.f2, h.s2, h.e2);
        g.dsu.join(x, y);
    }
    const nodes = g.nodes.items;
    std.mem.sort(Node, nodes, {}, nodeFileLess);
    var start: usize = 0;
    for (nodes, 0..) |n, i| {
        if (i + 1 < nodes.len and std.mem.eql(u8, nodes[i + 1].file, n.file)) continue;
        unionOverlaps(&g.dsu, nodes[start .. i + 1]);
        start = i + 1;
    }
    const keyed = try a.alloc(RootNode, nodes.len);
    for (nodes, keyed) |n, *slot| slot.* = .{ .root = g.dsu.find(n.id), .node = n };
    std.mem.sort(RootNode, keyed, {}, rootNodeLess);
    var rows: std.ArrayList(Cluster) = .empty;
    var i: usize = 0;
    while (i < keyed.len) {
        var j = i;
        while (j < keyed.len and keyed[j].root == keyed[i].root) j += 1;
        if (try makeCluster(a, keyed[i..j])) |c| try rows.append(a, c);
        i = j;
    }
    std.mem.sort(Cluster, rows.items, {}, clusterLess);
    return rows.items;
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

pub fn analyze(job: *Job) !Sweep {
    assert(job.ctx.root.len > 0);
    assert(job.out.items.len == 0);
    const a = job.alloc();
    const tmp = try proc.makeTemp(job, "hygiene-sweep-");
    defer proc.removeTree(job, tmp);
    const prod_src = try std.fs.path.join(a, &.{ tmp, jscpd.src_dir });
    const files = try buildProdCopy(job, prod_src);
    const dirs = try existingNonZigDirs(job);
    const paths: Strs = &.{prod_src};
    var s1 = try newScan(job, tmp, "t1", &jscpd.t1_flags, paths);
    defer s1.deinit();
    var s3 = try newScan(job, tmp, "t3", &jscpd.t3_flags, paths);
    defer s3.deinit();
    var sz: ?jscpd.Scan = if (dirs.len > 0)
        try newScan(job, tmp, "nonzig", &non_zig_flags, dirs)
    else
        null;
    defer if (sz) |*scan| scan.deinit();
    var ptrs: [3]*jscpd.Scan = .{ &s1, &s3, &s1 };
    var n_ptrs: usize = 2;
    if (sz) |*scan| {
        ptrs[2] = scan;
        n_ptrs = 3;
    }
    try startAll(ptrs[0..n_ptrs]);
    const r1 = try s1.result(job);
    const r3 = try s3.result(job);
    const non_zig: NonZig = if (sz) |*scan|
        try nonZigFromReport(job, try scan.result(job))
    else
        .{ .clones = 0, .duplicated_lines = 0, .hits = &.{} };
    const t3_raw = try jscpd.hitsFromReport(job, r3, prod_src);
    const filt = try clones.filterT2(job, t3_raw, tmp);
    return assemble(job, files, .{ .filt = filt, .raw = t3_raw.len, .r1 = r1, .non_zig = non_zig });
}

/// Start every scan; join all before returning.
fn startAll(scans: []const *jscpd.Scan) !void {
    assert(scans.len >= 2);
    var started: usize = 0;
    var failure: ?anyerror = null;
    for (scans) |s| {
        s.start() catch |e| {
            failure = e;
            break;
        };
        started += 1;
    }
    for (scans) |s| s.join();
    if (failure) |e| return e;
    assert(started == scans.len);
}

const Inputs = struct {
    filt: clones.Filtered,
    raw: usize,
    r1: Json,
    non_zig: NonZig,
};

fn assemble(job: *Job, files: []const FileInfo, in: Inputs) !Sweep {
    assert(files.len > 0);
    const filt = in.filt;
    const a = job.alloc();
    const t3_pf = try clones.perFileUnique(a, filt.kept);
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
        .t1_prod_dup_lines = try jscpd.reportTotal(job, in.r1, "duplicatedLines"),
        .t1_prod_clones = try jscpd.reportTotal(job, in.r1, "clones"),
        .t3_raw_clones = in.raw,
        .t3_self_overlap_dropped = filt.self_overlap,
        .t3_low_density_dropped = filt.low_density,
        .t3_import_blocks_dropped = filt.import_blocks,
        .t3_dup_lines = clones.sumCounts(t3_pf),
        .t3_per_file_unique_dup = try countsMap(a, t3_pf),
        .pairs = try roiPairs(a, filt.kept),
        .clusters = try buildClusters(a, filt.kept),
        .hotspots = try hotspotsOf(a, files, t3_pf),
        .non_zig_similarity = in.non_zig,
        .per_file_loc = loc,
    };
}

test "round1 rounds to one decimal" {
    try std.testing.expectEqual(@as(f64, 12.5), round1(12.46));
    try std.testing.expectEqual(@as(f64, 3.0), round1(2.96));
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

test "clusters join transitive and overlapping regions" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hits = [_]Hit{
        clones.testHit("src/a.zig", .{ 1, 20 }, "src/b.zig", .{ 1, 20 }, false),
        clones.testHit("src/b.zig", .{ 2, 21 }, "src/c.zig", .{ 5, 24 }, false),
        clones.testHit("src/x.zig", .{ 1, 10 }, "src/y.zig", .{ 1, 10 }, false),
    };
    const rows = try buildClusters(a, &hits);
    try std.testing.expectEqual(@as(usize, 2), rows.len);
    try std.testing.expectEqual(@as(usize, 3), rows[0].copies);
    try std.testing.expectApproxEqAbs(@as(f64, 40.7), rows[0].score, 0.001);
    try std.testing.expectEqual(@as(usize, 2), rows[1].copies);
    try std.testing.expectEqualStrings("src/x.zig:1-10", rows[1].locations[0]);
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
