//! jscpd sweep report (`--mode sweep`) and baseline rewrite (`--update-baseline`).

const std = @import("std");
const proc = @import("proc.zig");
const jscpd = @import("jscpd.zig");
const clones = @import("jscpd_clones.zig");
const sweep = @import("jscpd_sweep.zig");
const radar = @import("jscpd_radar.zig");
const assert = std.debug.assert;
const Job = proc.Job;
const Json = proc.Json;

const top_pairs: usize = 15;
const top_clusters: usize = 12;
const top_hotspots: usize = 10;
const big_file_prod_loc = sweep.big_file_prod_loc;
const deep_nest = sweep.deep_nest;
const deep_fn_weight = sweep.deep_fn_weight;
const countsMap = sweep.countsMap;
const t2_min_tokens_label = "4.5";

/// Companion baseline document; field order is the sorted key order Python wrote.
const Companion = struct {
    per_file_unique_dup: std.json.ArrayHashMap(i64),
    prod_loc: i64,
    t1_prod_dup_lines: i64,
    t2_precommit_dup_lines: i64,
    t2_precommit_per_file_unique_dup: std.json.ArrayHashMap(i64),
    t3_dup_lines: i64,
    test_loc: i64,
    total_dup_lines: i64,
    version: i64,
};

fn writeJson(job: *Job, path: []const u8, value: anytype) !void {
    assert(path.len > 0);
    assert(@typeInfo(@TypeOf(value)) == .@"struct");
    const a = job.alloc();
    const text = try std.json.Stringify.valueAlloc(a, value, .{ .whitespace = .indent_2 });
    try proc.makeParent(job, path);
    try proc.writeFile(job, path, try std.fmt.allocPrint(a, "{s}\n", .{text}));
}

/// Rewrite the jscpd baseline and its companion from the current tree.
pub fn updateBaseline(job: *Job, baseline: []const u8) !bool {
    assert(baseline.len > 0);
    assert(std.fs.path.isAbsolute(baseline));
    const a = job.alloc();
    try proc.makeParent(job, baseline);
    const dual = try jscpd.dualScan(job, baseline, &.{"--update-baseline"}, job.ctx.root);
    const t2_pf = try clones.perFileUnique(a, dual.t2);
    const sw = try sweep.analyze(job);
    const comp: Companion = .{
        .per_file_unique_dup = try countsMap(a, try clones.perFileUnique(a, dual.t1)),
        .prod_loc = sw.prod_loc,
        .t1_prod_dup_lines = sw.t1_prod_dup_lines,
        .t2_precommit_dup_lines = clones.sumCounts(t2_pf),
        .t2_precommit_per_file_unique_dup = try countsMap(a, t2_pf),
        .t3_dup_lines = sw.t3_dup_lines,
        .test_loc = sw.test_loc,
        .total_dup_lines = dual.t1_net,
        .version = 2,
    };
    const comp_path = try jscpd.companionPath(a, baseline);
    try writeJson(job, comp_path, comp);
    try job.say("baseline written: {s}\ncompanion written: {s}\n", .{ baseline, comp_path });
    try job.say("  t1_dup={d} t2_precommit_dup={d} t3_sweep_dup={d} prod_loc={d} test_loc={d}", .{
        comp.total_dup_lines,
        comp.t2_precommit_dup_lines,
        comp.t3_dup_lines,
        comp.prod_loc,
        comp.test_loc,
    });
    return true;
}

fn trendLine(job: *Job, label: []const u8, now: i64, base: ?i64) !void {
    assert(label.len > 0);
    assert(label.len < 22);
    const now_u: u64 = @intCast(@max(now, 0));
    if (base) |b| {
        const base_u: u64 = @intCast(@max(b, 0));
        const delta = now - b;
        const sign: []const u8 = if (delta >= 0) "+" else "";
        const text = try std.fmt.allocPrint(job.alloc(), "{s}{d}", .{ sign, delta });
        try job.say("  {s:<22}{d:>9}{d:>9}{s:>9}\n", .{ label, now_u, base_u, text });
    } else {
        try job.say("  {s:<22}{d:>9}{s:>9}{s:>9}\n", .{ label, now_u, "-", "-" });
    }
}

fn baseOf(comp: ?Json, key: []const u8) ?i64 {
    assert(key.len > 0);
    assert(key.len < 64);
    const doc = comp orelse return null;
    const v = proc.objGet(doc, key) orelse return null;
    return proc.jsonInt(v, 0);
}

fn printSummary(job: *Job, sw: sweep.Sweep, comp: ?Json, baseline: []const u8) !void {
    assert(sw.prod_loc >= 0);
    assert(baseline.len > 0);
    try job.say(
        "== jscpd sweep (prod-only: T1 exact + T3-med -l7 -k60 id=cons +lit gap=5) ==\n",
        .{},
    );
    if (comp == null) {
        try job.say(
            "!! no baseline at {s} (or companion) - trend unavailable; run: {s}\n",
            .{ baseline, jscpd.update_hint },
        );
    }
    try job.say("  {s:<22}{s:>9}{s:>9}{s:>9}\n", .{ "metric", "now", "base", "delta" });
    try trendLine(job, "prod_loc", sw.prod_loc, baseOf(comp, "prod_loc"));
    try trendLine(job, "test_loc", sw.test_loc, baseOf(comp, "test_loc"));
    const t1_base = baseOf(comp, "t1_prod_dup_lines");
    try trendLine(job, "t1_prod_dup_lines", sw.t1_prod_dup_lines, t1_base);
    try trendLine(job, "t3_dup_lines", sw.t3_dup_lines, baseOf(comp, "t3_dup_lines"));
    try job.say(
        "  t3 raw clones {d}, dropped self-overlap {d}, low-density(<{s} tok/line) {d}, " ++
            "import-blocks {d}\n",
        .{
            sw.t3_raw_clones,
            sw.t3_self_overlap_dropped,
            t2_min_tokens_label,
            sw.t3_low_density_dropped,
            sw.t3_import_blocks_dropped,
        },
    );
    try job.say(
        "  files > {d} prod LOC: {d}   functions with brace depth >= {d}: {d}\n",
        .{ big_file_prod_loc, sw.files_over_2000_prod_loc.len, deep_nest, sw.deep_functions.len },
    );
    try job.say(
        "  test-only T3 dup: {d} lines ({d} clones)   tools/ T1 dup: {d} lines ({d} clones)\n",
        .{ sw.test_dup_lines, sw.test_clones, sw.tools_dup_lines, sw.tools_clones },
    );
}

fn printPairs(job: *Job, pairs: []const sweep.Pair) !void {
    try job.say(
        "\nTop {d} T3-med consolidation targets (ranked by min unique lines per side)\n",
        .{top_pairs},
    );
    try printPairRows(job, pairs[0..@min(pairs.len, top_pairs)]);
}

/// Top cross-file pairs (already ROI-ranked): intra-file monoliths otherwise hide them.
fn printCrossFilePairs(job: *Job, pairs: []const sweep.Pair) !void {
    assert(pairs.len == 0 or pairs[0].roi >= 0);
    var cross: std.ArrayList(sweep.Pair) = .empty;
    for (pairs) |r| {
        if (!std.mem.eql(u8, r.file1, r.file2)) try cross.append(job.alloc(), r);
    }
    const shown = @min(cross.items.len, top_pairs);
    try job.say(
        "\nTop {d} cross-file T3-med consolidation targets (of {d} cross-file pairs)\n",
        .{ shown, cross.items.len },
    );
    try printPairRows(job, cross.items[0..shown]);
}

fn printPairRows(job: *Job, rows: []const sweep.Pair) !void {
    assert(rows.len <= top_pairs);
    for (rows, 1..) |r, i| {
        const kind = if (std.mem.eql(u8, r.file1, r.file2)) "intra-file" else "cross-file";
        const roi_u: u64 = @intCast(@max(r.roi, 0));
        try job.say("  {d:>2}. roi={d:<4} {d}/{d} lines, {d} hit(s), {s}\n", .{
            i, roi_u, r.unique_side1, r.unique_side2, r.hits, kind,
        });
        try job.say("      {s} <-> {s}\n      largest: {s}\n", .{ r.file1, r.file2, r.largest });
    }
}

fn printClusters(job: *Job, rows: []const sweep.Cluster) !void {
    try job.say(
        "\nTop {d} T3-med N-way clone clusters (avg_lines * (copies - 1))\n",
        .{top_clusters},
    );
    for (rows[0..@min(rows.len, top_clusters)], 1..) |r, i| {
        const shown = try std.mem.join(job.alloc(), ", ", r.locations[0..@min(r.locations.len, 4)]);
        try job.say("  {d:>2}. score={d:<7.1} copies={d} avg={d:.1} lines\n      {s}", .{
            i, r.score, r.copies, r.avg_lines, shown,
        });
        if (r.locations.len > 4) try job.say(", +{d} more", .{r.locations.len - 4});
        try job.say("\n", .{});
    }
}

fn printHotspots(job: *Job, rows: []const sweep.Hotspot) !void {
    try job.say(
        "\nTop {d} bloat hotspots (score = t3_dup_lines + {d}*deep_fns + (prod_loc-2000)/10)\n",
        .{ top_hotspots, deep_fn_weight },
    );
    try job.say("  {s:<34}{s:>9}{s:>8}{s:>7}{s:>8}{s:>8}\n", .{
        "file", "prod_loc", "t3_dup", "dens", "deepfn", "maxdep",
    });
    for (rows[0..@min(rows.len, top_hotspots)]) |r| {
        const dens = try std.fmt.allocPrint(job.alloc(), "{d:.1}%", .{r.t3_density * 100.0});
        try job.say("  {s:<34}{d:>9}{d:>8}{s:>7}{d:>8}{d:>8}{s}\n", .{
            r.file,
            r.prod_loc,
            r.t3_dup_lines,
            dens,
            r.deep_functions,
            r.deepest,
            if (r.over_2000) " >2000" else "",
        });
    }
}

fn printNonZig(job: *Job, nz: sweep.NonZig) !void {
    assert(nz.clones >= 0);
    assert(nz.hits.len <= 10);
    try job.say(
        "\nNon-Zig AST similarity (--similarity=0.75 across sdk/tools/include/site/src): " ++
            "{d} clones, {d} dup lines\n",
        .{ nz.clones, nz.duplicated_lines },
    );
    for (nz.hits[0..@min(nz.hits.len, 6)]) |h| {
        try job.say("  [{s} {s}] {s} <-> {s} ({d}L)\n", .{ h.format, h.kind, h.a, h.b, h.lines });
    }
}

/// The sweep report; always succeeds unless a tool fails (matches the Python exit code).
pub fn runSweep(job: *Job, baseline: []const u8, json_out: ?[]const u8) !bool {
    assert(baseline.len > 0);
    assert(std.fs.path.isAbsolute(baseline));
    const sw = try sweep.analyze(job);
    const comp = try jscpd.loadCompanion(job, baseline, false);
    if (json_out) |path| try writeJson(job, path, sw);
    try printSummary(job, sw, comp, baseline);
    try printPairs(job, sw.pairs);
    try printCrossFilePairs(job, sw.pairs);
    try printClusters(job, sw.clusters);
    try printHotspots(job, sw.hotspots);
    try radar.printComplexity(job, sw.complexity_summary);
    try printNonZig(job, sw.non_zig_similarity);
    return true;
}

test "companion serializes keys in sorted order with nested maps" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rows = [_]clones.FileCount{.{ .file = "src/a.zig", .n = 7 }};
    const comp: Companion = .{
        .per_file_unique_dup = try countsMap(a, &rows),
        .prod_loc = 10,
        .t1_prod_dup_lines = 1,
        .t2_precommit_dup_lines = 2,
        .t2_precommit_per_file_unique_dup = try countsMap(a, &.{}),
        .t3_dup_lines = 3,
        .test_loc = 4,
        .total_dup_lines = 5,
        .version = 2,
    };
    const text = try std.json.Stringify.valueAlloc(a, comp, .{ .whitespace = .indent_2 });
    const want =
        \\{
        \\  "per_file_unique_dup": {
        \\    "src/a.zig": 7
        \\  },
        \\  "prod_loc": 10,
        \\  "t1_prod_dup_lines": 1,
        \\  "t2_precommit_dup_lines": 2,
        \\  "t2_precommit_per_file_unique_dup": {},
        \\  "t3_dup_lines": 3,
        \\  "test_loc": 4,
        \\  "total_dup_lines": 5,
        \\  "version": 2
        \\}
    ;
    try std.testing.expectEqualStrings(want, text);
}

test "baseOf reads integers and tolerates a missing companion" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const text = "{\"prod_loc\": 42}";
    const doc = try std.json.parseFromSliceLeaky(Json, arena.allocator(), text, .{});
    try std.testing.expectEqual(@as(?i64, 42), baseOf(doc, "prod_loc"));
    try std.testing.expectEqual(@as(?i64, null), baseOf(doc, "test_loc"));
    try std.testing.expectEqual(@as(?i64, null), baseOf(null, "prod_loc"));
}
