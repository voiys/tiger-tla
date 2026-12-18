//! N-way clone clusters for the jscpd sweep: clone regions interned by `(file, start, end)`,
//! joined through a disjoint set (clone pairs plus same-file overlaps) and ranked by
//! `avg_lines * (copies - 1)`.

const std = @import("std");
const clones = @import("jscpd_clones.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Hit = clones.Hit;
const Span = clones.Span;
const Strs = []const []const u8;

pub const Cluster = struct {
    copies: usize,
    avg_lines: f64,
    score: f64,
    locations: Strs,
};

fn round1(x: f64) f64 {
    assert(!std.math.isNan(x));
    assert(!std.math.isInf(x));
    return @round(x * 10.0) / 10.0;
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
pub fn buildClusters(a: Allocator, hits: []const Hit) ![]const Cluster {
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

test "round1 rounds to one decimal" {
    try std.testing.expectEqual(@as(f64, 12.5), round1(12.46));
    try std.testing.expectEqual(@as(f64, 3.0), round1(2.96));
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
