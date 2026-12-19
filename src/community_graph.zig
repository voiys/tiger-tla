//! SVG element rendering and the Graphs / UndirectedGraphs search builtins.

const std = @import("std");
const assert = std.debug.assert;
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const Fn = stdlib.Fn;
const none = value.none;
const community_util = @import("community_util.zig");

const field = community_util.field;
const int_field = community_util.int_field;
const record = community_util.record;
const simple_paths_max = community_util.simple_paths_max;

// ==================================================================== SVG

/// The text of an SVG element record `[name, attrs, children, innerText]` (SVG.java): attribute
/// names with `_` as `-`, values single-quoted, inner text before the children.
pub fn svg_elem_to_string(p: *ValuePool, root: ValueId) Error!ValueId {
    assert(root != none);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(p.gpa);
    const Job = struct { elem: ValueId, close: bool };
    var stack: std.ArrayList(Job) = .empty;
    defer stack.deinit(p.gpa);
    try stack.append(p.gpa, .{ .elem = root, .close = false });
    while (stack.pop()) |job| {
        if (stack.items.len >= simple_paths_max) return p.fail("The SVG tree is too large.", .{});
        const name = try svg_field(p, job.elem, "name");
        if (p.tag(name) != .str_v) {
            return p.fail_value("An SVG element name is not a string: ", name, "");
        }
        if (job.close) {
            try out.print(p.gpa, "</{s}>", .{p.text_of(name)});
            continue;
        }
        try out.print(p.gpa, "<{s}", .{p.text_of(name)});
        try svg_attrs(p, try svg_field(p, job.elem, "attrs"), &out);
        try out.append(p.gpa, '>');
        try svg_inner_text(p, try svg_field(p, job.elem, "innerText"), &out);
        try stack.append(p.gpa, .{ .elem = job.elem, .close = true });
        const children = try svg_field(p, job.elem, "children");
        var kids: std.ArrayList(ValueId) = .empty;
        defer kids.deinit(p.gpa);
        try values_in_order(p, children, &kids);
        var k = kids.items.len;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, .{ .elem = kids.items[k], .close = false });
        }
    }
    assert(out.items.len > 0);
    return p.mk_str_text(out.items);
}

fn svg_field(p: *ValuePool, elem: ValueId, name: []const u8) Error!ValueId {
    assert(elem != none);
    assert(name.len > 0);
    if (!p.is_fcn_like(elem) and elem != p.empty_tuple) {
        return p.fail_value("An SVG element must be a record. Value given: ", elem, "");
    }
    return try field(p, elem, name) orelse p.fail_value(
        "An SVG element lacks a field: ",
        elem,
        "",
    );
}

/// The values of a tuple in order, or of a record or function in the order of its domain
/// (record fields in string-intern order, as TLC's normalized records keep them).
fn values_in_order(p: *ValuePool, f: ValueId, out: *std.ArrayList(ValueId)) Error!void {
    assert(f != none);
    if (f == p.empty_tuple) return;
    if (!p.is_fcn_like(f)) return p.fail_value(
        "Was unable to convert element to a tuple or (function) record: ",
        f,
        "",
    );
    const start = out.items.len;
    var k: u32 = 0;
    while (k < p.fcn_len(f)) : (k += 1) try out.append(p.gpa, p.fcn_val_at(f, k));
    assert(out.items.len - start == p.fcn_len(f));
}

/// ` name='value'` per attribute, `_` in names written as `-`.
fn svg_attrs(p: *ValuePool, attrs: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(attrs != none);
    if (attrs == p.empty_tuple) return;
    if (p.tag(attrs) != .record) return p.fail_value(
        "Was unable to convert element to a record: ",
        attrs,
        "",
    );
    var k: u32 = 0;
    while (k < p.fcn_len(attrs)) : (k += 1) {
        const v = p.fcn_val_at(attrs, k);
        if (p.tag(v) != .str_v) return p.fail_value("An SVG attribute is not a string: ", v, "");
        try out.append(p.gpa, ' ');
        for (p.strings.get(p.kid(attrs, k))) |c| try out.append(p.gpa, if (c == '_') '-' else c);
        try out.print(p.gpa, "='{s}'", .{p.text_of(v)});
    }
    assert(k == p.fcn_len(attrs));
}

fn svg_inner_text(p: *ValuePool, text_v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(text_v != none);
    if (p.tag(text_v) != .str_v) {
        return p.fail_value("An SVG innerText is not a string: ", text_v, "");
    }
    const text = p.text_of(text_v);
    var i: usize = 0;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], "<<")) {
            try out.appendSlice(p.gpa, "&lt;&lt;");
            i += 2;
        } else if (std.mem.startsWith(u8, text[i..], ">>")) {
            try out.appendSlice(p.gpa, "&gt;&gt;");
            i += 2;
        } else {
            try out.append(p.gpa, text[i]);
            i += 1;
        }
    }
    assert(i == text.len);
}

fn point(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    assert(x >= std.math.minInt(i32));
    assert(x <= std.math.maxInt(i32));
    assert(y >= std.math.minInt(i32));
    assert(y <= std.math.maxInt(i32));
    const vals = [_]ValueId{ try p.mk_int(x), try p.mk_int(y) };
    return record(p, &.{ "x", "y" }, &vals);
}

/// Java's `(int)` of a double: truncation toward zero, saturating, NaN as 0.
fn java_int(d: f64) i64 {
    if (std.math.isNan(d)) return 0;
    assert(!std.math.isNan(d));
    const lo: f64 = std.math.minInt(i32);
    const hi: f64 = std.math.maxInt(i32);
    const r: i64 = @intFromFloat(@trunc(std.math.clamp(d, lo, hi)));
    assert(r >= std.math.minInt(i32));
    assert(r <= std.math.maxInt(i32));
    return r;
}

/// `NodeOfRingNetwork(cx, cy, r, n, m)`: node n of m on a circle of radius r around (cx, cy).
pub fn node_of_ring_network(p: *ValuePool, args: []const ValueId) Error!ValueId {
    assert(args.len == 5);
    var v: [5]f64 = undefined;
    for (args, 0..) |a, k| {
        v[k] = @floatFromInt(try stdlib.int_arg(p, a, "NodeOfRingNetwork", @intCast(k)));
    }
    const angle = (2.0 * std.math.pi / v[4]) * v[3];
    const x = java_int(v[0] + v[2] * @cos(angle));
    const y = java_int(v[1] + v[2] * @sin(angle));
    assert(x >= std.math.minInt(i32));
    assert(y >= std.math.minInt(i32));
    return point(p, x, y);
}

/// `PointOnLine(from, to, segment)`: `from + (to - from) / segment`, per coordinate.
pub fn point_on_line(p: *ValuePool, from: ValueId, to: ValueId, seg: ValueId) Error!ValueId {
    const op = "PointOnLine";
    assert(from != none);
    assert(to != none);
    assert(seg != none);
    assert(p.consistent());
    const fx: f64 = @floatFromInt(try int_field(p, from, "x", op));
    const fy: f64 = @floatFromInt(try int_field(p, from, "y", op));
    const tx: f64 = @floatFromInt(try int_field(p, to, "x", op));
    const ty: f64 = @floatFromInt(try int_field(p, to, "y", op));
    const s: f64 = @floatFromInt(try stdlib.int_arg(p, seg, op, 2));
    return point(p, java_int(fx + (tx - fx) / s), java_int(fy + (ty - fy) / s));
}

// ==================================================================== Graphs

/// A graph record's nodes (TLC's normalized order) and its arcs between them, by node index.
const Graph = struct {
    nodes: ValueId,
    n: u32,
    /// arcs as (from, to) node indexes, in edge order (both orientations when undirected)
    arcs: std.ArrayList([2]u32) = .empty,

    fn deinit(self: *Graph, gpa: std.mem.Allocator) void {
        assert(self.arcs.items.len <= std.math.maxInt(u32));
        for (self.arcs.items) |arc| {
            assert(arc[0] < self.n);
            assert(arc[1] < self.n);
        }
        self.arcs.deinit(gpa);
    }
};

fn graph_kind(id: Fn) []const u8 {
    const directed = id == .graph_simple_path or id == .graph_are_connected_in or
        id == .graph_is_strongly_connected;
    assert(directed or id == .ugraph_simple_path or id == .ugraph_are_connected_in or
        id == .ugraph_connected_components);
    const kind: []const u8 = if (directed) "graph" else "undirected graph";
    assert(directed == std.mem.eql(u8, kind, "graph"));
    return kind;
}

pub fn compatible_tag(p: *const ValuePool, a: ValueId, b: ValueId) bool {
    assert(a != none);
    assert(b != none);
    assert(p.consistent());
    return p.tag(a) == p.tag(b) or (p.is_set(a) and p.is_set(b)) or
        (p.is_fcn_like(a) and p.is_fcn_like(b));
}

/// The position of `v` among the elements of enumerated set `c`, or null.
pub fn index_in(p: *ValuePool, c: ValueId, v: ValueId) Error!?u32 {
    assert(p.tag(c) == .set_enum);
    assert(v != none);
    var k: u32 = 0;
    while (k < p.elem_count(c)) : (k += 1) {
        const x = p.elem_at(c, k);
        if (compatible_tag(p, x, v) and try p.value_eq(x, v)) return k;
    }
    return null;
}

/// Validates `[node |-> N, edge |-> E]` (AbstractGraphs.toGraph) and collects its arcs: a
/// directed edge is a 2-tuple, an undirected one a set of one or two nodes; other edges and
/// edges leaving the node set are skipped.
fn load_graph(p: *ValuePool, id: Fn, g: ValueId, op: []const u8, pos: u32) Error!Graph {
    const kind = graph_kind(id);
    assert(op.len > 0);
    var what: std.ArrayList(u8) = .empty;
    defer what.deinit(p.gpa);
    try what.print(p.gpa, "{s} record with a node and an edge field", .{kind});
    const node_set = try field(p, g, "node") orelse none;
    const edge_set = try field(p, g, "edge") orelse none;
    const ok = node_set != none and edge_set != none and p.is_set(node_set) and p.is_set(edge_set);
    if (!ok) return stdlib.arg_err(p, pos, op, what.items, g);
    const directed = std.mem.eql(u8, kind, "graph");
    var graph: Graph = .{ .nodes = try p.elems(node_set), .n = 0 };
    errdefer graph.deinit(p.gpa);
    graph.n = p.elem_count(graph.nodes);
    const edges = try p.elems(edge_set);
    var k: u32 = 0;
    while (k < p.elem_count(edges)) : (k += 1) {
        const e = p.elem_at(edges, k);
        var ends: [2]ValueId = undefined;
        if (directed) {
            if (p.tag(e) != .tuple or p.fcn_len(e) != 2) continue;
            ends = .{ p.kid(e, 0), p.kid(e, 1) };
        } else {
            if (!p.is_set(e) or !p.enumerable(e)) continue;
            const c = try p.elems(e);
            const m = p.elem_count(c);
            if (m == 0 or m > 2) continue;
            ends = .{ p.elem_at(c, 0), p.elem_at(c, m - 1) };
        }
        const from = try index_in(p, graph.nodes, ends[0]) orelse continue;
        const to = try index_in(p, graph.nodes, ends[1]) orelse continue;
        try graph.arcs.append(p.gpa, .{ from, to });
        if (!directed and from != to) try graph.arcs.append(p.gpa, .{ to, from });
    }
    assert(graph.n == p.elem_count(graph.nodes));
    return graph;
}

/// Marks in `seen` every node reachable from `source` (inclusive) along the arcs, reversed when
/// `transpose`; returns how many there are.
fn reach(gpa: std.mem.Allocator, g: *const Graph, source: u32, transpose: bool, seen: []bool) !u32 {
    assert(source < g.n);
    assert(seen.len == g.n);
    @memset(seen, false);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(gpa);
    try queue.append(gpa, source);
    seen[source] = true;
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        for (g.arcs.items) |arc| {
            const from = if (transpose) arc[1] else arc[0];
            const to = if (transpose) arc[0] else arc[1];
            if (from != cur or seen[to]) continue;
            seen[to] = true;
            try queue.append(gpa, to);
        }
    }
    assert(queue.items.len <= g.n);
    return @intCast(queue.items.len);
}

/// `AreConnectedIn(m, n, G)`: FALSE unless both are nodes; then whether n is reachable from m.
pub fn connected_in(p: *ValuePool, id: Fn, args: []const ValueId) Error!ValueId {
    assert(args.len == 3);
    var g = try load_graph(p, id, args[2], "AreConnectedIn", 2);
    defer g.deinit(p.gpa);
    const m = try index_in(p, g.nodes, args[0]) orelse return p.mk_bool(false);
    const n = try index_in(p, g.nodes, args[1]) orelse return p.mk_bool(false);
    if (m == n) return p.mk_bool(true);
    const seen = try p.gpa.alloc(bool, g.n);
    defer p.gpa.free(seen);
    _ = try reach(p.gpa, &g, m, false, seen);
    assert(seen[m]);
    return p.mk_bool(seen[n]);
}

/// `IsStronglyConnected(G)` (Graphs): every node reaches the first one and back.
pub fn strongly_connected(p: *ValuePool, gv: ValueId) Error!ValueId {
    assert(gv != none);
    var g = try load_graph(p, .graph_is_strongly_connected, gv, "IsStronglyConnected", 0);
    defer g.deinit(p.gpa);
    if (g.n == 0) return p.mk_bool(true);
    const seen = try p.gpa.alloc(bool, g.n);
    defer p.gpa.free(seen);
    if (try reach(p.gpa, &g, 0, false, seen) != g.n) return p.mk_bool(false);
    const back = try reach(p.gpa, &g, 0, true, seen);
    assert(back >= 1);
    assert(back <= g.n);
    return p.mk_bool(back == g.n);
}

/// `SimplePath(G)`: every non-empty path without repeated nodes, by backtracking search.
pub fn simple_path(p: *ValuePool, id: Fn, gv: ValueId) Error!ValueId {
    assert(id == .graph_simple_path or id == .ugraph_simple_path);
    var g = try load_graph(p, id, gv, "SimplePath", 0);
    defer g.deinit(p.gpa);
    var paths: std.ArrayList(ValueId) = .empty;
    defer paths.deinit(p.gpa);
    var path: std.ArrayList(u32) = .empty;
    defer path.deinit(p.gpa);
    var next: std.ArrayList(u32) = .empty; // per path position: the next arc to try
    defer next.deinit(p.gpa);
    const on_path = try p.gpa.alloc(bool, g.n);
    defer p.gpa.free(on_path);
    @memset(on_path, false);
    var start: u32 = 0;
    while (start < g.n) : (start += 1) {
        try path.append(p.gpa, start);
        try next.append(p.gpa, 0);
        on_path[start] = true;
        try emit_path(p, &g, path.items, &paths);
        while (path.items.len > 0) {
            const top = path.items.len - 1;
            const arc = next_arc(&g, path.items[top], &next.items[top], on_path) orelse {
                on_path[path.items[top]] = false;
                path.items.len -= 1;
                next.items.len -= 1;
                continue;
            };
            try path.append(p.gpa, arc);
            try next.append(p.gpa, 0);
            on_path[arc] = true;
            try emit_path(p, &g, path.items, &paths);
            if (paths.items.len > simple_paths_max) return p.fail(
                "SimplePath: the graph has more than {d} simple paths.",
                .{simple_paths_max},
            );
        }
    }
    assert(path.items.len == 0);
    return p.mk_set(paths.items);
}

/// The successor of `node` along the next unused arc from `cursor` that leaves the path.
fn next_arc(g: *const Graph, node: u32, cursor: *u32, on_path: []const bool) ?u32 {
    assert(node < g.n);
    assert(on_path.len == g.n);
    while (cursor.* < g.arcs.items.len) {
        const arc = g.arcs.items[cursor.*];
        cursor.* += 1;
        if (arc[0] == node and !on_path[arc[1]]) return arc[1];
    }
    return null;
}

fn emit_path(
    p: *ValuePool,
    g: *const Graph,
    path: []const u32,
    out: *std.ArrayList(ValueId),
) Error!void {
    assert(path.len > 0);
    assert(path.len <= g.n);
    var items: std.ArrayList(ValueId) = .empty;
    defer items.deinit(p.gpa);
    for (path) |k| try items.append(p.gpa, p.elem_at(g.nodes, k));
    try out.append(p.gpa, try p.mk_tuple(items.items));
}

/// `ConnectedComponents(G)` (UndirectedGraphs): union-find over the nodes.
pub fn connected_components(p: *ValuePool, gv: ValueId) Error!ValueId {
    assert(gv != none);
    var g = try load_graph(p, .ugraph_connected_components, gv, "ConnectedComponents", 0);
    defer g.deinit(p.gpa);
    const parent = try p.gpa.alloc(u32, g.n);
    defer p.gpa.free(parent);
    for (parent, 0..) |*x, k| x.* = @intCast(k);
    for (g.arcs.items) |arc| {
        const a = find_root(parent, arc[0]);
        const b = find_root(parent, arc[1]);
        if (a != b) parent[b] = a;
    }
    var comps: std.ArrayList(ValueId) = .empty;
    defer comps.deinit(p.gpa);
    var members: std.ArrayList(ValueId) = .empty;
    defer members.deinit(p.gpa);
    var root: u32 = 0;
    while (root < g.n) : (root += 1) {
        if (find_root(parent, root) != root) continue;
        members.clearRetainingCapacity();
        var k: u32 = 0;
        while (k < g.n) : (k += 1) {
            if (find_root(parent, k) == root) try members.append(p.gpa, p.elem_at(g.nodes, k));
        }
        try comps.append(p.gpa, try p.mk_set(members.items));
    }
    assert(comps.items.len <= g.n);
    return p.mk_set(comps.items);
}

fn find_root(parent: []u32, x0: u32) u32 {
    assert(x0 < parent.len);
    var x = x0;
    var steps: usize = 0;
    while (parent[x] != x) : (steps += 1) {
        assert(steps < parent.len);
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}
