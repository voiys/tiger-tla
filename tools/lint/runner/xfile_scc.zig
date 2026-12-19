//! Iterative Tarjan SCC plus concrete cross-file witness cycles for `xfile_recursion.zig`,
//! together with the canary fixtures that prove the detector end to end.
//!
//! Zero recursion: Tarjan runs on an explicit call stack and witnesses come from bounded BFS.
//! Any strongly connected component holding functions from at least two distinct files holds
//! a cross-file call cycle, so no per-node cycle search is needed: `O(V + E)` for the
//! components and `O(V + E)` per reported witness.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

pub const Edges = []const std.ArrayList(u32);

const unset: u32 = std.math.maxInt(u32);

const Frame = struct { node: u32, pos: u32 };
const Candidate = struct { start: u32, comp: u32 };

const Tarjan = struct {
    edges: Edges,
    file_of: []const u32,
    index: []u32,
    low: []u32,
    on_stack: []bool,
    comp: []u32,
    scc_stack: std.ArrayList(u32) = .empty,
    calls: std.ArrayList(Frame) = .empty,
    cands: std.ArrayList(Candidate) = .empty,
    next_index: u32 = 1,
    next_comp: u32 = 0,

    fn init(a: Allocator, edges: Edges, file_of: []const u32) !Tarjan {
        assert(edges.len == file_of.len);
        assert(edges.len < unset);
        const n = edges.len;
        const t: Tarjan = .{
            .edges = edges,
            .file_of = file_of,
            .index = try a.alloc(u32, n),
            .low = try a.alloc(u32, n),
            .on_stack = try a.alloc(bool, n),
            .comp = try a.alloc(u32, n),
        };
        @memset(t.index, 0);
        @memset(t.low, 0);
        @memset(t.on_stack, false);
        @memset(t.comp, unset);
        return t;
    }

    fn open(self: *Tarjan, a: Allocator, v: u32) !void {
        assert(self.index[v] == 0);
        assert(self.next_index < unset);
        self.index[v] = self.next_index;
        self.low[v] = self.next_index;
        self.next_index += 1;
        self.on_stack[v] = true;
        try self.scc_stack.append(a, v);
        try self.calls.append(a, .{ .node = v, .pos = 0 });
    }

    /// Pop the finished component rooted at `v`; remember a witness start when it spans files.
    fn closeScc(self: *Tarjan, a: Allocator, v: u32) !void {
        assert(self.low[v] == self.index[v]);
        assert(self.scc_stack.items.len > 0);
        const id = self.next_comp;
        self.next_comp += 1;
        var multi_file = false;
        while (self.scc_stack.pop()) |w| {
            self.on_stack[w] = false;
            self.comp[w] = id;
            if (self.file_of[w] != self.file_of[v]) multi_file = true;
            if (w == v) break;
        }
        if (multi_file) try self.cands.append(a, .{ .start = v, .comp = id });
    }

    /// Advance the top call frame by one edge, or finish it and fold its low-link upward.
    fn step(self: *Tarjan, a: Allocator) !void {
        assert(self.calls.items.len > 0);
        const top = &self.calls.items[self.calls.items.len - 1];
        const v = top.node;
        const out = self.edges[v].items;
        if (top.pos < out.len) {
            const w = out[top.pos];
            top.pos += 1;
            if (self.index[w] == 0) {
                try self.open(a, w);
            } else if (self.on_stack[w]) {
                self.low[v] = @min(self.low[v], self.index[w]);
            }
            return;
        }
        if (self.low[v] == self.index[v]) try self.closeScc(a, v);
        self.calls.items.len -= 1;
        if (self.calls.items.len > 0) {
            const parent = self.calls.items[self.calls.items.len - 1].node;
            self.low[parent] = @min(self.low[parent], self.low[v]);
        }
    }

    fn run(self: *Tarjan, a: Allocator) !void {
        assert(self.calls.items.len == 0);
        assert(self.next_index == 1);
        for (0..self.edges.len) |i| {
            const root: u32 = @intCast(i);
            if (self.index[root] != 0) continue;
            try self.open(a, root);
            while (self.calls.items.len > 0) try self.step(a);
        }
        assert(self.scc_stack.items.len == 0);
    }
};

/// Reusable BFS scratch restricted to one SCC at a time (stamps avoid per-search clears).
const Bfs = struct {
    edges: Edges,
    file_of: []const u32,
    comp: []const u32,
    seen: []u32,
    parent: []u32,
    queue: std.ArrayList(u32) = .empty,
    stamp: u32 = 0,

    fn init(a: Allocator, t: *const Tarjan) !Bfs {
        assert(t.edges.len == t.comp.len);
        assert(t.next_comp <= t.edges.len);
        const seen = try a.alloc(u32, t.edges.len);
        @memset(seen, 0);
        return .{
            .edges = t.edges,
            .file_of = t.file_of,
            .comp = t.comp,
            .seen = seen,
            .parent = try a.alloc(u32, t.edges.len),
        };
    }

    fn isGoal(self: *const Bfs, src: u32, target: ?u32, w: u32) bool {
        assert(src != w);
        if (target) |t| return w == t;
        return self.file_of[w] != self.file_of[src];
    }

    fn unwind(self: *const Bfs, a: Allocator, src: u32, hit: u32) ![]u32 {
        assert(src != hit);
        var out: std.ArrayList(u32) = .empty;
        var cur = hit;
        while (cur != src) : (cur = self.parent[cur]) try out.append(a, cur);
        try out.append(a, src);
        std.mem.reverse(u32, out.items);
        return out.items;
    }

    /// Shortest path `src ... hit` inside component `comp_id`. The goal is `target` when
    /// given, otherwise the nearest vertex living in a different file than `src`.
    fn path(self: *Bfs, a: Allocator, comp_id: u32, src: u32, target: ?u32) !?[]u32 {
        assert(self.comp[src] == comp_id);
        assert(self.stamp < unset - 1);
        self.stamp += 1;
        self.queue.clearRetainingCapacity();
        self.seen[src] = self.stamp;
        try self.queue.append(a, src);
        var head: usize = 0;
        while (head < self.queue.items.len) : (head += 1) {
            const cur = self.queue.items[head];
            for (self.edges[cur].items) |w| {
                if (self.comp[w] != comp_id or self.seen[w] == self.stamp) continue;
                self.seen[w] = self.stamp;
                self.parent[w] = cur;
                if (self.isGoal(src, target, w)) return try self.unwind(a, src, w);
                try self.queue.append(a, w);
            }
        }
        return null;
    }
};

/// One concrete closed call walk per SCC that spans at least two files. Each walk lists its
/// functions once in call order (the caller closes it by returning to the first entry).
pub fn crossFileCycles(a: Allocator, edges: Edges, file_of: []const u32) ![]const []const u32 {
    assert(edges.len == file_of.len);
    assert(edges.len < unset);
    var t = try Tarjan.init(a, edges, file_of);
    try t.run(a);
    var bfs = try Bfs.init(a, &t);
    var out: std.ArrayList([]const u32) = .empty;
    for (t.cands.items) |c| {
        const fwd = try bfs.path(a, c.comp, c.start, null) orelse return error.SccWitnessMissing;
        const far = fwd[fwd.len - 1];
        const back = try bfs.path(a, c.comp, far, c.start) orelse return error.SccWitnessMissing;
        assert(fwd.len >= 2);
        assert(back.len >= 2);
        const cyc = try a.alloc(u32, fwd.len + back.len - 2);
        @memcpy(cyc[0..fwd.len], fwd);
        @memcpy(cyc[fwd.len..], back[1 .. back.len - 1]);
        try out.append(a, cyc);
    }
    return out.items;
}

/// One source file written under `<tmp>/src` by an `xfile_recursion` canary case.
pub const Fixture = struct { name: []const u8, src: []const u8 };

pub const canary_direct = [_]Fixture{
    .{ .name = "a.zig", .src = "const b = @import(\"b.zig\");\npub fn fa() void { b.fb(); }\n" },
    .{ .name = "b.zig", .src = "const a = @import(\"a.zig\");\npub fn fb() void { a.fa(); }\n" },
};

pub const canary_anytype = [_]Fixture{
    .{ .name = "parent.zig", .src =
    \\const sub = @import("parent_sub.zig");
    \\const S = struct { pub fn tick(self: *S) void { sub.step(self); } };
    \\
    },
    .{ .name = "parent_sub.zig", .src = "pub fn step(self: anytype) void { self.tick(); }\n" },
};

pub const canary_acyclic = [_]Fixture{
    .{ .name = "a.zig", .src = "const b = @import(\"b.zig\");\npub fn fa() void { b.fb(); }\n" },
    .{ .name = "b.zig", .src = "pub fn fb() void {}\n" },
};

pub const canary_alias = [_]Fixture{
    .{ .name = "a.zig", .src =
    \\const b = @import("b.zig");
    \\const S = b.S;
    \\pub fn f(self: *S) void { self.bar(); }
    \\
    },
    .{ .name = "b.zig", .src =
    \\const a = @import("a.zig");
    \\pub const S = struct { pub fn bar(self: *S) void { a.f(self); } };
    \\
    },
};

/// Container-level re-export called through a local `*S` self type.
pub const canary_reexport = [_]Fixture{
    .{ .name = "parent.zig", .src =
    \\const sub = @import("parent_sub.zig");
    \\const S = struct {
    \\    pub const step = sub.step;
    \\    pub fn tick(self: *S) void { self.step(); }
    \\};
    \\
    },
    .{ .name = "parent_sub.zig", .src = "pub fn step(self: anytype) void { self.tick(); }\n" },
};

/// `self: anytype` callee resolved through a renamed container-level re-export in the parent.
pub const canary_parent_reexport = [_]Fixture{
    .{ .name = "parent.zig", .src =
    \\const sub = @import("parent_sub.zig");
    \\const S = struct {
    \\    pub const step = sub.stepImpl;
    \\    pub fn tick(self: *S) void { sub.go(self); }
    \\};
    \\
    },
    .{ .name = "parent_sub.zig", .src =
    \\pub fn go(self: anytype) void { self.step(); }
    \\pub fn stepImpl(self: anytype) void { self.tick(); }
    \\
    },
};

/// Both files hold shorter same-file cycles that must not hide the cross-file one.
pub const canary_masked = [_]Fixture{
    .{ .name = "a.zig", .src =
    \\const b = @import("b.zig");
    \\pub fn f1() void { f2(); b.g1(); }
    \\pub fn f2() void { f1(); }
    \\
    },
    .{ .name = "b.zig", .src =
    \\const a = @import("a.zig");
    \\pub fn g1() void { g2(); a.f1(); }
    \\pub fn g2() void { g1(); }
    \\
    },
};

fn buildEdges(a: Allocator, n: usize, pairs: []const [2]u32) !Edges {
    assert(n > 0);
    assert(n < unset);
    const edges = try a.alloc(std.ArrayList(u32), n);
    for (edges) |*list| list.* = .empty;
    for (pairs) |p| try edges[p[0]].append(a, p[1]);
    return edges;
}

test "cross-file cycle survives shorter same-file cycles" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pairs = [_][2]u32{ .{ 0, 1 }, .{ 1, 0 }, .{ 2, 3 }, .{ 3, 2 }, .{ 0, 2 }, .{ 2, 0 } };
    const files = [_]u32{ 0, 0, 1, 1 };
    const cycles = try crossFileCycles(a, try buildEdges(a, 4, &pairs), &files);
    try std.testing.expectEqual(@as(usize, 1), cycles.len);
    var in_file = [_]bool{ false, false };
    for (cycles[0]) |v| in_file[files[v]] = true;
    try std.testing.expect(in_file[0]);
    try std.testing.expect(in_file[1]);
}

test "same-file cycles and acyclic cross-file calls report nothing" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pairs = [_][2]u32{ .{ 0, 1 }, .{ 1, 0 }, .{ 2, 3 }, .{ 3, 2 }, .{ 1, 2 } };
    const files = [_]u32{ 0, 0, 1, 1 };
    const cycles = try crossFileCycles(a, try buildEdges(a, 4, &pairs), &files);
    try std.testing.expectEqual(@as(usize, 0), cycles.len);
}

test "disjoint cross-file components each yield one valid walk" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pairs = [_][2]u32{ .{ 0, 1 }, .{ 1, 0 }, .{ 2, 3 }, .{ 3, 4 }, .{ 4, 2 } };
    const files = [_]u32{ 0, 1, 0, 1, 0 };
    const edges = try buildEdges(a, 5, &pairs);
    const cycles = try crossFileCycles(a, edges, &files);
    try std.testing.expectEqual(@as(usize, 2), cycles.len);
    for (cycles) |cyc| {
        for (cyc, 0..) |v, i| {
            const next = cyc[(i + 1) % cyc.len];
            const hit = std.mem.indexOfScalar(u32, edges[v].items, next);
            try std.testing.expect(hit != null);
        }
    }
}
