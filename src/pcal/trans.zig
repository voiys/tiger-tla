//! Computes atomic steps and resolves sequence continuations without recursion.
const std = @import("std");
const ast = @import("ast.zig");
const lx = @import("lexer.zig");
const assert = std.debug.assert;
const eq = std.mem.eql;
const Error = lx.Error;

pub const Owner = struct { body: ast.Owner, kind: enum { main, process, procedure } };
pub const procedure_fallthrough = ast.none - 1;

const Labels = std.StringHashMapUnmanaged(ast.Id);

pub const Node = struct { next: ast.Id = ast.none, owner: ast.Id = ast.none };
pub const Graph = struct {
    m: *ast.Algorithm,
    owners: []const Owner,
    nodes: []Node,
    labels: Labels = .empty,
    owner_labels: []Labels,
    ordered: std.ArrayList(ast.Id) = .empty,
    auto_label: usize = 0,

    pub fn entry(g: *const Graph, block: ast.Id, fallback: ast.Id) ast.Id {
        assert(block < g.m.blocks.items.len);
        assert(fallback >= procedure_fallthrough or fallback < g.nodes.len * 2);
        const body = g.m.blocks.items[block].items;
        return if (body.len == 0) fallback else body[0];
    }

    pub fn destination(g: *const Graph, name: []const u8, owner: ast.Id) Error!ast.Id {
        assert(name.len != 0);
        assert(owner < g.owners.len);
        if (eq(u8, name, "Done")) return ast.none;
        return g.owner_labels[owner].get(name) orelse {
            if (g.labels.contains(name)) return error.InvalidControlFlow;
            return error.UnknownLabel;
        };
    }

    fn set_label(g: *Graph, id: ast.Id) Error!void {
        assert(id < g.nodes.len);
        var label = &g.m.statements.items[id].label;
        if (label.name.len == 0) {
            const limit = g.labels.count() + 1;
            var attempts: usize = 0;
            while (attempts <= limit) : (attempts += 1) {
                g.auto_label += 1;
                const candidate = try std.fmt.allocPrint(g.m.a, "Lbl_{d}", .{g.auto_label});
                if (!g.labels.contains(candidate)) {
                    label.name = candidate;
                    try g.labels.put(g.m.a, candidate, id);
                    break;
                }
            }
            assert(label.name.len > 0);
        }
        const owner = g.nodes[id].owner;
        assert(owner < g.owner_labels.len);
        const slot = try g.owner_labels[owner].getOrPut(g.m.a, label.name);
        if (slot.found_existing) return error.DuplicateName;
        slot.value_ptr.* = id;
        try g.ordered.append(g.m.a, id);
    }
};

const Names = std.ArrayList([]const u8);
const Flow = struct { assigned: Names = .empty, must_label: bool = false, boundary: bool = false };
const Sequence = struct {
    block: ast.Id,
    after: ast.Id,
    pos: usize = 0,
    in_with: bool = false,
    flow: Flow = .{},
};
const Child = struct {
    id: ast.Id,
    next_arm: usize = 0,
    before: Flow,
    merged: Flow = .{},
    in_with: bool,
};
const Frame = union(enum) { seq: Sequence, child: Child };

const Lower = struct {
    g: *Graph,
    owner: ast.Id,
    stack: std.ArrayList(Frame) = .empty,
    completed: Flow = .{},

    fn root(l: *Lower) Error!void {
        assert(l.owner < l.g.owners.len);
        assert(l.stack.items.len == 0);
        const owner = l.g.owners[l.owner];
        try l.push(.{
            .block = owner.body.body,
            .after = if (owner.kind == .procedure) procedure_fallthrough else ast.none,
            .flow = .{ .must_label = true },
        });
        while (l.stack.items.len > 0) {
            const f = l.stack.getLast();
            switch (f) {
                .seq => |s| try l.statement(s),
                .child => |c| try l.child(c),
            }
        }
    }

    fn push(l: *Lower, s: Sequence) Error!void {
        assert(s.block < l.g.m.blocks.items.len);
        assert(s.after >= procedure_fallthrough or s.after < l.g.nodes.len * 2);
        try l.stack.append(l.g.m.a, .{ .seq = s });
    }

    fn statement(l: *Lower, f: Sequence) Error!void {
        const body = l.g.m.blocks.items[f.block].items;
        assert(f.pos <= body.len);
        assert(l.stack.getLast() == .seq);
        if (f.pos == body.len) {
            l.completed = f.flow;
            _ = l.stack.pop();
            return;
        }
        const id = body[f.pos];
        const next = if (f.pos + 1 == body.len) f.after else body[f.pos + 1];
        const s = l.g.m.statements.items[id];
        l.g.nodes[id] = .{ .next = next, .owner = l.owner };
        const seq = &l.stack.items[l.stack.items.len - 1].seq;
        seq.pos += 1;
        const label = s.label.name.len != 0 or f.flow.must_label or s.op == .loop or
            (s.op == .assign and try collides(s.op.assign, f.flow.assigned.items));
        if (label) try l.boundary(id, seq);
        switch (s.op) {
            .assign => |xs| for (xs) |x| {
                try add(l.g.m.a, &seq.flow.assigned, x.lhs[0].text);
            },
            .call, .ret, .jump => {
                const returns = s.op == .ret or (s.op == .call and s.op.call.continuation == .ret);
                if (returns and l.g.owners[l.owner].kind != .procedure) {
                    return error.InvalidControlFlow;
                }
                seq.flow.must_label = true;
            },
            .branch, .loop, .with => {
                const frame: Frame = .{ .child = .{
                    .id = id,
                    .before = seq.flow,
                    .in_with = seq.in_with,
                } };
                try l.stack.append(l.g.m.a, frame);
            },
            .invoke, .group => unreachable,
            else => {},
        }
    }

    fn boundary(l: *Lower, id: ast.Id, s: *Sequence) Error!void {
        assert(id < l.g.nodes.len);
        assert(s.pos > 0);
        if (s.in_with) return error.InvalidControlFlow;
        try l.g.set_label(id);
        s.flow = .{ .boundary = true };
    }

    fn child(l: *Lower, c: Child) Error!void {
        assert(c.id < l.g.nodes.len);
        assert(l.stack.items.len >= 2);
        const op = l.g.m.statements.items[c.id].op;
        const next = l.g.nodes[c.id].next;
        const arm = &l.stack.items[l.stack.items.len - 1].child;
        switch (op) {
            .branch => |b| return l.branch(b.items, c, arm, next),
            .loop, .with => {
                if (c.next_arm == 0) {
                    arm.next_arm += 1;
                    return l.push(.{
                        .block = if (op == .loop) op.loop.body else op.with.body,
                        .after = if (op == .loop) c.id else l.g.nodes.len + c.id,
                        .in_with = op == .with,
                        .flow = .{ .assigned = if (c.in_with) c.before.assigned else .empty },
                    });
                }
                _ = l.stack.pop();
                const seq = &l.stack.items[l.stack.items.len - 1].seq;
                if (op == .with) {
                    for (l.completed.assigned.items) |name| {
                        if (!c.in_with and contains(c.before.assigned.items, name)) {
                            if (l.g.m.statements.items[c.id].label.name.len == 0) {
                                try l.boundary(c.id, seq);
                            }
                            break;
                        }
                    }
                    for (l.completed.assigned.items) |name| {
                        try add(l.g.m.a, &seq.flow.assigned, name);
                    }
                    seq.flow.must_label = l.completed.must_label;
                }
            },
            else => unreachable,
        }
    }

    fn branch(l: *Lower, arms: []const ast.Branch, c: Child, f: *Child, next: ast.Id) Error!void {
        assert(arms.len != 0);
        assert(c.next_arm <= arms.len);
        if (c.next_arm > 0) try merge(l.g.m.a, &f.merged, l.completed);
        if (c.next_arm < arms.len) {
            f.next_arm += 1;
            var entered = c.before;
            entered.boundary = false;
            entered.assigned = .empty;
            try entered.assigned.appendSlice(l.g.m.a, c.before.assigned.items);
            return l.push(.{
                .block = arms[c.next_arm].body,
                .after = next,
                .flow = entered,
                .in_with = c.in_with,
            });
        }
        if (arms[0].test_expr.len > 0 and arms[arms.len - 1].test_expr.len > 0) {
            try merge(l.g.m.a, &f.merged, .{ .assigned = c.before.assigned });
        }
        var merged = f.merged;
        merged.must_label = merged.must_label or merged.boundary;
        merged.boundary = merged.boundary or c.before.boundary;
        _ = l.stack.pop();
        l.stack.items[l.stack.items.len - 1].seq.flow = merged;
    }
};

fn contains(names: []const []const u8, key: []const u8) bool {
    assert(key.len != 0);
    assert(names.len <= lx.source_max);
    for (names) |name| if (eq(u8, name, key)) return true;
    return false;
}

fn add(a: lx.Allocator, names: *Names, key: []const u8) Error!void {
    assert(names.items.len <= lx.source_max);
    assert(key.len != 0);
    if (!contains(names.items, key)) try names.append(a, key);
}

fn merge(a: lx.Allocator, into: *Flow, other: Flow) Error!void {
    assert(into.assigned.items.len <= lx.source_max);
    assert(other.assigned.items.len <= lx.source_max);
    for (other.assigned.items) |n| try add(a, &into.assigned, n);
    into.must_label = into.must_label or other.must_label;
    into.boundary = into.boundary or other.boundary;
}

fn collides(xs: []const ast.Assignment, names: []const []const u8) Error!bool {
    assert(xs.len != 0);
    assert(names.len <= lx.source_max);
    for (xs) |x| {
        if (!x.lhs[0].identifier()) return error.InvalidMacroArgument;
        if (contains(names, x.lhs[0].text)) return true;
    }
    return false;
}

fn validate_targets(g: *const Graph) Error!void {
    assert(g.nodes.len == g.m.statements.items.len);
    assert(g.owners.len != 0);
    for (g.nodes, g.m.statements.items) |node, stmt| {
        if (node.owner == ast.none) continue;
        const label = switch (stmt.op) {
            .jump => |name| name,
            .call => |invocation| blk: {
                if (invocation.continuation != .jump) continue;
                break :blk invocation.continuation.jump;
            },
            else => continue,
        };
        _ = try g.destination(label, node.owner);
    }
}

pub fn lower(m: *ast.Algorithm) Error!Graph {
    assert(m.name.len != 0);
    assert(m.main != ast.none or m.processes.items.len != 0);
    var owners: std.ArrayList(Owner) = .empty;
    if (m.main != ast.none) try owners.append(m.a, .{
        .body = .{ .name = "Next", .body = m.main },
        .kind = .main,
    });
    for (m.processes.items) |p| try owners.append(m.a, .{ .body = p, .kind = .process });
    for (m.procedures.items) |p| try owners.append(m.a, .{ .body = p, .kind = .procedure });
    const nodes = try m.a.alloc(Node, m.statements.items.len);
    @memset(nodes, .{});
    const owner_labels = try m.a.alloc(Labels, owners.items.len);
    @memset(owner_labels, .empty);
    var g: Graph = .{
        .m = m,
        .owners = owners.items,
        .nodes = nodes,
        .owner_labels = owner_labels,
    };
    for (m.statements.items, 0..) |s, i| {
        if (s.label.name.len == 0) continue;
        if (eq(u8, s.label.name, "Done") or eq(u8, s.label.name, "Error")) {
            return error.DuplicateName;
        }
        // Expanded copies supersede the inert source AST.
        try g.labels.put(m.a, s.label.name, i);
    }
    for (owners.items, 0..) |_, i| {
        var work: Lower = .{ .g = &g, .owner = i };
        try work.root();
    }
    try validate_targets(&g);
    return g;
}
