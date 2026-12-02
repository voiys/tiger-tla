//! State graph exporter: TLC's `-dump FILE` (every distinct state as text) and `-dump dot FILE`
//! (a Graphviz digraph of the reachable state graph).
//!
//! The graph is a `types.CsrGraph` as the safety search records it; the caller supplies the text
//! of every state (`states_text[i]` for state `i`, e.g. `/\ x = 1\n/\ y = 2`) and the name of every
//! action (`action_names[a]` for `edge_acts[e] == a`). `format_general_states` and
//! `general_action_names` build both from the general tier's stored rows.
//!
//! Nothing here recurses; every loop is bounded by the graph's sizes.
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");

const Writer = std.Io.Writer;
const ValueId = value.ValueId;

pub const DumpFormat = enum(u8) {
    /// TLC's `-dump FILE`: `State 1:\n<state>\n\nState 2:\n...`
    tlc_text,
    /// TLC's `-dump dot FILE`: a Graphviz digraph
    dot,
};

pub const DumpError = Writer.Error;

/// Writes the graph in `format`. `states_text.len` must equal `graph.state_count`.
pub fn write_graph(
    w: *Writer,
    format: DumpFormat,
    graph: *const types.CsrGraph,
    states_text: []const []const u8,
    action_names: []const []const u8,
) DumpError!void {
    graph.validate();
    assert(states_text.len == graph.state_count);
    assert(graph.init_indices.len <= graph.state_count);
    switch (format) {
        .tlc_text => try write_tlc_text(w, graph, states_text),
        .dot => try write_dot(w, graph, states_text, action_names),
    }
}

/// `write_graph` into the file `sub_path` of `dir` (created or truncated).
pub fn write_to_file(
    io: std.Io,
    dir: std.Io.Dir,
    sub_path: []const u8,
    format: DumpFormat,
    graph: *const types.CsrGraph,
    states_text: []const []const u8,
    action_names: []const []const u8,
) !void {
    assert(sub_path.len > 0);
    assert(states_text.len == graph.state_count);
    const file = try dir.createFile(io, sub_path, .{});
    defer file.close(io);
    var buf: [8192]u8 = undefined;
    var fw = file.writer(io, &buf);
    try write_graph(&fw.interface, format, graph, states_text, action_names);
    try fw.interface.flush();
}

fn write_tlc_text(
    w: *Writer,
    graph: *const types.CsrGraph,
    states_text: []const []const u8,
) DumpError!void {
    assert(states_text.len == graph.state_count);
    assert(graph.offsets.len == 0 or graph.offsets.len == states_text.len + 1);
    for (states_text, 0..) |text, i| {
        try w.print("State {d}:\n", .{i + 1});
        const body = std.mem.trimEnd(u8, text, "\n");
        try w.writeAll(body);
        try w.writeAll("\n\n");
    }
}

fn is_initial(graph: *const types.CsrGraph, id: u32) bool {
    assert(id < graph.state_count);
    assert(graph.init_indices.len <= graph.state_count);
    for (graph.init_indices) |k| {
        if (k == id) return true;
    }
    return false;
}

fn write_dot(
    w: *Writer,
    graph: *const types.CsrGraph,
    states_text: []const []const u8,
    action_names: []const []const u8,
) DumpError!void {
    assert(states_text.len == graph.state_count);
    assert(action_names.len <= std.math.maxInt(i32));
    try w.writeAll("digraph StateGraph {\nnodesep=0.35;\nnode [shape=box];\n");
    var id: u32 = 0;
    while (id < graph.state_count) : (id += 1) {
        try w.print("s{d} [label=\"", .{id});
        try write_dot_escaped(w, std.mem.trimEnd(u8, states_text[id], "\n"));
        if (is_initial(graph, id)) {
            try w.writeAll("\",style=filled,fillcolor=\"lightgrey\"];\n");
        } else {
            try w.writeAll("\"];\n");
        }
    }
    id = 0;
    while (id < graph.state_count) : (id += 1) {
        var e = graph.offsets[id];
        while (e < graph.offsets[id + 1]) : (e += 1) {
            try write_dot_edge(w, id, graph.edges[e], graph.edge_acts[e], action_names);
        }
    }
    try w.writeAll("}\n");
}

fn write_dot_edge(
    w: *Writer,
    from: u32,
    to: u32,
    act: i32,
    action_names: []const []const u8,
) DumpError!void {
    assert(from != std.math.maxInt(u32));
    assert(to != std.math.maxInt(u32));
    try w.print("s{d} -> s{d}", .{ from, to });
    if (act >= 0 and @as(usize, @intCast(act)) < action_names.len) {
        try w.writeAll(" [label=\"");
        try write_dot_escaped(w, action_names[@intCast(act)]);
        try w.writeAll("\"]");
    }
    try w.writeAll(";\n");
}

/// A DOT double-quoted string body: `"` and `\` escaped, a newline as DOT's `\n`, CR dropped.
pub fn write_dot_escaped(w: *Writer, text: []const u8) DumpError!void {
    assert(text.len < std.math.maxInt(u32));
    var written: usize = 0;
    for (text) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => {},
            else => try w.writeByte(c),
        }
        written += 1;
    }
    assert(written == text.len);
}

// ==================================================================== general tier helpers

/// The text of every stored state (`var_count` permanent values per state in `rows`), as TLC
/// prints a state: `/\ x = 1` lines (a single variable without the conjunction). The caller
/// frees the result with `free_texts`.
pub fn format_general_states(
    gpa: std.mem.Allocator,
    env: *eval.ModelEnv,
    rows: []const ValueId,
) error{OutOfMemory}![][]u8 {
    const n = env.var_count();
    assert(n == 0 or rows.len % n == 0);
    const count: usize = if (n == 0) 0 else rows.len / n;
    const out = try gpa.alloc([]u8, count);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |t| gpa.free(t);
        gpa.free(out);
    }
    while (done < count) : (done += 1) {
        out[done] = try format_state(gpa, env, rows[done * n .. (done + 1) * n]);
    }
    assert(done == count);
    return out;
}

/// `count` empty state texts (for a zero-variable spec with reachable states).
pub fn empty_states(gpa: std.mem.Allocator, count: u32) error{OutOfMemory}![][]u8 {
    assert(count < std.math.maxInt(u32));
    const out = try gpa.alloc([]u8, count);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |t| gpa.free(t);
        gpa.free(out);
    }
    while (done < count) : (done += 1) out[done] = try gpa.alloc(u8, 0);
    assert(done == count);
    return out;
}

/// One state as TLC prints it (no trailing newline).
pub fn format_state(
    gpa: std.mem.Allocator,
    env: *eval.ModelEnv,
    row: []const ValueId,
) error{OutOfMemory}![]u8 {
    assert(row.len == env.var_count());
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (env.vars.items, 0..) |v, k| {
        if (k > 0) try out.append(gpa, '\n');
        if (row.len > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(v)});
        env.pool.format_value(row[k], &out) catch return error.OutOfMemory;
    }
    assert(out.items.len >= row.len);
    return out.toOwnedSlice(gpa);
}

/// The name of every action of the next-state relation (with its parameters), by action index.
/// The caller frees the result with `free_texts`.
pub fn general_action_names(
    gpa: std.mem.Allocator,
    env: *const eval.ModelEnv,
) error{OutOfMemory}![][]u8 {
    const count = env.actions.items.len;
    assert(count <= std.math.maxInt(i32));
    const out = try gpa.alloc([]u8, count);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |t| gpa.free(t);
        gpa.free(out);
    }
    while (done < count) : (done += 1) {
        const a = env.actions.items[done];
        out[done] = try std.mem.concat(gpa, u8, &.{ env.name_text(a.name), env.action_params(a) });
    }
    assert(done == count);
    return out;
}

/// Frees what `format_general_states` or `general_action_names` returned.
pub fn free_texts(gpa: std.mem.Allocator, texts: [][]u8) void {
    assert(texts.len < std.math.maxInt(u32));
    var freed: usize = 0;
    for (texts) |t| {
        gpa.free(t);
        freed += 1;
    }
    assert(freed == texts.len);
    gpa.free(texts);
}

// ==================================================================== tests

const testing = std.testing;

/// A graph owned by the test: 3 states, init {0}, edges 0->1 (A), 1->2 (B), 2->0 (A), 2->2 (B).
fn cycle_graph(gpa: std.mem.Allocator) !types.CsrGraph {
    comptime assert(cycle_states.len == 3);
    comptime assert(cycle_actions.len == 2);
    const init_indices = try gpa.dupe(u32, &.{0});
    errdefer gpa.free(init_indices);
    const offsets = try gpa.dupe(u32, &.{ 0, 1, 2, 4 });
    errdefer gpa.free(offsets);
    const edges = try gpa.dupe(u32, &.{ 1, 2, 0, 2 });
    errdefer gpa.free(edges);
    const edge_acts = try gpa.dupe(i32, &.{ 0, 1, 0, 1 });
    errdefer gpa.free(edge_acts);
    const parent = try gpa.dupe(u32, &.{ std.math.maxInt(u32), 0, 1 });
    errdefer gpa.free(parent);
    const level = try gpa.dupe(u32, &.{ 1, 2, 3 });
    errdefer gpa.free(level);
    const in_act = try gpa.dupe(i32, &.{ -1, 0, 1 });
    const g: types.CsrGraph = .{
        .state_count = 3,
        .init_indices = init_indices,
        .offsets = offsets,
        .edges = edges,
        .edge_acts = edge_acts,
        .parent = parent,
        .level = level,
        .in_act = in_act,
    };
    g.validate();
    return g;
}

const cycle_states = [_][]const u8{ "/\\ x = 0\n/\\ y = \"a\"", "/\\ x = 1\n/\\ y = \"b\"\n", "x" };
const cycle_actions = [_][]const u8{ "A", "B(1)" };

test "dump: TLC text format lists every state with a blank line after it" {
    var g = try cycle_graph(testing.allocator);
    defer g.deinit(testing.allocator);
    var aw: Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try write_graph(&aw.writer, .tlc_text, &g, &cycle_states, &cycle_actions);
    try testing.expectEqualStrings(
        "State 1:\n/\\ x = 0\n/\\ y = \"a\"\n\n" ++
            "State 2:\n/\\ x = 1\n/\\ y = \"b\"\n\n" ++
            "State 3:\nx\n\n",
        aw.written(),
    );
}

test "dump: DOT escapes quotes, backslashes and newlines; marks inits; labels edges" {
    var g = try cycle_graph(testing.allocator);
    defer g.deinit(testing.allocator);
    var aw: Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try write_graph(&aw.writer, .dot, &g, &cycle_states, &cycle_actions);
    try testing.expectEqualStrings(
        "digraph StateGraph {\nnodesep=0.35;\nnode [shape=box];\n" ++
            "s0 [label=\"/\\\\ x = 0\\n/\\\\ y = \\\"a\\\"\",style=filled," ++
            "fillcolor=\"lightgrey\"];\n" ++
            "s1 [label=\"/\\\\ x = 1\\n/\\\\ y = \\\"b\\\"\"];\n" ++
            "s2 [label=\"x\"];\n" ++
            "s0 -> s1 [label=\"A\"];\n" ++
            "s1 -> s2 [label=\"B(1)\"];\n" ++
            "s2 -> s0 [label=\"A\"];\n" ++
            "s2 -> s2 [label=\"B(1)\"];\n" ++
            "}\n",
        aw.written(),
    );
}

test "dump: empty graph writes an empty text dump and an empty digraph" {
    var g = types.CsrGraph.init_empty();
    defer g.deinit(testing.allocator);
    var aw: Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try write_graph(&aw.writer, .tlc_text, &g, &.{}, &.{});
    try testing.expectEqualStrings("", aw.written());
    try write_graph(&aw.writer, .dot, &g, &.{}, &.{});
    try testing.expectEqualStrings(
        "digraph StateGraph {\nnodesep=0.35;\nnode [shape=box];\n}\n",
        aw.written(),
    );
}

test "dump: an edge whose action is unknown has no label; CR is dropped" {
    var aw: Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try write_dot_edge(&aw.writer, 4, 5, -1, &cycle_actions);
    try write_dot_edge(&aw.writer, 4, 5, 7, &cycle_actions);
    try write_dot_escaped(&aw.writer, "a\r\nb");
    try testing.expectEqualStrings("s4 -> s5;\ns4 -> s5;\na\\nb", aw.written());
}

test "dump: write_to_file writes the same bytes as write_graph" {
    var g = try cycle_graph(testing.allocator);
    defer g.deinit(testing.allocator);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try write_to_file(testing.io, tmp.dir, "graph.dot", .dot, &g, &cycle_states, &cycle_actions);
    const got = try tmp.dir.readFileAlloc(
        testing.io,
        "graph.dot",
        testing.allocator,
        .limited(1 << 16),
    );
    defer testing.allocator.free(got);
    var aw: Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try write_graph(&aw.writer, .dot, &g, &cycle_states, &cycle_actions);
    try testing.expectEqualStrings(aw.written(), got);
}

test "dump: general tier helpers turn a BFS graph and its rows into a dump" {
    const general_bfs = @import("general_bfs.zig");
    const TestModel = @import("simulate.zig").TestModel;
    const tla =
        \\---- MODULE Two ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x = 0 /\ s = "a"
        \\Go(d) == x' = (x + d) % 2 /\ s' = s
        \\Next == Go(1)
        \\====
    ;
    const gpa = testing.allocator;
    const m = try TestModel.create(gpa, tla, "INIT Init\nNEXT Next\n");
    defer m.destroy(gpa);
    var graph = types.CsrGraph.init_empty();
    defer graph.deinit(gpa);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var r = try general_bfs.run_general_bfs_with_rows(gpa, &m.env, .{}, &graph, &rows);
    defer r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    const texts = try format_general_states(gpa, &m.env, rows.items);
    defer free_texts(gpa, texts);
    const names = try general_action_names(gpa, &m.env);
    defer free_texts(gpa, names);
    try testing.expectEqual(@as(usize, 2), texts.len);
    try testing.expectEqualStrings("/\\ s = \"a\"\n/\\ x = 0", texts[0]);
    var aw: Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_graph(&aw.writer, .dot, &graph, texts, names);
    try testing.expectEqualStrings(
        "digraph StateGraph {\nnodesep=0.35;\nnode [shape=box];\n" ++
            "s0 [label=\"/\\\\ s = \\\"a\\\"\\n/\\\\ x = 0\",style=filled," ++
            "fillcolor=\"lightgrey\"];\n" ++
            "s1 [label=\"/\\\\ s = \\\"a\\\"\\n/\\\\ x = 1\"];\n" ++
            "s0 -> s1 [label=\"Go(1)\"];\n" ++
            "s1 -> s0 [label=\"Go(1)\"];\n}\n",
        aw.written(),
    );
}
