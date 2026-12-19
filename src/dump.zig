//! State graph exporter: TLC's `-dump FILE` (every distinct state as text) and `-dump dot FILE`
//! (a Graphviz digraph of the reachable state graph).
//!
//! The graph is a `types.CsrGraph` as the safety search records it; the caller supplies the text
//! of every state (`states_text[i]` for state `i`, e.g. `/\ x = 1\n/\ y = 2`) and the name of every
//! action (`action_names[a]` for `edge_acts[e] == a`). `format_general_states` and
//! `general_action_names` build both from the general tier's stored rows.
//!
//! Nothing here recurses; every loop is bounded by the graph's sizes.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const cbor = @import("cbor.zig");
const community = @import("community.zig");
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const types = @import("types.zig");
const value = @import("value.zig");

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

// ==================================================================== -dumpTrace / -loadTrace

pub const TraceIoError = error{
    OutOfMemory,
    InvalidTrace,
    IoFailed,
};

fn build_ce_value(env: *eval.ModelEnv, loop_to: ?i64, include_vars: bool) value.Error!ValueId {
    assert(env.frozen);
    const p = &env.pool;
    const n = env.var_count();
    const steps = env.ce_acts.items.len;
    assert(env.ce_rows.items.len == steps * n);
    var state_pairs: std.ArrayList(ValueId) = .empty;
    defer state_pairs.deinit(p.gpa);
    try state_pairs.ensureTotalCapacity(p.gpa, steps);
    var var_ids: std.ArrayList(u32) = .empty;
    defer var_ids.deinit(p.gpa);
    for (env.vars.items) |v| try var_ids.append(p.gpa, v);
    for (0..steps) |k| {
        const row = env.ce_rows.items[k * n ..][0..n];
        const srec = if (n > 0) try p.mk_record(var_ids.items, row) else p.empty_tuple;
        const pair = try p.mk_tuple(&.{ try p.mk_int(@intCast(k + 1)), srec });
        state_pairs.appendAssumeCapacity(pair);
    }
    var action_triples: std.ArrayList(ValueId) = .empty;
    defer action_triples.deinit(p.gpa);
    for (1..steps) |k| {
        const aname = action_label(env, env.ce_acts.items[k]);
        const arec = try mk_action_rec(p, aname);
        const triple = try p.mk_tuple(&.{ state_pairs.items[k - 1], arec, state_pairs.items[k] });
        try action_triples.append(p.gpa, triple);
    }
    if (loop_to) |lt| {
        if (steps > 0 and lt >= 1 and lt <= @as(i64, @intCast(steps))) {
            const target: usize = @intCast(lt - 1);
            const arec = try mk_action_rec(p, "BackToState");
            const triple = try p.mk_tuple(&.{
                state_pairs.items[steps - 1],
                arec,
                state_pairs.items[target],
            });
            try action_triples.append(p.gpa, triple);
        }
    }
    const ce_keys = [_]u32{
        p.str_of(try p.mk_str_text("action")),
        p.str_of(try p.mk_str_text("state")),
    };
    const ce_vals = [_]ValueId{
        try p.mk_tuple(action_triples.items),
        try p.mk_tuple(state_pairs.items),
    };
    const ce = try p.mk_record(&ce_keys, &ce_vals);
    if (!include_vars) return ce;
    var vnames: std.ArrayList(ValueId) = .empty;
    defer vnames.deinit(p.gpa);
    for (env.vars.items) |v| try vnames.append(p.gpa, try p.mk_str_text(env.name_text(v)));
    const top_keys = [_]u32{
        p.str_of(try p.mk_str_text("counterexample")),
        p.str_of(try p.mk_str_text("vars")),
    };
    const top_vals = [_]ValueId{ ce, try p.mk_tuple(vnames.items) };
    return p.mk_record(&top_keys, &top_vals);
}

fn mk_action_rec(p: *value.ValuePool, name: []const u8) value.Error!ValueId {
    assert(p.consistent());
    assert(name.len > 0);
    const k = [_]u32{p.str_of(try p.mk_str_text("name"))};
    const v = [_]ValueId{try p.mk_str_text(name)};
    return p.mk_record(&k, &v);
}

fn action_label(env: *const eval.ModelEnv, act: i32) []const u8 {
    assert(env.frozen);
    assert(act >= -1);
    if (act < 0 or @as(usize, @intCast(act)) >= env.actions.items.len) return "Next";
    return env.name_text(env.actions.items[@intCast(act)].name);
}

fn format_trace_dot(
    gpa: std.mem.Allocator,
    env: *eval.ModelEnv,
    loop_to: ?i64,
    out: *std.ArrayList(u8),
) value.Error!void {
    assert(env.frozen);
    const n = env.var_count();
    const steps = env.ce_acts.items.len;
    assert(env.ce_rows.items.len == steps * n);
    try out.appendSlice(gpa, "digraph CounterExample {\nnode [shape=box];\n");
    var vbuf: std.ArrayList(u8) = .empty;
    defer vbuf.deinit(gpa);
    for (0..steps) |k| {
        try out.print(gpa, "s{d} [label=\"", .{k + 1});
        const row = env.ce_rows.items[k * n ..][0..n];
        for (env.vars.items, 0..) |v, vi| {
            if (vi > 0) try out.appendSlice(gpa, "\\n");
            vbuf.clearRetainingCapacity();
            try env.pool.format_value(row[vi], &vbuf);
            try out.print(gpa, "{s} = ", .{env.name_text(v)});
            try append_dot_escaped(gpa, out, vbuf.items);
        }
        try out.appendSlice(gpa, "\"];\n");
    }
    for (1..steps) |k| {
        const aname = action_label(env, env.ce_acts.items[k]);
        try out.print(gpa, "s{d} -> s{d} [label=\"", .{ k, k + 1 });
        try append_dot_escaped(gpa, out, aname);
        try out.appendSlice(gpa, "\"];\n");
    }
    if (loop_to) |lt| {
        if (steps > 0 and lt >= 1 and lt <= @as(i64, @intCast(steps))) {
            try out.print(gpa, "s{d} -> s{d} [label=\"BackToState\"];\n", .{ steps, lt });
        }
    }
    try out.appendSlice(gpa, "}\n");
}

fn append_dot_escaped(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    text: []const u8,
) error{OutOfMemory}!void {
    assert(text.len <= std.math.maxInt(u32));
    assert(out.items.len <= std.math.maxInt(u32));
    for (text) |c| switch (c) {
        '"', '\\' => {
            try out.append(gpa, '\\');
            try out.append(gpa, c);
        },
        '\n' => try out.appendSlice(gpa, "\\n"),
        '\r' => {},
        else => try out.append(gpa, c),
    };
}

fn module_stem(path: []const u8) []const u8 {
    assert(path.len > 0);
    const base = std.fs.path.basename(path);
    const stem = if (std.mem.endsWith(u8, base, ".tla")) base[0 .. base.len - 4] else base;
    assert(stem.len <= base.len);
    return if (stem.len > 0) stem else "CounterExample";
}

fn format_trace_tla(
    gpa: std.mem.Allocator,
    env: *eval.ModelEnv,
    loop_to: ?i64,
    path: []const u8,
    out: *std.ArrayList(u8),
) value.Error!void {
    assert(env.frozen);
    assert(path.len > 0);
    const ce = try build_ce_value(env, loop_to, false);
    const stem = module_stem(path);
    try out.print(
        gpa,
        "---- MODULE {s} ----\nLOCAL INSTANCE TLC\n\nCounterExample ==\n\t",
        .{stem},
    );
    try env.pool.format_value(ce, out);
    try out.appendSlice(gpa, "\n\n====\n");
}

fn format_trace_tlcaction(
    gpa: std.mem.Allocator,
    env: *eval.ModelEnv,
    path: []const u8,
    out: *std.ArrayList(u8),
) error{OutOfMemory}!void {
    assert(env.frozen);
    assert(path.len > 0);
    const steps = env.ce_acts.items.len;
    const stem = module_stem(path);
    const root_name = env.mod_name(env.root_module);
    const act_count = if (steps > 0) steps - 1 else 0;
    try out.print(
        gpa,
        "---- MODULE {s} ----\nEXTENDS {s}\n\n_length == {d}\n\n_next(_idx) ==\n",
        .{ stem, root_name, act_count },
    );
    if (act_count == 0) {
        try out.appendSlice(gpa, "    FALSE\n");
    } else {
        for (1..steps) |k| {
            const act = env.ce_acts.items[k];
            const aname = action_label(env, act);
            try out.print(gpa, "    \\/ {d} = _idx /\\ {s}\n", .{ k, aname });
        }
    }
    try out.appendSlice(
        gpa,
        "\n_actionConstraint ==\n    _next(LET T == INSTANCE TLC IN T!TLCGet(\"level\"))\n\n====\n",
    );
}

fn write_bytes_path(io: std.Io, path: []const u8, bytes: []const u8) TraceIoError!void {
    assert(path.len > 0);
    assert(bytes.len <= std.math.maxInt(u32));
    if (comptime builtin.os.tag == .freestanding) return error.IoFailed;
    const base = std.fs.path.basename(path);
    if (base.len == 0) return error.IoFailed;
    const dir_path = std.fs.path.dirname(path) orelse ".";
    var dir = (if (std.fs.path.isAbsolute(dir_path))
        std.Io.Dir.openDirAbsolute(io, dir_path, .{})
    else
        std.Io.Dir.cwd().openDir(io, dir_path, .{})) catch return error.IoFailed;
    defer dir.close(io);
    var file = dir.createFile(io, base, .{ .truncate = true }) catch return error.IoFailed;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var w = file.writer(io, &buf);
    w.interface.writeAll(bytes) catch return error.IoFailed;
    w.interface.flush() catch return error.IoFailed;
}

/// Writes the captured counterexample trace in `spec.format` to `spec.path`.
pub fn write_trace_dump(
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    loop_to: ?i64,
    spec: types.DumpTraceSpec,
) TraceIoError!void {
    assert(env.frozen);
    assert(spec.path.len > 0);
    if (env.ce_acts.items.len == 0) return;
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    switch (spec.format) {
        .json, .tlc => {
            const top = build_ce_value(env, loop_to, true) catch |e| {
                return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
            };
            const jv = stdlib.to_json(&env.pool, top, .to_json) catch |e| {
                return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
            };
            try bytes.appendSlice(gpa, env.pool.text_of(jv));
            try bytes.append(gpa, '\n');
        },
        .cbor => {
            const top = build_ce_value(env, loop_to, true) catch |e| {
                return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
            };
            cbor.encode_bytes(&env.pool, top, "CBORSerialize", &bytes) catch |e| {
                return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
            };
        },
        .tla => format_trace_tla(gpa, env, loop_to, spec.path, &bytes) catch |e| {
            return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
        },
        .dot => format_trace_dot(gpa, env, loop_to, &bytes) catch |e| {
            return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
        },
        .tlcaction => try format_trace_tlcaction(gpa, env, spec.path, &bytes),
    }
    try write_bytes_path(io, spec.path, bytes.items);
}

fn read_bytes_path(io: std.Io, gpa: std.mem.Allocator, path: []const u8) TraceIoError![]u8 {
    assert(path.len > 0);
    assert(path.len <= std.math.maxInt(u32));
    if (comptime builtin.os.tag == .freestanding) return error.IoFailed;
    const base = std.fs.path.basename(path);
    if (base.len == 0) return error.IoFailed;
    const dir_path = std.fs.path.dirname(path) orelse ".";
    var dir = (if (std.fs.path.isAbsolute(dir_path))
        std.Io.Dir.openDirAbsolute(io, dir_path, .{})
    else
        std.Io.Dir.cwd().openDir(io, dir_path, .{})) catch return error.IoFailed;
    defer dir.close(io);
    return dir.readFileAlloc(io, base, gpa, .limited(16 * 1024 * 1024)) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.IoFailed,
    };
}

fn record_field(p: *value.ValuePool, rec: ValueId, name: []const u8) ?ValueId {
    assert(p.consistent());
    assert(name.len > 0);
    const e = p.get(rec);
    if (e.tag != .record) return null;
    const sid = p.strings.lookup(name) orelse return null;
    for (0..e.n) |k| {
        if (p.kid(rec, @intCast(k)) == sid) return p.kid(rec, e.n + @as(u32, @intCast(k)));
    }
    return null;
}

/// Loads a JSON/TLC trace file into `env.loaded_trace_rows` / `env.loaded_trace_len`.
pub fn load_trace_file(
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    format: types.LoadTraceFormat,
    path: []const u8,
) TraceIoError!void {
    _ = format;
    assert(env.frozen);
    assert(path.len > 0);
    const bytes = try read_bytes_path(io, gpa, path);
    defer gpa.free(bytes);
    const root = community.json_parse(&env.pool, bytes) catch |e| {
        return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
    };
    const ce = record_field(&env.pool, root, "counterexample") orelse root;
    const states_v = record_field(&env.pool, ce, "state") orelse return error.InvalidTrace;
    if (env.pool.tag(states_v) != .tuple) return error.InvalidTrace;
    const count = env.pool.fcn_len(states_v);
    if (count == 0) return error.InvalidTrace;
    const n = env.var_count();
    env.loaded_trace_rows.clearRetainingCapacity();
    try env.loaded_trace_rows.ensureTotalCapacity(gpa, @as(usize, count) * n);
    for (0..count) |k| {
        const entry = env.pool.kid(states_v, @intCast(k));
        const srec = if (env.pool.tag(entry) == .tuple and env.pool.fcn_len(entry) >= 2)
            env.pool.kid(entry, 1)
        else
            entry;
        for (env.vars.items) |vid| {
            const vname = env.name_text(vid);
            const val = record_field(&env.pool, srec, vname) orelse return error.InvalidTrace;
            const pv = env.pool.promote(val) catch |e| {
                return if (e == error.OutOfMemory) error.OutOfMemory else error.InvalidTrace;
            };
            env.loaded_trace_rows.appendAssumeCapacity(pv);
        }
    }
    env.loaded_trace_len = count;
    assert(env.loaded_trace_rows.items.len == @as(usize, count) * n);
}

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
