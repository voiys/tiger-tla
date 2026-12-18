//! ADR-015 ITF JSON detection and iterative ITF -> NDJSON decoder for `itf.zig`.
const std = @import("std");
const assert = std.debug.assert;
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");

const Allocator = std.mem.Allocator;
const JsonDoc = json_doc.JsonDoc;

pub const json_depth_max: u32 = 128;
pub const json_nodes_max: u32 = 1 << 22;
pub const eval_steps_max: u32 = 1 << 20;

comptime {
    assert(json_depth_max >= 64);
    assert(json_nodes_max > 1024);
}

pub const NdjsonStyle = enum(u8) {
    trace,
    conform,
};

pub const DecodeError = error{
    OutOfMemory,
    InvalidJson,
    InvalidItf,
    InvalidBigInt,
    DepthExceeded,
    EvalFailed,
};

/// Parses `src` as one JSON value into `doc`. ITF policy: no line tracking, floats stay inexact
/// numbers, an integer beyond i64 is `InvalidBigInt`, and nesting beyond the limit is
/// `DepthExceeded`; every other syntax error is `InvalidJson`.
fn parse_json_doc(gpa: Allocator, src: []const u8, doc: *JsonDoc) DecodeError!u32 {
    assert(doc.nodes.items.len == 0);
    assert(json_depth_max >= 64);
    const opts: json_parse.ParseOpts = .{
        .float_ints = .never,
        .int_overflow = .fail,
        .start_line = 0,
        .max_depth = json_depth_max,
        .max_nodes = json_nodes_max,
    };
    var f: json_parse.Failure = .{};
    return json_parse.parse(gpa, doc, src, opts, &f) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidJson => switch (f.kind) {
            .depth => error.DepthExceeded,
            .int_overflow => error.InvalidBigInt,
            else => error.InvalidJson,
        },
    };
}

/// Fast check for `--trace-format auto`: true when `src` looks like an ADR-015 ITF JSON document.
pub fn is_itf_json(src: []const u8) bool {
    assert(src.len <= 1 << 28);
    const p = std.mem.indexOfNone(u8, src, " \t\r\n") orelse return false;
    if (src[p] != '{') return false;
    const has_states = std.mem.indexOf(u8, src, "\"states\"") != null;
    if (!has_states) return false;
    const has_itf = std.mem.indexOf(u8, src, "\"#meta\"") != null or
        std.mem.indexOf(u8, src, "\"vars\"") != null;
    assert(!has_itf or has_states);
    return has_itf;
}

const EmitFrame = union(enum) {
    node: u32,
    text: []const u8,
    str_lit: []const u8,
};

/// Converts an ADR-015 ITF JSON trace into NDJSON lines ready for `ttla --trace` (`.trace`)
/// or `ttla conform` (`.conform`), without recursion.
pub fn decode_to_ndjson(
    gpa: Allocator,
    itf_src: []const u8,
    style: NdjsonStyle,
) DecodeError![]u8 {
    assert(itf_src.len <= 1 << 28);
    var doc: JsonDoc = .{ .src = itf_src };
    defer doc.deinit(gpa);
    const root_id = try parse_json_doc(gpa, itf_src, &doc);
    if (doc.node(root_id).kind != .obj) return error.InvalidItf;
    const states_id = doc.get(root_id, "states") orelse return error.InvalidItf;
    if (doc.node(states_id).kind != .arr) return error.InvalidItf;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var stack: std.ArrayList(EmitFrame) = .empty;
    defer stack.deinit(gpa);

    for (doc.items(states_id)) |sid| {
        if (doc.node(sid).kind != .obj) return error.InvalidItf;
        try emit_state_ndjson(gpa, &doc, sid, style, &out, &stack);
        try out.append(gpa, '\n');
    }
    assert(stack.items.len == 0);
    return out.toOwnedSlice(gpa);
}

fn emit_state_ndjson(
    gpa: Allocator,
    doc: *const JsonDoc,
    sid: u32,
    style: NdjsonStyle,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(EmitFrame),
) DecodeError!void {
    assert(doc.node(sid).kind == .obj);
    assert(stack.items.len == 0);
    var action: ?[]const u8 = null;
    if (doc.get(sid, "#meta")) |sm_id| {
        if (doc.node(sm_id).kind == .obj) {
            if (doc.get(sm_id, "action")) |act_id| {
                if (doc.node(act_id).kind == .str) action = doc.str(act_id);
            }
        }
    }
    const use_envelope = action != null and !std.mem.eql(u8, action.?, "Init");
    if (use_envelope) {
        try out.appendSlice(gpa, "{\"action\":");
        try json_doc.append_json_string(gpa, out, action.?);
        try out.appendSlice(gpa, ",\"state\":");
    }
    try out.append(gpa, '{');
    var first = true;
    const count = doc.entry_count(sid);
    var k: u32 = 0;
    while (k < count) : (k += 1) {
        const key = doc.entry_key(sid, k);
        if (std.mem.eql(u8, key, "#meta")) continue;
        if (!first) try out.append(gpa, ',');
        first = false;
        try json_doc.append_json_string(gpa, out, key);
        try out.append(gpa, ':');
        try emit_itf_node_as_ndjson(gpa, doc, doc.entry_val(sid, k), style, out, stack);
    }
    try out.append(gpa, '}');
    if (use_envelope) try out.append(gpa, '}');
}

fn emit_itf_node_as_ndjson(
    gpa: Allocator,
    doc: *const JsonDoc,
    root: u32,
    style: NdjsonStyle,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(EmitFrame),
) DecodeError!void {
    assert(root < doc.nodes.items.len);
    assert(stack.items.len == 0);
    try stack.append(gpa, .{ .node = root });
    var steps: u32 = 0;
    while (stack.items.len > 0) : (steps += 1) {
        assert(steps < eval_steps_max);
        const frame = stack.pop().?;
        switch (frame) {
            .text => |t| try out.appendSlice(gpa, t),
            .str_lit => |s| try json_doc.append_json_string(gpa, out, s),
            .node => |j| try emit_one_ndjson_node(gpa, doc, j, style, out, stack),
        }
    }
}

fn emit_one_ndjson_node(
    gpa: Allocator,
    doc: *const JsonDoc,
    j: u32,
    style: NdjsonStyle,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(EmitFrame),
) DecodeError!void {
    const n = doc.node(j);
    assert(j < doc.nodes.items.len);
    assert(stack.items.len <= json_nodes_max);
    switch (n.kind) {
        .bool => try out.appendSlice(gpa, if (n.int != 0) "true" else "false"),
        .int => {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{n.int}) catch unreachable;
            try out.appendSlice(gpa, s);
        },
        .str => try json_doc.append_json_string(gpa, out, doc.str(j)),
        .null, .num => return error.InvalidItf,
        .arr => try push_arr_ndjson(gpa, doc.items(j), "[", "]", stack),
        .obj => try emit_obj_ndjson(gpa, doc, j, style, out, stack),
    }
}

fn push_arr_ndjson(
    gpa: Allocator,
    kids: []const u32,
    open: []const u8,
    close: []const u8,
    stack: *std.ArrayList(EmitFrame),
) Allocator.Error!void {
    assert(open.len > 0);
    assert(close.len > 0);
    assert(kids.len <= json_nodes_max);
    try stack.append(gpa, .{ .text = close });
    var i: usize = kids.len;
    while (i > 0) {
        i -= 1;
        try stack.append(gpa, .{ .node = kids[i] });
        if (i > 0) try stack.append(gpa, .{ .text = "," });
    }
    try stack.append(gpa, .{ .text = open });
}

fn emit_obj_ndjson(
    gpa: Allocator,
    doc: *const JsonDoc,
    j: u32,
    style: NdjsonStyle,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(EmitFrame),
) DecodeError!void {
    const count = doc.entry_count(j);
    assert(doc.node(j).kind == .obj);
    assert(j < doc.nodes.items.len);
    if (count == 1) {
        const key = doc.entry_key(j, 0);
        const val = doc.entry_val(j, 0);
        if (std.mem.eql(u8, key, "#bigint")) {
            if (doc.node(val).kind != .str) return error.InvalidBigInt;
            const iv = std.fmt.parseInt(i64, doc.str(val), 10) catch return error.InvalidBigInt;
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{iv}) catch unreachable;
            try out.appendSlice(gpa, s);
            return;
        }
        if (std.mem.eql(u8, key, "#set")) {
            if (doc.node(val).kind != .arr) return error.InvalidItf;
            const open: []const u8 = if (style == .trace) "{\"$set\":[" else "[";
            const close: []const u8 = if (style == .trace) "]}" else "]";
            try push_arr_ndjson(gpa, doc.items(val), open, close, stack);
            return;
        }
        if (std.mem.eql(u8, key, "#tup")) {
            if (doc.node(val).kind != .arr) return error.InvalidItf;
            try push_arr_ndjson(gpa, doc.items(val), "[", "]", stack);
            return;
        }
        if (std.mem.eql(u8, key, "#map")) {
            if (doc.node(val).kind != .arr) return error.InvalidItf;
            return push_map_ndjson(gpa, doc, val, style, stack);
        }
        if (std.mem.eql(u8, key, "#unserializable")) {
            if (doc.node(val).kind != .str) return error.InvalidItf;
            try json_doc.append_json_string(gpa, out, doc.str(val));
            return;
        }
    }
    try stack.append(gpa, .{ .text = "}" });
    var k: u32 = count;
    while (k > 0) {
        k -= 1;
        try stack.append(gpa, .{ .node = doc.entry_val(j, k) });
        try stack.append(gpa, .{ .text = ":" });
        try stack.append(gpa, .{ .str_lit = doc.entry_key(j, k) });
        if (k > 0) try stack.append(gpa, .{ .text = "," });
    }
    try stack.append(gpa, .{ .text = "{" });
}

fn push_map_ndjson(
    gpa: Allocator,
    doc: *const JsonDoc,
    arr_id: u32,
    style: NdjsonStyle,
    stack: *std.ArrayList(EmitFrame),
) DecodeError!void {
    assert(doc.node(arr_id).kind == .arr);
    assert(arr_id < doc.nodes.items.len);
    const pairs = doc.items(arr_id);
    if (style == .conform) {
        try stack.append(gpa, .{ .text = "}" });
        var i: usize = pairs.len;
        while (i > 0) {
            i -= 1;
            const pnode = doc.node(pairs[i]);
            if (pnode.kind != .arr) return error.InvalidItf;
            const kv = doc.items(pairs[i]);
            if (kv.len != 2) return error.InvalidItf;
            const key_txt = try map_key_as_text(doc, kv[0]);
            try stack.append(gpa, .{ .node = kv[1] });
            try stack.append(gpa, .{ .text = ":" });
            try stack.append(gpa, .{ .str_lit = key_txt });
            if (i > 0) try stack.append(gpa, .{ .text = "," });
        }
        try stack.append(gpa, .{ .text = "{" });
        return;
    }
    try stack.append(gpa, .{ .text = "]}" });
    var i: usize = pairs.len;
    while (i > 0) {
        i -= 1;
        if (doc.node(pairs[i]).kind != .arr) return error.InvalidItf;
        const kv = doc.items(pairs[i]);
        if (kv.len != 2) return error.InvalidItf;
        try stack.append(gpa, .{ .text = "]" });
        try stack.append(gpa, .{ .node = kv[1] });
        try stack.append(gpa, .{ .text = "," });
        try stack.append(gpa, .{ .node = kv[0] });
        try stack.append(gpa, .{ .text = "[" });
        if (i > 0) try stack.append(gpa, .{ .text = "," });
    }
    try stack.append(gpa, .{ .text = "{\"$fcn\":[" });
}

fn map_key_as_text(doc: *const JsonDoc, key_id: u32) DecodeError![]const u8 {
    const n = doc.node(key_id);
    assert(key_id < doc.nodes.items.len);
    assert(doc.nodes.items.len <= json_nodes_max);
    if (n.kind == .str) return doc.str(key_id);
    if (n.kind == .int) return doc.src[n.start..n.end];
    if (n.kind == .obj and n.b == 1 and std.mem.eql(u8, doc.entry_key(key_id, 0), "#bigint")) {
        const val = doc.entry_val(key_id, 0);
        if (doc.node(val).kind == .str) return doc.str(val);
    }
    return error.InvalidItf;
}
