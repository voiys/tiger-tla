//! NDJSON field projection, change-site filtering, and counterexample-to-NDJSON encoding
//! for observability sufficiency analysis (`src/trace_observe.zig`).

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const json_doc = @import("json_doc.zig");
const json_parse = @import("json_parse.zig");
const trace_ingest = @import("trace_ingest.zig");
const trace_parse = @import("trace_parse.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const JsonDoc = json_doc.JsonDoc;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;

pub const ProjectError = error{
    OutOfMemory,
    InvalidNdjson,
};

fn contains_name(names: []const []const u8, target: []const u8) bool {
    assert(target.len <= std.math.maxInt(u32));
    assert(names.len <= 1024);
    for (names) |nm| {
        if (std.mem.eql(u8, nm, target)) return true;
    }
    return false;
}

fn for_each_ndjson_obj(
    gpa: Allocator,
    src: []const u8,
    ctx: anytype,
    comptime on_obj: fn (@TypeOf(ctx), *const JsonDoc, u32, []const u8) ProjectError!void,
) ProjectError!void {
    assert(src.len <= 64 * 1024 * 1024);
    var doc: JsonDoc = .{};
    defer doc.deinit(gpa);
    var jp = json_parse.Parser.init(gpa);
    defer jp.deinit();
    var fail: json_parse.Failure = .{};
    var line_no: u32 = 1;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw_line| : (line_no += 1) {
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len == 0) continue;
        const start = @intFromPtr(raw_line.ptr) - @intFromPtr(src.ptr);
        assert(start + raw_line.len <= src.len);
        doc.clear_retaining_capacity();
        doc.src = src;
        const root = jp.parse_span(
            &doc,
            start,
            start + raw_line.len,
            trace_parse.parse_opts(line_no),
            &fail,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return error.InvalidNdjson;
        };
        if (doc.node(root).kind != .obj) return error.InvalidNdjson;
        try on_obj(ctx, &doc, root, trimmed);
    }
}

/// Projects every non-empty NDJSON observation line in `src` down to ONLY state fields listed
/// in `keep_fields`. Supports both flat `{"x": 1, ...}` lines and `{"state": {...}}` envelopes.
/// Strips `"action"` and `"args"` hints unless `keep_actions` is true.
pub fn project_ndjson(
    gpa: Allocator,
    src: []const u8,
    keep_fields: []const []const u8,
    keep_actions: bool,
) ProjectError![]u8 {
    assert(keep_fields.len <= 1024);
    assert(src.len <= 64 * 1024 * 1024);
    const Ctx = struct {
        gpa: Allocator,
        keep_fields: []const []const u8,
        keep_actions: bool,
        out: *std.ArrayList(u8),
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var ctx: Ctx = .{
        .gpa = gpa,
        .keep_fields = keep_fields,
        .keep_actions = keep_actions,
        .out = &out,
    };
    try for_each_ndjson_obj(gpa, src, &ctx, struct {
        fn step(c: *Ctx, doc: *const JsonDoc, root: u32, _: []const u8) ProjectError!void {
            assert(doc.node(root).kind == .obj);
            assert(c.keep_fields.len <= 1024);
            try project_line_obj(c.gpa, doc, root, c.keep_fields, c.keep_actions, c.out);
            try c.out.append(c.gpa, '\n');
        }
    }.step);
    return out.toOwnedSlice(gpa);
}

fn project_line_obj(
    gpa: Allocator,
    doc: *const JsonDoc,
    root: u32,
    keep_fields: []const []const u8,
    keep_actions: bool,
    out: *std.ArrayList(u8),
) ProjectError!void {
    assert(doc.node(root).kind == .obj);
    assert(keep_fields.len <= 1024);
    try out.append(gpa, '{');
    var first = true;
    const state_obj = doc.get(root, "state");
    if (keep_actions) {
        if (doc.get(root, "action")) |aid| {
            try append_kv_raw(gpa, out, "action", doc.raw(aid), &first);
        }
        if (doc.get(root, "args")) |gid| {
            try append_kv_raw(gpa, out, "args", doc.raw(gid), &first);
        }
    }
    const target_obj = if (state_obj) |so| blk: {
        if (doc.node(so).kind != .obj) return error.InvalidNdjson;
        break :blk so;
    } else root;
    const count = doc.entry_count(target_obj);
    var k: u32 = 0;
    while (k < count) : (k += 1) {
        const key = doc.entry_key(target_obj, k);
        if (state_obj == null and trace_ingest.is_envelope_key(key)) continue;
        if (!contains_name(keep_fields, key)) continue;
        const val = doc.entry_val(target_obj, k);
        try append_kv_raw(gpa, out, key, doc.raw(val), &first);
    }
    try out.append(gpa, '}');
}

fn append_kv_raw(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    key: []const u8,
    raw_val: []const u8,
    first: *bool,
) Allocator.Error!void {
    assert(key.len > 0);
    assert(raw_val.len > 0);
    if (!first.*) try out.append(gpa, ',');
    first.* = false;
    try json_doc.append_json_string(gpa, out, key);
    try out.append(gpa, ':');
    try out.appendSlice(gpa, raw_val);
}

/// Samples an NDJSON trace at event boundaries: keeps line 0 (initial observation) and every
/// subsequent line where `field`'s raw JSON value changed compared to the previous kept line.
/// Models logging sites that emit one record per committed event (e.g. `--on-change dbWrites`).
pub fn filter_ndjson_on_change(
    gpa: Allocator,
    src: []const u8,
    field: []const u8,
) ProjectError![]u8 {
    assert(field.len > 0);
    assert(src.len <= 64 * 1024 * 1024);
    const Ctx = struct {
        gpa: Allocator,
        field: []const u8,
        prev_val: *std.ArrayList(u8),
        have_prev: bool,
        out: *std.ArrayList(u8),
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var prev_val: std.ArrayList(u8) = .empty;
    defer prev_val.deinit(gpa);
    var ctx: Ctx = .{
        .gpa = gpa,
        .field = field,
        .prev_val = &prev_val,
        .have_prev = false,
        .out = &out,
    };
    try for_each_ndjson_obj(gpa, src, &ctx, struct {
        fn step(c: *Ctx, doc: *const JsonDoc, root: u32, trimmed: []const u8) ProjectError!void {
            assert(doc.node(root).kind == .obj);
            assert(trimmed.len > 0);
            const raw = lookup_field_raw(doc, root, c.field) orelse "";
            if (!c.have_prev or !std.mem.eql(u8, c.prev_val.items, raw)) {
                try c.out.appendSlice(c.gpa, trimmed);
                try c.out.append(c.gpa, '\n');
                c.prev_val.clearRetainingCapacity();
                try c.prev_val.appendSlice(c.gpa, raw);
                c.have_prev = true;
            }
        }
    }.step);
    return out.toOwnedSlice(gpa);
}

fn lookup_field_raw(doc: *const JsonDoc, root: u32, field: []const u8) ?[]const u8 {
    assert(doc.node(root).kind == .obj);
    assert(field.len > 0);
    const obj = if (doc.get(root, "state")) |so| blk: {
        if (doc.node(so).kind != .obj) return null;
        break :blk so;
    } else root;
    const vid = doc.get(obj, field) orelse return null;
    return doc.raw(vid);
}

const EncodeJob = struct {
    kind: enum(u8) { lit, val, str_key },
    val: ValueId = value.none,
    lit: []const u8 = "",
    key_text: []const u8 = "",
};

/// Serializes structured counterexample states (`env.ce_rows`) into canonical
/// `trace_matcher.zig`-compatible NDJSON (using `$model`, `$set`, `$fcn` tags).
pub fn ce_to_ndjson(gpa: Allocator, env: *eval.ModelEnv) value.Error![]u8 {
    assert(env.frozen);
    const n = env.var_count();
    const steps = env.ce_acts.items.len;
    assert(env.ce_rows.items.len == steps * n);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var jobs: std.ArrayList(EncodeJob) = .empty;
    defer jobs.deinit(gpa);
    for (0..steps) |si| {
        const row = env.ce_rows.items[si * n ..][0..n];
        try out.append(gpa, '{');
        var wrote = false;
        if (si > 0) {
            const act = env.ce_acts.items[si];
            if (act >= 0 and @as(usize, @intCast(act)) < env.actions.items.len) {
                const aname = env.name_text(env.actions.items[@intCast(act)].name);
                try out.appendSlice(gpa, "\"action\":");
                try json_doc.append_json_string(gpa, &out, aname);
                wrote = true;
            }
        }
        for (env.vars.items, 0..) |v, vi| {
            if (wrote) try out.append(gpa, ',');
            wrote = true;
            try json_doc.append_json_string(gpa, &out, env.name_text(v));
            try out.append(gpa, ':');
            try encode_value_json(gpa, &env.pool, row[vi], &jobs, &out);
        }
        try out.appendSlice(gpa, "}\n");
    }
    return out.toOwnedSlice(gpa);
}

fn encode_value_json(
    gpa: Allocator,
    pool: *ValuePool,
    root: ValueId,
    jobs: *std.ArrayList(EncodeJob),
    out: *std.ArrayList(u8),
) value.Error!void {
    assert(root != value.none);
    assert(jobs.items.len == 0);
    try jobs.append(gpa, .{ .kind = .val, .val = root });
    var steps: u64 = 0;
    while (jobs.pop()) |job| : (steps += 1) {
        assert(steps < 1 << 32);
        switch (job.kind) {
            .lit => try out.appendSlice(gpa, job.lit),
            .str_key => {
                try json_doc.append_json_string(gpa, out, job.key_text);
                try out.append(gpa, ':');
            },
            .val => try push_encoded_val(gpa, pool, job.val, jobs, out),
        }
    }
}

const ContainerKind = enum(u8) { tuple, record, fcn, set_enum };

fn push_encoded_val(
    gpa: Allocator,
    pool: *ValuePool,
    v: ValueId,
    jobs: *std.ArrayList(EncodeJob),
    out: *std.ArrayList(u8),
) value.Error!void {
    assert(v != value.none);
    assert(pool.consistent());
    switch (pool.tag(v)) {
        .bool_v => try out.appendSlice(gpa, if (pool.bool_of(v)) "true" else "false"),
        .int_v => try out.print(gpa, "{d}", .{pool.int_of(v)}),
        .str_v => try json_doc.append_json_string(gpa, out, pool.text_of(v)),
        .model_v => {
            try out.appendSlice(gpa, "{\"$model\":");
            try json_doc.append_json_string(gpa, out, pool.text_of(v));
            try out.append(gpa, '}');
        },
        .tuple => try push_container(gpa, pool, v, .tuple, jobs),
        .record => try push_container(gpa, pool, v, .record, jobs),
        .fcn => try push_container(gpa, pool, v, .fcn, jobs),
        else => {
            if (!pool.is_set(v) or !pool.enumerable(v)) {
                return pool.fail("Cannot encode non-enumerable value to NDJSON.", .{});
            }
            const c = try pool.elems(v);
            try push_container(gpa, pool, c, .set_enum, jobs);
        },
    }
}

fn push_container(
    gpa: Allocator,
    pool: *ValuePool,
    v: ValueId,
    kind: ContainerKind,
    jobs: *std.ArrayList(EncodeJob),
) value.Error!void {
    assert(v != value.none);
    assert(pool.consistent());
    const open: []const u8 = switch (kind) {
        .tuple => "[",
        .record => "{",
        .fcn => "{\"$fcn\":[",
        .set_enum => "{\"$set\":[",
    };
    const close: []const u8 = switch (kind) {
        .tuple => "]",
        .record => "}",
        .fcn, .set_enum => "]}",
    };
    const len: usize = if (kind == .set_enum) pool.elem_count(v) else pool.fcn_len(v);
    try jobs.append(gpa, .{ .kind = .lit, .lit = close });
    var k = len;
    while (k > 0) {
        k -= 1;
        if (k + 1 < len) try jobs.append(gpa, .{ .kind = .lit, .lit = "," });
        const ki: u32 = @intCast(k);
        switch (kind) {
            .tuple => try jobs.append(gpa, .{ .kind = .val, .val = pool.fcn_val_at(v, ki) }),
            .set_enum => try jobs.append(gpa, .{ .kind = .val, .val = pool.elem_at(v, ki) }),
            .record => {
                try jobs.append(gpa, .{ .kind = .val, .val = pool.fcn_val_at(v, ki) });
                const dom_v = try pool.fcn_dom_at(v, ki);
                try jobs.append(gpa, .{ .kind = .str_key, .key_text = pool.text_of(dom_v) });
            },
            .fcn => {
                try jobs.append(gpa, .{ .kind = .lit, .lit = "]" });
                try jobs.append(gpa, .{ .kind = .val, .val = pool.fcn_val_at(v, ki) });
                try jobs.append(gpa, .{ .kind = .lit, .lit = "," });
                try jobs.append(gpa, .{ .kind = .val, .val = try pool.fcn_dom_at(v, ki) });
                try jobs.append(gpa, .{ .kind = .lit, .lit = "[" });
            },
        }
    }
    try jobs.append(gpa, .{ .kind = .lit, .lit = open });
}
