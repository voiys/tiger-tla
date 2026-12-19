//! ToJson, ToJsonArray and ToJsonObject with an explicit job stack (no recursion).

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const stdlib_table = @import("stdlib_table.zig");

const Fn = stdlib_table.Fn;

// ==================================================================== Json

/// One step of the JSON writer: literal text, a value, an object key (a domain value), or the
/// key `"<index>"` of `ToJsonObject` on a tuple.
const JsonJob = struct {
    kind: enum(u8) { lit, value, key, index_key },
    v: ValueId = none,
    lit: []const u8 = "",
    index: u32 = 0,
};

/// `ToJson`, `ToJsonArray` and `ToJsonObject` as TLC's Java overrides (`tlc2.overrides.Json`)
/// compute them: compact output, sets and sequences as arrays, records and other functions as
/// objects, `ToJsonObject` of a tuple keyed by 0-based positions. Written with an explicit job
/// stack, so nested values never recurse.
pub fn to_json(p: *ValuePool, v: ValueId, id: Fn) Error!ValueId {
    assert(id == .to_json or id == .to_json_array or id == .to_json_object);
    assert(v != none);
    const t = p.tag(v);
    const scalar = t == .bool_v or t == .int_v or t == .str_v or t == .model_v;
    const ok = switch (id) {
        // TLC rejects a record literal here but not a function with a string domain; both are
        // records in the value pool, so both are accepted (and written as objects).
        .to_json_array => !scalar,
        .to_json_object => t == .tuple or t == .record or t == .fcn,
        else => true,
    };
    if (!ok) return json_unsupported(p, v, id);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(p.gpa);
    var jobs: std.ArrayList(JsonJob) = .empty;
    defer jobs.deinit(p.gpa);
    if (id == .to_json_object and t == .tuple and !p.is_fcn_tuple(v)) {
        try json_push_fcn(p, &jobs, v, true);
    } else {
        try jobs.append(p.gpa, .{ .kind = .value, .v = v });
    }
    var steps: u64 = 0;
    while (jobs.pop()) |job| : (steps += 1) {
        assert(steps < 1 << 40);
        switch (job.kind) {
            .lit => try out.appendSlice(p.gpa, job.lit),
            .index_key => try out.print(p.gpa, "\"{d}\":", .{job.index}),
            .key => try json_key(p, job.v, &out),
            .value => try json_value(p, job.v, id, &jobs, &out),
        }
    }
    return p.mk_str_text(out.items);
}

/// Writes a scalar, or pushes the jobs that write a tuple, record, function or set.
fn json_value(
    p: *ValuePool,
    v: ValueId,
    id: Fn,
    jobs: *std.ArrayList(JsonJob),
    out: *std.ArrayList(u8),
) Error!void {
    assert(v != none);
    assert(out.items.len <= std.math.maxInt(u32));
    switch (p.tag(v)) {
        .bool_v => try out.appendSlice(p.gpa, if (p.bool_of(v)) "true" else "false"),
        .int_v => try out.print(p.gpa, "{d}", .{p.int_of(v)}),
        .str_v, .model_v => try json_string(p.gpa, p.text_of(v), out),
        .tuple, .record, .fcn => try json_push_fcn(p, jobs, v, false),
        .lazy_fcn => return json_unsupported(p, v, id),
        else => {
            if (!p.is_set(v) or !p.enumerable(v)) return json_unsupported(p, v, id);
            try json_push_set(p, jobs, try p.elems(v));
        },
    }
}

/// Pushes the jobs for a tuple (an array, or with `positions` an object keyed "0", "1", ...),
/// a record or another function (an object keyed by its domain).
fn json_push_fcn(
    p: *ValuePool,
    jobs: *std.ArrayList(JsonJob),
    f: ValueId,
    positions: bool,
) Error!void {
    assert(p.is_fcn_like(f));
    const n = p.fcn_len(f);
    const array = p.tag(f) == .tuple and !positions;
    assert(!positions or p.tag(f) == .tuple);
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = if (array) "]" else "}" });
    var k = n;
    while (k > 0) {
        k -= 1;
        try jobs.append(p.gpa, .{ .kind = .value, .v = p.fcn_val_at(f, k) });
        if (positions) {
            try jobs.append(p.gpa, .{ .kind = .index_key, .index = k });
        } else if (!array) {
            try jobs.append(p.gpa, .{ .kind = .key, .v = try p.fcn_dom_at(f, k) });
        }
        if (k > 0) try jobs.append(p.gpa, .{ .kind = .lit, .lit = "," });
    }
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = if (array) "[" else "{" });
}

/// Pushes the jobs for the elements of an enumerated set, as an array in TLC's order.
fn json_push_set(p: *ValuePool, jobs: *std.ArrayList(JsonJob), c: ValueId) Error!void {
    assert(p.tag(c) == .set_enum);
    const n = p.elem_count(c);
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = "]" });
    var k = n;
    while (k > 0) {
        k -= 1;
        try jobs.append(p.gpa, .{ .kind = .value, .v = p.elem_at(c, k) });
        if (k > 0) try jobs.append(p.gpa, .{ .kind = .lit, .lit = "," });
    }
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = "[" });
    assert(jobs.items.len >= 2);
}

/// An object key: a string's text, any other value as TLC prints it.
fn json_key(p: *ValuePool, key: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(key != none);
    assert(out.items.len <= std.math.maxInt(u32));
    if (p.tag(key) == .str_v) {
        try json_string(p.gpa, p.text_of(key), out);
    } else {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(p.gpa);
        try p.format_value(key, &text);
        try json_string(p.gpa, text.items, out);
    }
    try out.append(p.gpa, ':');
}

/// A JSON string literal with the escapes of TLC's JSON writer.
fn json_string(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) Error!void {
    assert(text.len <= std.math.maxInt(u32));
    const start = out.items.len;
    try out.append(gpa, '"');
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            else => if (c < 0x20) {
                try out.print(gpa, "\\u{x:0>4}", .{c});
            } else if (c == 0xe2 and i + 2 < text.len and text[i + 1] == 0x80 and
                (text[i + 2] == 0xa8 or text[i + 2] == 0xa9))
            {
                // U+2028 and U+2029 are escaped too.
                try out.print(gpa, "\\u{x}", .{0x2000 + @as(u16, text[i + 2]) - 0x80});
                i += 2;
            } else try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
    assert(out.items.len >= start + 2);
}

fn json_unsupported(p: *ValuePool, v: ValueId, id: Fn) Error {
    assert(v != none);
    assert(id == .to_json or id == .to_json_array or id == .to_json_object);
    const method = switch (id) {
        .to_json_array => "toJsonArray",
        .to_json_object => "toJsonObject",
        else => "toJson",
    };
    const class = switch (p.tag(v)) {
        .bool_v => "BoolValue",
        .int_v => "IntValue",
        .str_v => "StringValue",
        .model_v => "ModelValue",
        .tuple => "TupleValue",
        .record => "RecordValue",
        .fcn => "FcnRcdValue",
        .set_enum => "SetEnumValue",
        .interval => "IntervalValue",
        .subset => "SubsetValue",
        .lazy_fcn => "FcnLambdaValue",
        else => "Value",
    };
    return p.fail(
        "Attempted to apply the operator overridden by the Java method\npublic static " ++
            "tlc2.value.impl.StringValue tlc2.overrides.Json.{s}(tlc2.value.IValue) throws " ++
            "java.io.IOException,\nbut it produced the following error:\nCannot convert value: " ++
            "unsupported value type tlc2.value.impl.{s}",
        .{ method, class },
    );
}
