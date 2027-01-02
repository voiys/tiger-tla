//! NDJSON ingestion for the stepping engine: lines, envelopes, and state fields.

const std = @import("std");
const assert = std.debug.assert;
const json_parse = @import("json_parse.zig");
const trace_engine = @import("trace_engine.zig");
const trace_parse = @import("trace_parse.zig");
const trace_types = @import("trace_types.zig");

const Error = trace_types.Error;
const exit_parse_error = trace_types.exit_parse_error;
const exit_runtime_error = trace_types.exit_runtime_error;
const TraceResult = trace_types.TraceResult;
const make_error = trace_types.make_error;
const none_u32 = trace_types.none_u32;
const Engine = trace_engine.Engine;
const parse_opts = trace_parse.parse_opts;
const failure_message = trace_parse.failure_message;

pub fn is_envelope_key(key: []const u8) bool {
    assert(key.len <= std.math.maxInt(u32));
    const ok = std.mem.eql(u8, key, "action") or
        std.mem.eql(u8, key, "args") or
        std.mem.eql(u8, key, "state") or
        std.mem.eql(u8, key, "$type");
    assert(!ok or key.len >= 4);
    return ok;
}

pub fn run(self: *Engine, src: []const u8) Error!TraceResult {
    assert(self.obs.items.len == 0);
    assert(self.nodes.items.len == 0);
    try self.field_seen.appendNTimes(self.gpa, false, self.n);
    try self.field_omitted.appendNTimes(self.gpa, false, self.n);
    if (try self.parse_all_lines(src)) |err_res| return err_res;
    if (self.obs.items.len == 0) {
        return make_error(
            self.gpa,
            .parse_error,
            exit_parse_error,
            0,
            "Trace contains no NDJSON observation lines.",
            .{},
        );
    }
    if (try self.check_assumes()) |err_res| return err_res;
    if (self.is_cancelled()) return try self.make_cancelled(0);
    if (try self.load_initial()) |err_res| return err_res;
    var oi: u32 = 0;
    while (oi < self.obs.items.len) : (oi += 1) {
        if (self.is_cancelled()) return try self.make_cancelled(oi);
        if (try self.step_obs(oi)) |err_res| return err_res;
    }
    return try self.finish_ok();
}

pub fn make_cancelled(self: *Engine, processed: u32) Error!TraceResult {
    assert(processed <= self.obs.items.len);
    assert(self.opts.cancel_flag != null);
    const msg = try self.gpa.dupe(u8, "Trace validation cancelled.");
    return .{
        .status = .runtime_error,
        .exit_code = exit_runtime_error,
        .lines_processed = processed,
        .states_matched = processed,
        .hidden_steps_used = 0,
        .stutter_count = 0,
        .message = msg,
        .cancelled = true,
    };
}

pub fn check_assumes(self: *Engine) Error!?TraceResult {
    assert(self.env.frozen);
    assert(self.nodes.items.len == 0);
    const fail_opt = self.env.check_assumptions() catch |err| {
        return try self.eval_error(err, 0, "Evaluating ASSUME failed: ");
    };
    if (fail_opt) |af| {
        return try make_error(
            self.gpa,
            .runtime_error,
            exit_runtime_error,
            0,
            "Assumption #{d} failed ({s}).",
            .{
                af.index + 1,
                if (af.errored) self.env.error_text() else "evaluated to FALSE",
            },
        );
    }
    return null;
}

pub fn parse_all_lines(self: *Engine, src: []const u8) Error!?TraceResult {
    assert(self.doc.nodes.items.len == 0);
    self.doc.src = src;
    var jp = json_parse.Parser.init(self.gpa);
    defer jp.deinit();
    var f: json_parse.Failure = .{};
    var line_no: u32 = 1;
    var pos: usize = 0;
    while (pos < src.len) : (line_no += 1) {
        const line_start = pos;
        while (pos < src.len and src[pos] != '\n') : (pos += 1) {}
        const line_end = pos;
        if (pos < src.len and src[pos] == '\n') pos += 1;
        const trimmed = std.mem.trim(u8, src[line_start..line_end], " \t\r");
        if (trimmed.len == 0) continue;
        const opts = parse_opts(line_no);
        const root = jp.parse_span(self.doc, line_start, line_end, opts, &f) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            var r = try make_error(
                self.gpa,
                .parse_error,
                exit_parse_error,
                line_no,
                "NDJSON parse error on line {d}: {s}",
                .{ line_no, failure_message(f) },
            );
            r.lines_processed = @intCast(self.obs.items.len);
            return r;
        };
        if (try self.ingest_obs(root, line_no)) |err_res| return err_res;
    }
    assert(pos == src.len);
    return null;
}

pub fn var_named(self: *const Engine, name: []const u8) ?u32 {
    assert(self.env.frozen);
    assert(name.len <= std.math.maxInt(u32));
    const sid = self.env.strings.lookup(name) orelse return null;
    return self.env.var_index.get(sid);
}

pub fn ingest_obs(self: *Engine, root: u32, line: u32) Error!?TraceResult {
    assert(line >= 1);
    assert(self.obs_vals.items.len == self.obs.items.len * self.n);
    if (self.doc.node(root).kind != .obj) {
        return try self.parse_err_at(line, "observation must be a JSON object.");
    }
    var action: u32 = none_u32;
    var args: u32 = none_u32;
    var state_obj: ?u32 = null;
    if (try self.extract_envelope(root, line, &action, &args, &state_obj)) |err_res| {
        return err_res;
    }
    try self.obs_vals.ensureUnusedCapacity(self.gpa, self.n);
    try self.obs.ensureUnusedCapacity(self.gpa, 1);
    const base: u32 = @intCast(self.obs_vals.items.len);
    self.obs_vals.appendNTimesAssumeCapacity(none_u32, self.n);
    self.obs.appendAssumeCapacity(.{
        .line = line,
        .root = root,
        .action = action,
        .args = args,
        .vals = base,
    });
    if (state_obj) |so| {
        return self.extract_state_fields(so, base, line, true);
    }
    return self.extract_state_fields(root, base, line, false);
}

const EnvField = enum { action, args, state };

fn accept_envelope_val(
    self: *Engine,
    field: EnvField,
    val_id: u32,
    line: u32,
    action: *u32,
    args: *u32,
    state_obj: *?u32,
) Error!?TraceResult {
    assert(line >= 1);
    const k = self.doc.node(val_id).kind;
    assert(@backingInt(field) <= 2);
    if (k == .null) return null;
    switch (field) {
        .action => {
            if (k != .str) return try self.parse_err_at(line, "\"action\" must be a JSON string.");
            action.* = val_id;
        },
        .args => {
            if (k != .arr and k != .obj) {
                return try self.parse_err_at(line, "\"args\" must be a JSON array or object.");
            }
            args.* = val_id;
        },
        .state => {
            if (k != .obj) return try self.parse_err_at(line, "\"state\" must be a JSON object.");
            state_obj.* = val_id;
        },
    }
    return null;
}

pub fn extract_envelope(
    self: *Engine,
    root: u32,
    line: u32,
    action: *u32,
    args: *u32,
    state_obj: *?u32,
) Error!?TraceResult {
    assert(self.doc.node(root).kind == .obj);
    assert(line >= 1);
    const count = self.doc.entry_count(root);
    var seen: [3]bool = .{ false, false, false };
    var idx: u32 = 0;
    while (idx < count) : (idx += 1) {
        const key = self.doc.entry_key(root, idx);
        const field: EnvField = if (key.len == 6 and std.mem.eql(u8, key, "action"))
            .action
        else if (key.len == 4 and std.mem.eql(u8, key, "args"))
            .args
        else if (key.len == 5 and std.mem.eql(u8, key, "state"))
            .state
        else
            continue;
        const fi = @backingInt(field);
        if (seen[fi]) continue;
        seen[fi] = true;
        if (self.var_named(key) != null) continue;
        if (try accept_envelope_val(
            self,
            field,
            self.doc.entry_val(root, idx),
            line,
            action,
            args,
            state_obj,
        )) |err_res| return err_res;
    }
    return null;
}

pub fn extract_state_fields(
    self: *Engine,
    obj_id: u32,
    base: u32,
    line: u32,
    strict_keys: bool,
) Error!?TraceResult {
    assert(self.doc.node(obj_id).kind == .obj);
    assert(base + self.n == self.obs_vals.items.len);
    const count = self.doc.entry_count(obj_id);
    var k: u32 = 0;
    while (k < count) : (k += 1) {
        const key = self.doc.entry_key(obj_id, k);
        const val_id = self.doc.entry_val(obj_id, k);
        if (!strict_keys and is_envelope_key(key) and self.var_named(key) == null) continue;
        const vi = self.var_named(key) orelse {
            var r = try make_error(
                self.gpa,
                .parse_error,
                exit_parse_error,
                line,
                "Line {d}: unknown state variable '{s}'.",
                .{ line, key },
            );
            r.lines_processed = @intCast(self.obs.items.len);
            return r;
        };
        self.obs_vals.items[base + vi] = val_id;
        self.field_seen.items[vi] = true;
    }
    var vi: usize = 0;
    while (vi < self.n) : (vi += 1) {
        if (self.obs_vals.items[base + vi] == none_u32) {
            self.field_omitted.items[vi] = true;
        }
    }
    return null;
}

pub fn parse_err_at(self: *const Engine, line: u32, msg: []const u8) Error!TraceResult {
    assert(line >= 1);
    assert(msg.len > 0);
    var r = try make_error(
        self.gpa,
        .parse_error,
        exit_parse_error,
        line,
        "Line {d}: {s}",
        .{ line, msg },
    );
    r.lines_processed = @intCast(self.obs.items.len);
    return r;
}
