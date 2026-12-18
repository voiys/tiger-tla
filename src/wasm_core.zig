//! Minimal zero-import `wasm32-freestanding` checker and trace validator (`wasm-core`).
//!
//! Imports only the curated public `tiger_tla` facade (no LSP, PlusCal, or graph visualizer).
//! Shares workspace validation and `json_v1` output with Zig and C ABI v1, using an explicit
//! `{ptr, len}` output descriptor rather than global result-length state.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const api = @import("tiger_tla");

pub const std_options_debug_io: std.Io = .failing;

const allocator = if (builtin.target.cpu.arch == .wasm32)
    std.heap.wasm_allocator
else if (builtin.is_test)
    std.testing.allocator
else
    std.heap.page_allocator;

const buffer_max: usize = 16 * 1024 * 1024;

pub const rc_rejected: i32 = 1;
pub const rc_ok: i32 = 0;
pub const rc_invalid: i32 = -1;
pub const rc_oom: i32 = -2;
pub const rc_unsupported: i32 = -3;
pub const rc_busy: i32 = -4;

pub const WasmModuleReq = struct {
    name: []const u8,
    source: []const u8,
};

pub const WasmPrepareReqV1 = struct {
    version: u32 = 1,
    root: WasmModuleReq,
    modules: []const WasmModuleReq = &.{},
    config: ?[]const u8 = null,
};

pub const WasmModelRunReqV1 = struct {
    version: u32 = 1,
    op: []const u8,
    ndjson: ?[]const u8 = null,
    check_deadlock: bool = true,
    max_states: u64 = 0,
    max_bytes: u64 = 0,
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    check_invariants: bool = true,
    check_constraints: bool = true,
};

pub const WasmSessionCreateReqV1 = struct {
    version: u32 = 1,
    max_states: u64 = 0,
    max_bytes: u64 = 0,
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    check_invariants: bool = true,
    check_constraints: bool = true,
};

pub const WasmRequestV1 = struct {
    version: u32 = 1,
    op: []const u8,
    root: WasmModuleReq,
    modules: []const WasmModuleReq = &.{},
    config: ?[]const u8 = null,
    ndjson: ?[]const u8 = null,
    check_deadlock: bool = true,
    max_states: u64 = 0,
    max_bytes: u64 = 0,
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    check_invariants: bool = true,
    check_constraints: bool = true,
};

export fn wasm_abi_version() u32 {
    comptime assert(api.abi_version == 1);
    assert(api.abi_version > 0);
    return api.abi_version;
}

export fn wasm_alloc(len: usize) ?[*]u8 {
    if (len == 0 or len > buffer_max) return null;
    const bytes = allocator.alloc(u8, len) catch return null;
    assert(bytes.len == len);
    assert(bytes.len <= buffer_max);
    return bytes.ptr;
}

export fn wasm_free(ptr: ?[*]u8, len: usize) void {
    const bytes = ptr orelse return;
    if (len == 0) return;
    assert(len <= std.math.maxInt(isize));
    allocator.free(bytes[0..len]);
}

/// Executes one JSON v1 request (`op: "check"` or `"trace"`).
/// On `rc_ok` (0), writes `{result_ptr, result_len}` into `out_desc[0..2]` (caller frees via
/// `wasm_free`). On error (`< 0`), zeroes `out_desc[0..2]`.
export fn wasm_run_v1(
    req_ptr: ?[*]const u8,
    req_len: usize,
    out_desc_ptr: ?[*]u32,
) i32 {
    const out_desc = out_desc_ptr orelse return rc_invalid;
    out_desc[0] = 0;
    out_desc[1] = 0;
    const req_bytes = req_ptr orelse return rc_invalid;
    if (req_len == 0 or req_len > buffer_max) return rc_invalid;
    var parsed = std.json.parseFromSlice(
        WasmRequestV1,
        allocator,
        req_bytes[0..req_len],
        .{ .allocate = .alloc_always, .ignore_unknown_fields = false },
    ) catch |err| return if (err == error.OutOfMemory) rc_oom else rc_invalid;
    defer parsed.deinit();
    return run_request(&parsed.value, out_desc);
}

fn run_request(req: *const WasmRequestV1, out_desc: [*]u32) i32 {
    assert(out_desc[0] == 0 and out_desc[1] == 0);
    if (req.version != 1) return rc_invalid;
    if (req.modules.len > api.max_workspace_modules) return rc_invalid;
    const mods = allocator.alloc(api.Source, req.modules.len) catch return rc_oom;
    defer allocator.free(mods);
    for (req.modules, mods) |m, *dst| {
        dst.* = .{ .name = m.name, .bytes = m.source };
    }
    const ws: api.Workspace = .{
        .root = .{ .name = req.root.name, .bytes = req.root.source },
        .modules = mods,
        .config = req.config,
    };
    assert(ws.modules.len == req.modules.len);
    const json_bytes = if (std.mem.eql(u8, req.op, "check"))
        run_check(req, ws)
    else if (std.mem.eql(u8, req.op, "trace"))
        run_trace(req, ws)
    else
        return rc_invalid;
    const bytes = json_bytes catch |err| return map_err(err);
    return publish_desc(bytes, out_desc);
}

fn run_check(req: *const WasmRequestV1, ws: api.Workspace) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "check"));
    const opts: api.CheckOptions = .{
        .check_deadlock = req.check_deadlock,
        .limits = .{
            .max_states = if (req.max_states == 0) null else req.max_states,
            .max_bytes = if (req.max_bytes == 0) null else req.max_bytes,
        },
    };
    var res = try api.check(allocator, ws, opts);
    defer res.deinit();
    return try api.formatCheckJson(allocator, &res);
}

fn run_trace(req: *const WasmRequestV1, ws: api.Workspace) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "trace"));
    const ndjson = req.ndjson orelse return error.InvalidOption;
    if (req.max_states != 0) return error.Unsupported;
    const opts: api.TraceOptions = .{
        .max_hidden_steps = req.max_hidden_steps,
        .require_all_actions = req.require_all_actions,
        .require_all_fields = req.require_all_fields,
        .check_invariants = req.check_invariants,
        .check_constraints = req.check_constraints,
        .max_bytes = if (req.max_bytes == 0) null else req.max_bytes,
    };
    var res = try api.validateTrace(allocator, ws, ndjson, opts);
    defer res.deinit();
    return try api.formatTraceJson(allocator, &res);
}

/// Prepares a reusable model handle inside WASM linear memory.
/// Returns `rc_ok` (0) with `*out_handle` populated, `rc_rejected` (1) with diagnostic JSON in
/// `out_desc[0..2]` (caller frees via `wasm_free`), or `< 0` on invocation error.
export fn wasm_prepare_v1(
    req_ptr: ?[*]const u8,
    req_len: usize,
    out_handle_ptr: ?*u32,
    out_desc_ptr: ?[*]u32,
) i32 {
    if (out_desc_ptr) |od| {
        od[0] = 0;
        od[1] = 0;
    }
    const out_handle = out_handle_ptr orelse return rc_invalid;
    out_handle.* = 0;
    const req_bytes = req_ptr orelse return rc_invalid;
    if (req_len == 0 or req_len > buffer_max) return rc_invalid;
    var parsed = std.json.parseFromSlice(
        WasmPrepareReqV1,
        allocator,
        req_bytes[0..req_len],
        .{ .allocate = .alloc_always, .ignore_unknown_fields = false },
    ) catch |err| return if (err == error.OutOfMemory) rc_oom else rc_invalid;
    defer parsed.deinit();
    return prepare_request(&parsed.value, out_handle, out_desc_ptr);
}

fn prepare_request(
    req: *const WasmPrepareReqV1,
    out_handle: *u32,
    out_desc_ptr: ?[*]u32,
) i32 {
    assert(out_handle.* == 0);
    if (req.version != 1) return rc_invalid;
    if (req.modules.len > api.max_workspace_modules) return rc_invalid;
    const mods = allocator.alloc(api.Source, req.modules.len) catch return rc_oom;
    defer allocator.free(mods);
    for (req.modules, mods) |m, *dst| dst.* = .{ .name = m.name, .bytes = m.source };
    const ws: api.Workspace = .{
        .root = .{ .name = req.root.name, .bytes = req.root.source },
        .modules = mods,
        .config = req.config,
    };
    const prep = api.prepare(allocator, ws) catch |err| return map_err(err);
    switch (prep) {
        .ready => |model| {
            const addr = @intFromPtr(model);
            if (addr == 0 or addr > std.math.maxInt(u32)) {
                model.deinit();
                return rc_unsupported;
            }
            out_handle.* = @intCast(addr);
            assert(out_handle.* != 0);
            return rc_ok;
        },
        .rejected => |diag_in| {
            var diag = diag_in;
            defer diag.deinit();
            if (out_desc_ptr) |od| {
                const json_bytes = api.formatDiagnosticJson(allocator, &diag) catch return rc_oom;
                const pub_rc = publish_desc(json_bytes, od);
                if (pub_rc != rc_ok) return pub_rc;
            }
            return rc_rejected;
        },
    }
}

/// Runs `"check"` or `"trace"` against a prepared handle returned by `wasm_prepare_v1`.
export fn wasm_model_run_v1(
    handle_u32: u32,
    req_ptr: ?[*]const u8,
    req_len: usize,
    out_desc_ptr: ?[*]u32,
) i32 {
    const out_desc = out_desc_ptr orelse return rc_invalid;
    out_desc[0] = 0;
    out_desc[1] = 0;
    if (handle_u32 == 0) return rc_invalid;
    const req_bytes = req_ptr orelse return rc_invalid;
    if (req_len == 0 or req_len > buffer_max) return rc_invalid;
    var parsed = std.json.parseFromSlice(
        WasmModelRunReqV1,
        allocator,
        req_bytes[0..req_len],
        .{ .allocate = .alloc_always, .ignore_unknown_fields = false },
    ) catch |err| return if (err == error.OutOfMemory) rc_oom else rc_invalid;
    defer parsed.deinit();
    const model: *api.Model = @ptrFromInt(@as(usize, handle_u32));
    return run_model_request(model, &parsed.value, out_desc);
}

fn run_model_request(model: *api.Model, req: *const WasmModelRunReqV1, out_desc: [*]u32) i32 {
    assert(out_desc[0] == 0 and out_desc[1] == 0);
    if (req.version != 1) return rc_invalid;
    const json_bytes = if (std.mem.eql(u8, req.op, "check"))
        run_model_check(model, req)
    else if (std.mem.eql(u8, req.op, "trace"))
        run_model_trace(model, req)
    else
        return rc_invalid;
    const bytes = json_bytes catch |err| return map_err(err);
    assert(bytes.len > 0);
    return publish_desc(bytes, out_desc);
}

fn run_model_check(model: *api.Model, req: *const WasmModelRunReqV1) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "check"));
    const opts: api.CheckOptions = .{
        .check_deadlock = req.check_deadlock,
        .limits = .{
            .max_states = if (req.max_states == 0) null else req.max_states,
            .max_bytes = if (req.max_bytes == 0) null else req.max_bytes,
        },
    };
    var res = try model.check(opts);
    defer res.deinit();
    return try api.formatCheckJson(allocator, &res);
}

fn run_model_trace(model: *api.Model, req: *const WasmModelRunReqV1) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "trace"));
    const ndjson = req.ndjson orelse return error.InvalidOption;
    if (req.max_states != 0) return error.Unsupported;
    const opts: api.TraceOptions = .{
        .max_hidden_steps = req.max_hidden_steps,
        .require_all_actions = req.require_all_actions,
        .require_all_fields = req.require_all_fields,
        .check_invariants = req.check_invariants,
        .check_constraints = req.check_constraints,
        .max_bytes = if (req.max_bytes == 0) null else req.max_bytes,
    };
    var res = try model.validateTrace(ndjson, opts);
    defer res.deinit();
    return try api.formatTraceJson(allocator, &res);
}

/// Frees a prepared model handle returned by `wasm_prepare_v1` (`0` is a no-op).
export fn wasm_model_free_v1(handle_u32: u32) void {
    assert(api.abi_version == 1);
    if (handle_u32 == 0) return;
    const model: *api.Model = @ptrFromInt(@as(usize, handle_u32));
    model.deinit();
    assert(handle_u32 != 0);
}

fn parse_session_opts(req_ptr: ?[*]const u8, req_len: usize) union(enum) {
    ok: api.TraceOptions,
    err: i32,
} {
    comptime assert(buffer_max > 0);
    if (req_len == 0) {
        if (req_ptr != null) return .{ .ok = .{} };
        return .{ .ok = .{} };
    }
    const req_bytes = req_ptr orelse return .{ .err = rc_invalid };
    if (req_len > buffer_max) return .{ .err = rc_invalid };
    var parsed = std.json.parseFromSlice(
        WasmSessionCreateReqV1,
        allocator,
        req_bytes[0..req_len],
        .{ .allocate = .alloc_always, .ignore_unknown_fields = false },
    ) catch |err| return .{ .err = if (err == error.OutOfMemory) rc_oom else rc_invalid };
    defer parsed.deinit();
    const r = parsed.value;
    if (r.version != 1) return .{ .err = rc_invalid };
    if (r.max_states != 0) return .{ .err = rc_unsupported };
    assert(r.version == 1);
    return .{ .ok = .{
        .max_hidden_steps = r.max_hidden_steps,
        .require_all_actions = r.require_all_actions,
        .require_all_fields = r.require_all_fields,
        .check_invariants = r.check_invariants,
        .check_constraints = r.check_constraints,
        .max_bytes = if (r.max_bytes == 0) null else r.max_bytes,
    } };
}

/// Starts an incremental online trace session holding an exclusive lease on `model_handle`.
/// Pass `req_ptr = null, req_len = 0` for default `TraceOptions`, or a `WasmSessionCreateReqV1`
/// JSON buffer. Writes the session handle to `*out_handle_ptr` on `rc_ok`.
export fn wasm_session_create_v1(
    model_handle: u32,
    req_ptr: ?[*]const u8,
    req_len: usize,
    out_handle_ptr: ?*u32,
) i32 {
    const out_handle = out_handle_ptr orelse return rc_invalid;
    out_handle.* = 0;
    if (model_handle == 0) return rc_invalid;
    const opts = switch (parse_session_opts(req_ptr, req_len)) {
        .ok => |o| o,
        .err => |code| return code,
    };
    const model: *api.Model = @ptrFromInt(@as(usize, model_handle));
    const sess = model.startTraceSession(opts) catch |err| return map_err(err);
    const addr = @intFromPtr(sess);
    if (addr == 0 or addr > std.math.maxInt(u32)) {
        sess.deinit();
        return rc_unsupported;
    }
    out_handle.* = @intCast(addr);
    assert(out_handle.* != 0);
    assert(out_handle.* == addr);
    return rc_ok;
}

fn session_push_json(sess: *api.TraceSession, obs_json: []const u8) api.Error![]u8 {
    var res = try sess.push(obs_json);
    defer res.deinit();
    const bytes = try api.formatStepJson(allocator, &res);
    assert(bytes.len > 0);
    return bytes;
}

fn session_finish_json(sess: *api.TraceSession) api.Error![]u8 {
    var res = try sess.finish();
    defer res.deinit();
    const bytes = try api.formatTraceJson(allocator, &res);
    assert(bytes.len > 0);
    return bytes;
}

/// Pushes one raw UTF-8 JSON observation object into an online trace session.
/// Writes `{json_ptr, json_len}` (`kind: "step"`) into `out_desc[0..2]` (caller frees via
/// `wasm_free`).
export fn wasm_session_push_v1(
    session_handle: u32,
    obs_ptr: ?[*]const u8,
    obs_len: usize,
    out_desc_ptr: ?[*]u32,
) i32 {
    const out_desc = out_desc_ptr orelse return rc_invalid;
    out_desc[0] = 0;
    out_desc[1] = 0;
    if (session_handle == 0 or obs_len > buffer_max) return rc_invalid;
    if (obs_len > 0 and obs_ptr == null) return rc_invalid;
    const obs_slice: []const u8 = if (obs_len == 0) "" else obs_ptr.?[0..obs_len];
    const sess: *api.TraceSession = @ptrFromInt(@as(usize, session_handle));
    const bytes = session_push_json(sess, obs_slice) catch |err| return map_err(err);
    assert(bytes.len > 0);
    assert(bytes[0] == '{');
    return publish_desc(bytes, out_desc);
}

/// Finalizes an online trace session, evaluating coverage gates.
/// Writes `{json_ptr, json_len}` (`kind: "trace"`) into `out_desc[0..2]`.
export fn wasm_session_finish_v1(session_handle: u32, out_desc_ptr: ?[*]u32) i32 {
    const out_desc = out_desc_ptr orelse return rc_invalid;
    out_desc[0] = 0;
    out_desc[1] = 0;
    if (session_handle == 0) return rc_invalid;
    const sess: *api.TraceSession = @ptrFromInt(@as(usize, session_handle));
    const bytes = session_finish_json(sess) catch |err| return map_err(err);
    assert(bytes.len > 0);
    assert(bytes[0] == '{');
    return publish_desc(bytes, out_desc);
}

/// Resets an online trace session retaining buffer capacity for the next execution.
export fn wasm_session_reset_v1(session_handle: u32) i32 {
    comptime assert(rc_ok == 0 and rc_busy < 0);
    if (session_handle == 0) return rc_invalid;
    const sess: *api.TraceSession = @ptrFromInt(@as(usize, session_handle));
    assert(@intFromPtr(sess) == session_handle);
    sess.reset() catch |err| return map_err(err);
    return rc_ok;
}

/// Destroys an online trace session and releases its parent model lease (`0` is a no-op).
export fn wasm_session_free_v1(session_handle: u32) void {
    assert(api.abi_version == 1);
    if (session_handle == 0) return;
    const sess: *api.TraceSession = @ptrFromInt(@as(usize, session_handle));
    sess.deinit();
    assert(session_handle != 0);
}

fn map_err(err: api.Error) i32 {
    comptime assert(rc_invalid < 0 and rc_oom < 0 and rc_unsupported < 0 and rc_busy < 0);
    const code: i32 = switch (err) {
        error.OutOfMemory => rc_oom,
        error.Unsupported => rc_unsupported,
        error.InvalidOption => rc_invalid,
        error.Busy => rc_busy,
    };
    assert(code < 0);
    return code;
}

fn publish_desc(bytes: []u8, out_desc: [*]u32) i32 {
    assert(bytes.len > 0);
    const addr = @intFromPtr(bytes.ptr);
    if (addr > std.math.maxInt(u32) or bytes.len > std.math.maxInt(u32)) {
        allocator.free(bytes);
        return rc_unsupported;
    }
    out_desc[0] = @intCast(addr);
    out_desc[1] = @intCast(bytes.len);
    assert(out_desc[1] == bytes.len);
    return rc_ok;
}

const testing = std.testing;

test "wasm_core: run_request handles multi-module check and trace via json_v1" {
    try testing.expectEqual(@as(u32, 1), wasm_abi_version());
    const req_check: WasmRequestV1 = .{
        .op = "check",
        .root = .{
            .name = "Main",
            .source = "---- MODULE Main ----\nEXTENDS Naturals, Base\nVARIABLE x\n" ++
                "Init == x = 0\nNext == x < Cap /\\ x' = x + 1\nSafe == x < Cap\n====\n",
        },
        .modules = &.{.{
            .name = "Base",
            .source = "---- MODULE Base ----\nEXTENDS Naturals\nCap == 2\n====\n",
        }},
        .config = "INIT Init\nNEXT Next\nINVARIANT Safe\n",
    };
    const chk_json = try run_check(&req_check, .{
        .root = .{ .name = req_check.root.name, .bytes = req_check.root.source },
        .modules = &.{.{
            .name = req_check.modules[0].name,
            .bytes = req_check.modules[0].source,
        }},
        .config = req_check.config,
    });
    defer allocator.free(chk_json);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"schema_version\":1") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"status\":\"invariant\"") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"violated_name\":\"Safe\"") != null);

    const req_trace: WasmRequestV1 = .{
        .op = "trace",
        .root = req_check.root,
        .modules = req_check.modules,
        .config = req_check.config,
        .ndjson = "{\"x\":0}\n{\"x\":1}\n",
    };
    const tr_json = try run_trace(&req_trace, .{
        .root = .{ .name = req_trace.root.name, .bytes = req_trace.root.source },
        .modules = &.{.{
            .name = req_trace.modules[0].name,
            .bytes = req_trace.modules[0].source,
        }},
        .config = req_trace.config,
    });
    defer allocator.free(tr_json);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"status\":\"ok\"") != null);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"states_matched\":2") != null);
}

test "wasm_core: online session helpers parse options, step, diverge, finish, and reset" {
    wasm_session_free_v1(0);
    try testing.expectEqual(rc_invalid, wasm_session_reset_v1(0));
    const opt_json = "{\"version\":1,\"max_hidden_steps\":1,\"require_all_actions\":true}";
    const parsed_opts = switch (parse_session_opts(opt_json, opt_json.len)) {
        .ok => |o| o,
        .err => return error.TestUnexpectedResult,
    };
    try testing.expectEqual(@as(u32, 1), parsed_opts.max_hidden_steps);
    try testing.expect(parsed_opts.require_all_actions);

    const tla =
        \\---- MODULE WSess ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Reset == x = 3 /\ x' = 0
        \\Next == Inc \/ Reset
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    const model = switch (try api.prepare(allocator, .{
        .root = .{ .name = "WSess", .bytes = tla },
        .config = cfg,
    })) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();

    const sess = try model.startTraceSession(parsed_opts);
    defer sess.deinit();

    const p0 = try session_push_json(sess, "{\"x\":0}");
    defer allocator.free(p0);
    try testing.expect(std.mem.indexOf(u8, p0, "\"kind\":\"step\"") != null);
    try testing.expect(std.mem.indexOf(u8, p0, "\"status\":\"ok\"") != null);

    const p2 = try session_push_json(sess, "{\"x\":2}");
    defer allocator.free(p2);
    try testing.expect(std.mem.indexOf(u8, p2, "\"hidden_steps_used\":1") != null);

    const fin = try session_finish_json(sess);
    defer allocator.free(fin);
    try testing.expect(std.mem.indexOf(u8, fin, "\"status\":\"coverage_failed\"") != null);

    try sess.reset();
    const ok0 = try session_push_json(sess, "{\"x\":0}");
    defer allocator.free(ok0);
    const bad = try session_push_json(sess, "{\"x\":77}");
    defer allocator.free(bad);
    try testing.expect(std.mem.indexOf(u8, bad, "\"status\":\"diverged\"") != null);
    try testing.expect(std.mem.indexOf(u8, bad, "\"diffs\":[{") != null);
}
