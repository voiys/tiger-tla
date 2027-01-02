//! Minimal zero-import `wasm32-freestanding` checker and trace validator (`wasm-core`).
//!
//! Imports only the curated public `tiger_tla` facade (no LSP, PlusCal, or graph visualizer).
//! Shares workspace validation and `json_v1` output with Zig and C ABI v1, using an explicit
//! `{ptr, len}` output descriptor rather than global result-length state.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const api = @import("tiger_tla");
const internal = @import("tiger_tla_internal");

comptime {
    _ = @import("wasm_jit_exports.zig");
}

pub const std_options_debug_io: std.Io = .failing;

const allocator = if (builtin.target.cpu.arch == .wasm32)
    internal.aot_wasm_pool.wasm_allocator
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
    root: ?WasmModuleReq = null,
    modules: []const WasmModuleReq = &.{},
    config: ?[]const u8 = null,
    ndjson: ?[]const u8 = null,
    schema: []const []const u8 = &.{},
    loggable_fields: ?[]const []const u8 = null,
    bad_traces: []const []const u8 = &.{},
    bad_labels: []const []const u8 = &.{},
    legal_traces: []const []const u8 = &.{},
    on_change: ?[]const u8 = null,
    max_add: u32 = 3,
    keep_actions: bool = false,
    check_deadlock: bool = true,
    max_states: u64 = 0,
    max_bytes: u64 = 0,
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    check_invariants: bool = true,
    check_constraints: bool = true,
};

pub const WasmModelRunReqV1 = WasmRequestV1;

export fn wasm_abi_version() u32 {
    comptime assert(api.abi_version == 1);
    assert(api.abi_version > 0);
    return api.abi_version;
}

export fn wasm_alloc(len: usize) ?[*]u8 {
    if (len == 0 or len > buffer_max) return null;
    const bytes = allocator.alloc(u8, len) catch |err| switch (err) {
        error.OutOfMemory => return null,
    };
    assert(bytes.len == len);
    assert(bytes.len <= buffer_max);
    return bytes.ptr;
}

export fn wasm_free(ptr: ?[*]u8, len: usize) void {
    const bytes = ptr orelse return;
    if (len == 0) return;
    if (len > std.math.maxInt(isize)) @trap();
    allocator.free(bytes[0..len]);
}

const ParseError = error{ Invalid, Oom };

/// Where an op runs: a one-shot workspace, or a prepared model handle.
const Target = union(enum) { ws: api.Workspace, model: *api.Model };

/// Parses a strict JSON v1 request of `1..buffer_max` bytes; caller `deinit`s the result.
fn parse_req(
    T: type,
    req_ptr: ?[*]const u8,
    req_len: usize,
) ParseError!std.json.Parsed(T) {
    comptime assert(@hasField(T, "version"));
    const req_bytes = req_ptr orelse return error.Invalid;
    if (req_len == 0 or req_len > buffer_max) return error.Invalid;
    return std.json.parseFromSlice(
        T,
        allocator,
        req_bytes[0..req_len],
        .{ .allocate = .alloc_always, .ignore_unknown_fields = false },
    ) catch |err| if (err == error.OutOfMemory) error.Oom else error.Invalid;
}

fn parse_rc(err: ParseError) i32 {
    comptime assert(rc_invalid < 0);
    comptime assert(rc_oom < 0);
    const code: i32 = switch (err) {
        error.Invalid => rc_invalid,
        error.Oom => rc_oom,
    };
    assert(code < 0);
    return code;
}

/// Zeroes the optional `{ptr, len}` output descriptor and hands it back for later publishing.
fn desc_begin(out_desc_ptr: ?[*]u32) ?[*]u32 {
    const od = out_desc_ptr orelse return null;
    od[0] = 0;
    od[1] = 0;
    return od;
}

/// Borrowed `api.Source` copies of a request's modules; caller frees with `allocator`.
fn alloc_sources(modules: []const WasmModuleReq) ParseError![]api.Source {
    if (modules.len > api.max_workspace_modules) return error.Invalid;
    const mods = allocator.alloc(api.Source, modules.len) catch return error.Oom;
    for (modules, mods) |m, *dst| dst.* = .{ .name = m.name, .bytes = m.source };
    return mods;
}

fn workspace_of(req: anytype, mods: []const api.Source) api.Workspace {
    assert(mods.len == req.modules.len);
    assert(mods.len <= api.max_workspace_modules);
    const root: WasmModuleReq = if (@typeInfo(@TypeOf(req.root)) == .optional)
        req.root.?
    else
        req.root;
    return .{
        .root = .{ .name = root.name, .bytes = root.source },
        .modules = mods,
        .config = req.config,
    };
}

fn check_options(req: anytype) api.CheckOptions {
    assert(req.version == 1);
    return .{
        .check_deadlock = req.check_deadlock,
        .limits = .{
            .max_states = if (req.max_states == 0) null else req.max_states,
            .max_bytes = if (req.max_bytes == 0) null else req.max_bytes,
        },
    };
}

fn trace_options(req: anytype) api.TraceOptions {
    assert(req.version == 1);
    return .{
        .max_hidden_steps = req.max_hidden_steps,
        .require_all_actions = req.require_all_actions,
        .require_all_fields = req.require_all_fields,
        .check_invariants = req.check_invariants,
        .check_constraints = req.check_constraints,
        .max_bytes = if (req.max_bytes == 0) null else req.max_bytes,
    };
}

/// Executes one JSON v1 request (`op: "check"` or `"trace"`).
/// On `rc_ok` (0), writes `{result_ptr, result_len}` into `out_desc[0..2]` (caller frees via
/// `wasm_free`). On error (`< 0`), zeroes `out_desc[0..2]`.
export fn wasm_run_v1(
    req_ptr: ?[*]const u8,
    req_len: usize,
    out_desc_ptr: ?[*]u32,
) i32 {
    const out_desc = desc_begin(out_desc_ptr) orelse return rc_invalid;
    var parsed = parse_req(WasmRequestV1, req_ptr, req_len) catch |err| return parse_rc(err);
    defer parsed.deinit();
    return run_request(&parsed.value, out_desc);
}

fn run_request(req: *const WasmRequestV1, out_desc: [*]u32) i32 {
    assert(out_desc[0] == 0);
    assert(out_desc[1] == 0);
    if (req.version != 1 or req.root == null) return rc_invalid;
    const mods = alloc_sources(req.modules) catch |err| return parse_rc(err);
    defer allocator.free(mods);
    return run_op(req, .{ .ws = workspace_of(req, mods) }, out_desc);
}

/// Dispatches `req.op` on `target` and publishes the JSON result into `out_desc`.
fn run_op(req: anytype, target: Target, out_desc: [*]u32) i32 {
    assert(out_desc[0] == 0);
    assert(out_desc[1] == 0);
    if (req.version != 1) return rc_invalid;
    const json_bytes = if (std.mem.eql(u8, req.op, "check"))
        run_check(req, target)
    else if (std.mem.eql(u8, req.op, "trace"))
        run_trace(req, target)
    else if (std.mem.eql(u8, req.op, "observe"))
        run_observe(req, target)
    else if (std.mem.eql(u8, req.op, "metadata"))
        run_metadata(req, target)
    else
        return rc_invalid;
    const bytes = json_bytes catch |err| return map_err(err);
    assert(bytes.len > 0);
    return publish_desc(bytes, out_desc);
}

fn run_check(req: anytype, target: Target) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "check"));
    const opts = check_options(req);
    var res = switch (target) {
        .ws => |ws| try api.check(allocator, ws, opts),
        .model => |model| try model.check(opts),
    };
    defer res.deinit();
    return try api.formatCheckJson(allocator, &res);
}

fn run_metadata(req: anytype, target: Target) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "metadata"));
    switch (target) {
        .ws => |ws| switch (try api.metadata(allocator, ws)) {
            .ready => |m_in| {
                var meta = m_in;
                defer meta.deinit();
                return try api.formatMetadataJson(allocator, &meta);
            },
            .rejected => |d_in| {
                var diag = d_in;
                defer diag.deinit();
                return try api.formatDiagnosticJson(allocator, &diag);
            },
        },
        .model => |model| {
            var meta = try model.metadata();
            defer meta.deinit();
            return try api.formatMetadataJson(allocator, &meta);
        },
    }
}

fn run_trace(req: anytype, target: Target) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "trace"));
    const ndjson = req.ndjson orelse return error.InvalidOption;
    if (req.max_states != 0) return error.Unsupported;
    const opts = trace_options(req);
    var res = switch (target) {
        .ws => |ws| try api.validateTrace(allocator, ws, ndjson, opts),
        .model => |model| try model.validateTrace(ndjson, opts),
    };
    defer res.deinit();
    return try api.formatTraceJson(allocator, &res);
}

fn observe_options(req: anytype) api.ObserveOptions {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "observe"));
    return .{
        .base_schema = req.schema,
        .loggable_fields = req.loggable_fields,
        .on_change = req.on_change,
        .max_add = req.max_add,
        .keep_actions = req.keep_actions,
        .max_hidden_steps = req.max_hidden_steps,
        .check_invariants = req.check_invariants,
        .check_constraints = req.check_constraints,
        .max_bytes = if (req.max_bytes == 0) null else req.max_bytes,
    };
}

fn run_observe(req: anytype, target: Target) api.Error![]u8 {
    assert(req.version == 1);
    assert(std.mem.eql(u8, req.op, "observe"));
    if (req.max_states != 0) return error.Unsupported;
    const opts = observe_options(req);
    var res = switch (target) {
        .ws => |ws| try api.observe(
            allocator,
            ws,
            req.bad_traces,
            req.bad_labels,
            req.legal_traces,
            opts,
        ),
        .model => |model| try model.observe(
            req.bad_traces,
            req.bad_labels,
            req.legal_traces,
            opts,
        ),
    };
    defer res.deinit();
    return try api.formatObserveJson(allocator, &res);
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
    const out_desc = desc_begin(out_desc_ptr);
    const out_handle = out_handle_ptr orelse return rc_invalid;
    out_handle.* = 0;
    var parsed = parse_req(WasmPrepareReqV1, req_ptr, req_len) catch |err| return parse_rc(err);
    defer parsed.deinit();
    return prepare_request(&parsed.value, out_handle, out_desc);
}

fn prepare_request(
    req: *const WasmPrepareReqV1,
    out_handle: *u32,
    out_desc_ptr: ?[*]u32,
) i32 {
    assert(out_handle.* == 0);
    if (req.version != 1) return rc_invalid;
    const mods = alloc_sources(req.modules) catch |err| return parse_rc(err);
    defer allocator.free(mods);
    const prep = api.prepare(allocator, workspace_of(req, mods)) catch |err| return map_err(err);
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
    const out_desc = desc_begin(out_desc_ptr) orelse return rc_invalid;
    if (handle_u32 == 0) return rc_invalid;
    var parsed = parse_req(WasmModelRunReqV1, req_ptr, req_len) catch |err| return parse_rc(err);
    defer parsed.deinit();
    if (parsed.value.root != null or parsed.value.modules.len != 0 or parsed.value.config != null) {
        return rc_invalid;
    }
    const model: *api.Model = @ptrFromInt(@as(usize, handle_u32));
    return run_op(&parsed.value, .{ .model = model }, out_desc);
}

/// Frees a prepared model handle returned by `wasm_prepare_v1` (`0` is a no-op).
export fn wasm_model_free_v1(handle_u32: u32) i32 {
    assert(api.abi_version == 1);
    if (handle_u32 == 0) return rc_ok;
    const model: *api.Model = @ptrFromInt(@as(usize, handle_u32));
    assert(handle_u32 != 0);
    model.tryDeinit() catch |err| return map_err(err);
    return rc_ok;
}

/// Compiles a prepared model's `gpu_ir` to a dynamic WebAssembly module.
/// Writes module byte length and export count to `out_len`/`out_n_fns`, returning the
/// linear-memory byte pointer (owned by the model) or `0` on decline/error.
export fn wasm_model_jit_compile_v1(
    handle: u32,
    check_deadlock: u32,
    out_len: *u32,
    out_n_fns: *u32,
) u32 {
    assert(api.abi_version == 1);
    out_len.* = 0;
    out_n_fns.* = 0;
    if (handle == 0) return 0;
    const model: *api.Model = @ptrFromInt(@as(usize, handle));
    // C-ABI boundary: `0` signals decline/error; `maxInt(u32)` in `out_n_fns` marks `error.Busy`.
    const info = (model.prepareWasmJit(check_deadlock != 0) catch |err| switch (err) {
        error.Busy => {
            out_n_fns.* = std.math.maxInt(u32);
            return 0;
        },
        else => return 0,
    }) orelse return 0;
    const addr = @intFromPtr(info.bytes.ptr);
    if (addr == 0 or addr > std.math.maxInt(u32) or info.bytes.len > std.math.maxInt(u32)) {
        return 0;
    }
    if (info.bytes.len == 0 or info.n_exports == 0) return 0;
    out_len.* = @intCast(info.bytes.len);
    out_n_fns.* = info.n_exports;
    return @intCast(addr);
}

/// Attaches instantiated dynamic WASM table slots to a prepared model (`1` = ok, `0` = fail).
export fn wasm_model_attach_jit_v1(handle: u32, slots_ptr: u32, n_slots: u32) u32 {
    assert(api.abi_version == 1);
    if (handle == 0 or slots_ptr == 0 or n_slots == 0) return 0;
    if (slots_ptr % @alignOf(u32) != 0) return 0;
    const model: *api.Model = @ptrFromInt(@as(usize, handle));
    const ptr: [*]const u32 = @ptrFromInt(@as(usize, slots_ptr));
    const ok = model.attachWasmJit(ptr[0..n_slots]) catch return 0;
    return @intFromBool(ok);
}

fn parse_session_opts(req_ptr: ?[*]const u8, req_len: usize) union(enum) {
    ok: api.TraceOptions,
    err: i32,
} {
    comptime assert(buffer_max > 0);
    if (req_len == 0) return .{ .ok = .{} };
    var parsed = parse_req(WasmSessionCreateReqV1, req_ptr, req_len) catch |err| {
        return .{ .err = parse_rc(err) };
    };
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

fn session_push_fast_into(sess: *api.TraceSession, obs_json: []const u8, out_buf: [*]u32) i32 {
    assert(out_buf[0] == 0);
    assert(obs_json.len <= buffer_max);
    var res = sess.push(obs_json) catch |err| return map_err(err);
    defer res.deinit();
    if (res.status == .ok) {
        out_buf[0] = 0;
        out_buf[1] = res.step;
        out_buf[2] = res.candidates;
        out_buf[3] = res.hidden_steps_used;
        out_buf[4] = res.stutter_count;
        return rc_ok;
    }
    const bytes = api.formatStepJson(allocator, &res) catch return rc_oom;
    assert(bytes.len > 0);
    out_buf[0] = 1;
    return publish_desc(bytes, out_buf + 1);
}

/// Binary ok-path fast push for online trace sessions (`out_buf[0..5]`).
/// When `out_buf[0] == 0`, ok step fields live in `out_buf[1..5]`
/// (`{step, candidates, hidden_steps_used, stutter_count}`) with zero JSON allocation.
/// When `out_buf[0] == 1`, a full JSON error/divergence descriptor lives in `out_buf[1..3]`
/// (`{json_ptr, json_len}`, caller frees via `wasm_free`).
export fn wasm_session_push_fast_v1(
    session_handle: u32,
    obs_ptr: ?[*]const u8,
    obs_len: usize,
    out_buf_ptr: ?[*]u32,
) i32 {
    const out_buf = out_buf_ptr orelse return rc_invalid;
    @memset(out_buf[0..5], 0);
    if (session_handle == 0 or obs_len > buffer_max) return rc_invalid;
    if (obs_len > 0 and obs_ptr == null) return rc_invalid;
    const obs_slice: []const u8 = if (obs_len == 0) "" else obs_ptr.?[0..obs_len];
    const sess: *api.TraceSession = @ptrFromInt(@as(usize, session_handle));
    return session_push_fast_into(sess, obs_slice, out_buf);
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
    comptime assert(rc_ok == 0);
    comptime assert(rc_busy < 0);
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
    comptime assert(rc_invalid < 0);
    comptime assert(rc_oom < 0);
    comptime assert(rc_unsupported < 0);
    comptime assert(rc_busy < 0);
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
    const mods = try alloc_sources(req_check.modules);
    defer allocator.free(mods);
    const ws = workspace_of(&req_check, mods);
    const chk_json = try run_check(&req_check, .{ .ws = ws });
    defer allocator.free(chk_json);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"schema_version\":1") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"status\":\"invariant\"") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"violated_name\":\"Safe\"") != null);
    try testing.expect(std.mem.indexOf(u8, chk_json, "\"trace_itf\":{\"#meta\":") != null);

    var req = req_check;
    req.op = "metadata";
    const meta_json = try run_metadata(&req, .{ .ws = ws });
    defer allocator.free(meta_json);
    for ([_][]const u8{
        "\"kind\":\"metadata\"",
        "\"module\":\"Main\"",
        "\"variables\":[\"x\"]",
        "\"invariants\":[\"Safe\"]",
    }) |needle| {
        try testing.expect(std.mem.indexOf(u8, meta_json, needle) != null);
    }

    req.op = "trace";
    req.ndjson = "{\"x\":0}\n{\"x\":1}\n";
    const tr_json = try run_trace(&req, .{ .ws = ws });
    defer allocator.free(tr_json);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"status\":\"ok\"") != null);
    try testing.expect(std.mem.indexOf(u8, tr_json, "\"states_matched\":2") != null);
}

test "wasm_core: online session helpers parse options, step, diverge, finish, and reset" {
    try testing.expectEqual(rc_ok, wasm_model_free_v1(0));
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
    try testing.expectError(error.Busy, model.tryDeinit());
    try testing.expectEqual(rc_busy, map_err(error.Busy));
    defer allocator.free(fin);
    try testing.expect(std.mem.indexOf(u8, fin, "\"status\":\"coverage_failed\"") != null);

    try sess.reset();
    const ok0 = try session_push_json(sess, "{\"x\":0}");
    defer allocator.free(ok0);
    const bad = try session_push_json(sess, "{\"x\":77}");
    defer allocator.free(bad);
    try testing.expect(std.mem.indexOf(u8, bad, "\"status\":\"diverged\"") != null);
    try testing.expect(std.mem.indexOf(u8, bad, "\"diffs\":[{") != null);

    // Binary ok-path fast ABI: ok writes 5 u32s with zero JSON; divergence emits full JSON.
    try sess.reset();
    var fast_buf: [5]u32 = @splat(0);
    try testing.expectEqual(rc_ok, session_push_fast_into(sess, "{\"x\":0}", &fast_buf));
    try testing.expectEqual(@as(u32, 0), fast_buf[0]);
    try testing.expectEqual(@as(u32, 1), fast_buf[1]);
    try testing.expect(fast_buf[2] >= 1);
    fast_buf = @splat(0);
    try testing.expectEqual(rc_ok, session_push_fast_into(sess, "{\"x\":2}", &fast_buf));
    try testing.expectEqual(@as(u32, 0), fast_buf[0]);
    try testing.expectEqual(@as(u32, 2), fast_buf[1]);
    try testing.expectEqual(@as(u32, 1), fast_buf[3]);
    if (builtin.target.cpu.arch == .wasm32) {
        fast_buf = @splat(0);
        try testing.expectEqual(rc_ok, session_push_fast_into(sess, "{\"x\":99}", &fast_buf));
        try testing.expectEqual(@as(u32, 1), fast_buf[0]);
        const jptr: [*]u8 = @ptrFromInt(fast_buf[1]);
        defer allocator.free(jptr[0..fast_buf[2]]);
        try testing.expect(std.mem.indexOf(u8, jptr[0..fast_buf[2]], "\"diverged\"") != null);
    }
}

test "wasm_core: observe op detects ambiguity and synthesizes minimal loggable field" {
    const tla =
        \\---- MODULE WObs ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, ghost
        \\Init == x = 0 /\ y = 0 /\ ghost = 0
        \\Next == x < 2 /\ x' = x + 1 /\ y' = x' /\ ghost' = x'
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    const bad_tr = [_][]const u8{
        "{\"x\":0,\"y\":0,\"ghost\":0}\n{\"x\":1,\"y\":9,\"ghost\":9}\n",
    };
    const legal_tr = [_][]const u8{
        "{\"x\":0,\"y\":0,\"ghost\":0}\n{\"x\":1,\"y\":1,\"ghost\":1}\n",
    };
    const base = [_][]const u8{"x"};
    const allow = [_][]const u8{ "x", "y" };
    const req: WasmRequestV1 = .{
        .op = "observe",
        .root = .{ .name = "WObs", .source = tla },
        .config = cfg,
        .schema = &base,
        .loggable_fields = &allow,
        .bad_traces = &bad_tr,
        .legal_traces = &legal_tr,
    };
    const ws: api.Workspace = .{ .root = .{ .name = "WObs", .bytes = tla }, .config = cfg };
    const out_json = try run_observe(&req, .{ .ws = ws });
    defer allocator.free(out_json);
    try testing.expect(std.mem.indexOf(u8, out_json, "\"kind\":\"observe\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_json, "\"status\":\"ambiguous_fixable\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_json, "\"minimal_field_sets\":[[\"y\"]]") != null);
}
