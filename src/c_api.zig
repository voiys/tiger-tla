//! C ABI entry point: `tiger_tla_check_buffers` (see `include/tiger_tla.h`).
//!
//! Every pointer, length, mode and worker count is validated before any work is done; invalid
//! arguments return a negative code and, whenever `out_result` is writable, a zeroed result with
//! `status = runtime_error`, `exit_code = 255` and a NUL-terminated `error_message`.

const std = @import("std");
const assert = std.debug.assert;
const api = @import("tiger_tla");
const internal = @import("tiger_tla_internal");
const types = internal.types;
const pipeline = internal.pipeline;
const trace = internal.trace;

/// Embedded C static libraries must not clobber the host runtime's per-thread `sigaltstack`
/// (e.g. AddressSanitizer or C/C++ signal handlers) or bloat host TLS by 256 KiB per thread.
pub const std_options: std.Options = .{
    .signal_stack_size = null,
};

/// Embedded C static libraries must not pull `std.Io.Threaded` (or libc network symbols).
pub const std_options_debug_io: std.Io = .failing;

/// Mirrors `tiger_tla_c_result_t`.
pub const TigerTlaCResult = extern struct {
    status: u8,
    exit_code: u8,
    used_bitpack: u8,
    tier_mismatch: u8,
    depth: u32,
    generated: u64,
    distinct: u64,
    init_generated: u64,
    init_distinct: u64,
    violated_name: [128]u8,
    error_message: [256]u8,
};

comptime {
    assert(@offsetOf(TigerTlaCResult, "status") == 0);
    assert(@offsetOf(TigerTlaCResult, "tier_mismatch") == 3);
    assert(@offsetOf(TigerTlaCResult, "depth") == 4);
    assert(@offsetOf(TigerTlaCResult, "generated") == 8);
    assert(@offsetOf(TigerTlaCResult, "init_distinct") == 32);
    assert(@offsetOf(TigerTlaCResult, "violated_name") == 40);
    assert(@offsetOf(TigerTlaCResult, "error_message") == 168);
    assert(@sizeOf(TigerTlaCResult) == 424);
}

/// Mirrors `tiger_tla_trace_result_t`.
pub const TigerTlaTraceResult = extern struct {
    status: u8,
    exit_code: u8,
    reserved: [2]u8,
    lines_processed: u32,
    states_matched: u32,
    hidden_steps_used: u32,
    stutter_count: u32,
    diverged_line: u32,
    violated_invariant: [128]u8,
    message: [256]u8,
};

comptime {
    assert(@offsetOf(TigerTlaTraceResult, "status") == 0);
    assert(@offsetOf(TigerTlaTraceResult, "lines_processed") == 4);
    assert(@offsetOf(TigerTlaTraceResult, "diverged_line") == 20);
    assert(@offsetOf(TigerTlaTraceResult, "violated_invariant") == 24);
    assert(@offsetOf(TigerTlaTraceResult, "message") == 152);
    assert(@sizeOf(TigerTlaTraceResult) == 408);
}

pub const trace_flag_require_all_actions: u32 = 0x01;
pub const trace_flag_require_all_fields: u32 = 0x02;
pub const trace_flag_skip_invariants: u32 = 0x04;
pub const trace_flag_skip_constraints: u32 = 0x08;
pub const trace_flags_mask: u32 = 0x0f;
pub const trace_hidden_steps_max: u32 = 1024;
pub const rc_bad_trace_args: c_int = -5;

/// The check ran; `out_result` holds its outcome.
pub const rc_ok: c_int = 0;
/// `out_result` is null: nothing could be reported.
pub const rc_null_result: c_int = -1;
/// A spec/config pointer is null with a non-zero length, the spec is empty, or a buffer is too big.
pub const rc_bad_buffer: c_int = -2;
/// `mode_flags` is not one of `tiger_tla_mode_t` (or sets reserved bits).
pub const rc_bad_mode: c_int = -3;
/// `workers` exceeds `workers_max` (0 means one worker per core).
pub const rc_bad_workers: c_int = -4;

pub const buffer_len_max: usize = 1 << 30;
pub const workers_max: u32 = 1024;
const mode_mask: u32 = 0xff;

comptime {
    assert(buffer_len_max <= std.math.maxInt(u32));
    assert(@backingInt(types.TierMode.compare_tiers) == 3);
    assert(workers_max >= 1);
}

pub const Request = struct {
    tla: []const u8,
    cfg: []const u8,
    mode: types.TierMode,
    workers: u32,
    auto_workers: bool,
};

const Rejection = struct {
    code: c_int,
    message: []const u8,
};

/// Copies `src` into `dst` as a NUL-terminated C string, truncating when needed.
fn copy_cstr(dst: []u8, src: []const u8) void {
    assert(dst.len > 0);
    assert(src.len < std.math.maxInt(u32));
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
    @memset(dst[n..], 0);
    assert(dst[dst.len - 1] == 0);
}

fn mode_from_flags(mode_flags: u32) ?types.TierMode {
    comptime assert(mode_mask == 0xff);
    if (mode_flags & ~mode_mask != 0) return null;
    const mode = mode_flags & mode_mask;
    if (mode > @backingInt(types.TierMode.compare_tiers)) return null;
    const tier: types.TierMode = @fromBackingInt(@intCast(mode));
    assert(@backingInt(tier) == mode);
    return tier;
}

fn buffer(ptr: ?[*]const u8, len: usize, required: bool) ?[]const u8 {
    comptime assert(buffer_len_max > 0);
    if (len > buffer_len_max) return null;
    const p = ptr orelse return if (len == 0 and !required) "" else null;
    if (required and len == 0) return null;
    const slice = p[0..len];
    assert(slice.len <= buffer_len_max);
    assert(!required or slice.len > 0);
    return slice;
}

/// Validates the raw C arguments into a `Request`, or names why they are rejected.
pub fn validate(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    mode_flags: u32,
    workers: u32,
) union(enum) { ok: Request, rejected: Rejection } {
    comptime assert(buffer_len_max > 0);
    comptime assert(workers_max > 0);
    const tla = buffer(tla_ptr, tla_len, true) orelse return .{ .rejected = .{
        .code = rc_bad_buffer,
        .message = "invalid TLA+ buffer: null, empty, or larger than 1 GiB",
    } };
    const cfg = buffer(cfg_ptr, cfg_len, false) orelse return .{ .rejected = .{
        .code = rc_bad_buffer,
        .message = "invalid config buffer: null with a non-zero length, or larger than 1 GiB",
    } };
    const mode = mode_from_flags(mode_flags) orelse return .{ .rejected = .{
        .code = rc_bad_mode,
        .message = "invalid mode_flags: expected a tiger_tla_mode_t value (0..3)",
    } };
    if (workers > workers_max) return .{ .rejected = .{
        .code = rc_bad_workers,
        .message = "invalid workers: expected 0 (auto) up to 1024",
    } };
    return .{ .ok = .{
        .tla = tla,
        .cfg = cfg,
        .mode = mode,
        .workers = if (workers == 0) 1 else workers,
        .auto_workers = workers == 0,
    } };
}

fn reject(out: *TigerTlaCResult, rejection: Rejection) c_int {
    assert(rejection.code < 0);
    assert(rejection.message.len > 0);
    out.* = std.mem.zeroes(TigerTlaCResult);
    out.status = @backingInt(types.CheckStatus.runtime_error);
    out.exit_code = types.CheckStatus.runtime_error.exit_code();
    copy_cstr(&out.error_message, rejection.message);
    return rejection.code;
}

/// Copies a `CheckResult` into the C result struct.
pub fn fill_result(out: *TigerTlaCResult, res: *const types.CheckResult) void {
    assert(res.distinct <= res.generated or res.generated == 0);
    assert(res.init_distinct <= res.init_generated or res.init_generated == 0);
    out.* = std.mem.zeroes(TigerTlaCResult);
    out.status = @backingInt(res.status);
    out.exit_code = res.exit_code();
    out.used_bitpack = @intFromBool(res.used_bitpack);
    out.depth = res.depth;
    out.generated = res.generated;
    out.distinct = res.distinct;
    out.init_generated = res.init_generated;
    out.init_distinct = res.init_distinct;
    copy_cstr(&out.violated_name, res.violated_name orelse "");
    copy_cstr(&out.error_message, res.message orelse "");
}

/// Runs the checking pipeline. Returns `rc_ok` whenever the check ran, whatever the spec's
/// outcome (a violation, a parse or config error and a runtime error are all results).
fn run_engine(request: *const Request, out: *TigerTlaCResult) c_int {
    assert(request.tla.len > 0);
    assert(request.workers >= 1);
    const gpa = std.heap.smp_allocator;
    const opts: types.CheckOptions = .{
        .workers = request.workers,
        .auto_workers = request.auto_workers,
        .tier_mode = request.mode,
    };
    const cfg: ?[]const u8 = if (request.cfg.len == 0) null else request.cfg;
    var outcome = pipeline.check_buffers_outcome(gpa, .failing, request.tla, cfg, opts);
    defer outcome.result.deinit(gpa);
    fill_result(out, &outcome.result);
    out.tier_mismatch = @intFromBool(outcome.tier_mismatch);
    if (outcome.tier_mismatch) assert(outcome.result.status == .runtime_error);
    return rc_ok;
}

export fn tiger_tla_check_buffers(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    mode_flags: u32,
    workers: u32,
    out_result: ?*TigerTlaCResult,
) c_int {
    const out = out_result orelse return rc_null_result;
    const rc = switch (validate(tla_ptr, tla_len, cfg_ptr, cfg_len, mode_flags, workers)) {
        .rejected => |r| reject(out, r),
        .ok => |request| run_engine(&request, out),
    };
    assert(out.error_message[out.error_message.len - 1] == 0);
    assert(out.violated_name[out.violated_name.len - 1] == 0);
    return rc;
}

const TraceRequest = struct {
    tla: []const u8,
    cfg: []const u8,
    ndjson: []const u8,
    opts: trace.TraceOptions,
};

fn validate_trace_args(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    ndjson_ptr: ?[*]const u8,
    ndjson_len: usize,
    max_hidden_steps: u32,
    flags: u32,
) union(enum) { ok: TraceRequest, rejected: Rejection } {
    assert(trace_hidden_steps_max == 1024);
    assert(trace_flags_mask == 0x0f);
    const tla = buffer(tla_ptr, tla_len, true) orelse return .{ .rejected = .{
        .code = rc_bad_buffer,
        .message = "invalid TLA+ buffer: null, empty, or larger than 1 GiB",
    } };
    const cfg = buffer(cfg_ptr, cfg_len, false) orelse return .{ .rejected = .{
        .code = rc_bad_buffer,
        .message = "invalid config buffer: null with a non-zero length, or larger than 1 GiB",
    } };
    const ndjson = buffer(ndjson_ptr, ndjson_len, false) orelse return .{ .rejected = .{
        .code = rc_bad_buffer,
        .message = "invalid NDJSON buffer: null with a non-zero length, or larger than 1 GiB",
    } };
    if (max_hidden_steps > trace_hidden_steps_max or (flags & ~trace_flags_mask) != 0) {
        return .{ .rejected = .{
            .code = rc_bad_trace_args,
            .message = "invalid trace options: bad flags or max_hidden_steps > 1024",
        } };
    }
    return .{ .ok = .{
        .tla = tla,
        .cfg = cfg,
        .ndjson = ndjson,
        .opts = .{
            .max_hidden_steps = max_hidden_steps,
            .require_all_actions = (flags & trace_flag_require_all_actions) != 0,
            .require_all_fields = (flags & trace_flag_require_all_fields) != 0,
            .check_invariants = (flags & trace_flag_skip_invariants) == 0,
            .check_constraints = (flags & trace_flag_skip_constraints) == 0,
        },
    } };
}

fn reject_trace(out: *TigerTlaTraceResult, rejection: Rejection) c_int {
    assert(rejection.code < 0);
    assert(rejection.message.len > 0);
    out.* = std.mem.zeroes(TigerTlaTraceResult);
    out.status = @backingInt(trace.TraceStatus.runtime_error);
    out.exit_code = trace.exit_runtime_error;
    copy_cstr(&out.message, rejection.message);
    return rejection.code;
}

pub fn fill_trace_result(out: *TigerTlaTraceResult, res: *const trace.TraceResult) void {
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    assert((res.exit_code == 0) == (res.status == .ok));
    out.* = std.mem.zeroes(TigerTlaTraceResult);
    out.status = @backingInt(res.status);
    out.exit_code = res.exit_code;
    out.lines_processed = res.lines_processed;
    out.states_matched = res.states_matched;
    out.hidden_steps_used = res.hidden_steps_used;
    out.stutter_count = res.stutter_count;
    out.diverged_line = res.diverged_line;
    copy_cstr(&out.violated_invariant, res.violated_invariant orelse "");
    copy_cstr(&out.message, res.message orelse "");
}

fn run_trace_engine(req: *const TraceRequest, out: *TigerTlaTraceResult) c_int {
    assert(req.tla.len > 0);
    assert(req.opts.max_hidden_steps <= trace_hidden_steps_max);
    const gpa = std.heap.smp_allocator;
    const cfg: ?[]const u8 = if (req.cfg.len == 0) null else req.cfg;
    var res = trace.validate_ndjson(gpa, .failing, req.tla, cfg, req.ndjson, req.opts);
    defer res.deinit(gpa);
    fill_trace_result(out, &res);
    return rc_ok;
}

export fn tiger_tla_validate_trace(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    ndjson_ptr: ?[*]const u8,
    ndjson_len: usize,
    max_hidden_steps: u32,
    flags: u32,
    out_result: ?*TigerTlaTraceResult,
) c_int {
    const out = out_result orelse return rc_null_result;
    const rc = switch (validate_trace_args(
        tla_ptr,
        tla_len,
        cfg_ptr,
        cfg_len,
        ndjson_ptr,
        ndjson_len,
        max_hidden_steps,
        flags,
    )) {
        .rejected => |r| reject_trace(out, r),
        .ok => |req| run_trace_engine(&req, out),
    };
    assert(out.message[out.message.len - 1] == 0);
    assert(out.violated_invariant[out.violated_invariant.len - 1] == 0);
    return rc;
}

// ==================================================================== Versioned C ABI v1

pub const v1_rejected: i32 = 1;
pub const v1_ok: i32 = 0;
pub const v1_invalid: i32 = -1;
pub const v1_oom: i32 = -2;
pub const v1_unsupported: i32 = -3;
pub const v1_busy: i32 = -4;

pub const v1_flag_no_deadlock: u32 = 0x01;
pub const v1_flag_require_all_actions: u32 = 0x02;
pub const v1_flag_require_all_fields: u32 = 0x04;
pub const v1_flag_skip_invariants: u32 = 0x08;
pub const v1_flag_skip_constraints: u32 = 0x10;
const v1_check_flags_mask: u32 = v1_flag_no_deadlock;
const v1_trace_flags_mask: u32 = v1_flag_require_all_actions | v1_flag_require_all_fields |
    v1_flag_skip_invariants | v1_flag_skip_constraints;

pub const TigerTlaBytesV1 = extern struct {
    ptr: ?[*]const u8 = null,
    len: usize = 0,
};

pub const TigerTlaModuleV1 = extern struct {
    name: TigerTlaBytesV1 = .{},
    source: TigerTlaBytesV1 = .{},
};

pub const TigerTlaOptionsV1 = extern struct {
    struct_size: u32 = @sizeOf(TigerTlaOptionsV1),
    flags: u32 = 0,
    max_states: u64 = 0,
    max_bytes: u64 = 0,
    max_hidden_steps: u32 = 0,
    reserved: u32 = 0,
};

pub const TigerTlaWorkspaceV1 = extern struct {
    struct_size: u32 = @sizeOf(TigerTlaWorkspaceV1),
    reserved: u32 = 0,
    root: TigerTlaModuleV1 = .{},
    config: TigerTlaBytesV1 = .{},
    modules: ?[*]const TigerTlaModuleV1 = null,
    module_count: usize = 0,
};

pub const TigerTlaResultV1 = opaque {};
pub const TigerTlaModelV1 = opaque {};
pub const TigerTlaControlV1 = opaque {};
pub const TigerTlaSessionV1 = opaque {};

const ResultHandleV1 = struct {
    gpa: std.mem.Allocator,
    json_bytes: []u8,
};

const ControlHandleV1 = struct {
    gpa: std.mem.Allocator,
    ctrl: api.Control = .{},
};

fn map_api_error_v1(err: api.Error) i32 {
    comptime assert(v1_invalid < 0);
    comptime assert(v1_busy < 0);
    const code: i32 = switch (err) {
        error.OutOfMemory => v1_oom,
        error.Unsupported => v1_unsupported,
        error.InvalidOption => v1_invalid,
        error.Busy => v1_busy,
    };
    assert(code < 0);
    return code;
}

comptime {
    assert(@sizeOf(TigerTlaOptionsV1) == 32);
    assert(@offsetOf(TigerTlaOptionsV1, "max_states") == 8);
    assert(@offsetOf(TigerTlaOptionsV1, "max_bytes") == 16);
    assert(@offsetOf(TigerTlaWorkspaceV1, "root") == 8);
}

fn c_allocator() std.mem.Allocator {
    comptime assert(api.abi_version == 1);
    const alloc = if (@import("builtin").is_test) std.testing.allocator else std.heap.smp_allocator;
    return alloc;
}

fn bytes_slice(b: TigerTlaBytesV1, required: bool) ?[]const u8 {
    comptime assert(buffer_len_max > 0);
    if (b.len > buffer_len_max) return null;
    const p = b.ptr orelse return if (b.len == 0 and !required) "" else null;
    if (required and b.len == 0) return null;
    const s = p[0..b.len];
    assert(s.len <= buffer_len_max);
    return s;
}

const ParsedWorkspaceV1 = struct {
    ws: api.Workspace,
    mods_owned: []api.Source,

    fn deinit(self: *ParsedWorkspaceV1, gpa: std.mem.Allocator) void {
        assert(self.ws.modules.len == self.mods_owned.len);
        assert(self.mods_owned.len <= api.max_workspace_modules);
        if (self.mods_owned.len > 0) gpa.free(self.mods_owned);
        self.* = undefined;
    }
};

fn parse_workspace_v1(
    gpa: std.mem.Allocator,
    ws_ptr: ?*const TigerTlaWorkspaceV1,
) union(enum) { ok: ParsedWorkspaceV1, err: i32 } {
    const raw = ws_ptr orelse return .{ .err = v1_invalid };
    if (raw.struct_size != @sizeOf(TigerTlaWorkspaceV1) or raw.reserved != 0) {
        return .{ .err = v1_invalid };
    }
    const root_name = bytes_slice(raw.root.name, false) orelse return .{ .err = v1_invalid };
    const root_src = bytes_slice(raw.root.source, true) orelse return .{ .err = v1_invalid };
    const cfg_slice = bytes_slice(raw.config, false) orelse return .{ .err = v1_invalid };
    if (raw.module_count > api.max_workspace_modules) return .{ .err = v1_invalid };
    if (raw.module_count > 0 and raw.modules == null) return .{ .err = v1_invalid };
    const mods: []api.Source = if (raw.module_count == 0)
        &.{}
    else
        gpa.alloc(api.Source, raw.module_count) catch return .{ .err = v1_oom };
    errdefer if (mods.len > 0) gpa.free(mods);
    if (raw.module_count > 0) {
        const src_mods = raw.modules.?[0..raw.module_count];
        for (src_mods, mods) |m, *dst| {
            const mn = bytes_slice(m.name, true) orelse {
                gpa.free(mods);
                return .{ .err = v1_invalid };
            };
            const ms = bytes_slice(m.source, true) orelse {
                gpa.free(mods);
                return .{ .err = v1_invalid };
            };
            dst.* = .{ .name = mn, .bytes = ms };
        }
    }
    assert(mods.len == raw.module_count);
    assert(root_src.len > 0);
    return .{ .ok = .{
        .ws = .{
            .root = .{ .name = root_name, .bytes = root_src },
            .modules = mods,
            .config = if (cfg_slice.len == 0) null else cfg_slice,
        },
        .mods_owned = mods,
    } };
}

const CallModeV1 = enum { check, trace };

fn validate_options_v1(
    opt_ptr: ?*const TigerTlaOptionsV1,
    mode: CallModeV1,
) union(enum) { ok: TigerTlaOptionsV1, err: i32 } {
    const allowed_flags = if (mode == .check) v1_check_flags_mask else v1_trace_flags_mask;
    assert(allowed_flags != 0);
    const opt = opt_ptr orelse return .{ .ok = .{} };
    if (opt.struct_size != @sizeOf(TigerTlaOptionsV1) or opt.reserved != 0) {
        return .{ .err = v1_invalid };
    }
    if ((opt.flags & ~allowed_flags) != 0) return .{ .err = v1_invalid };
    if (opt.max_hidden_steps > trace_hidden_steps_max) return .{ .err = v1_invalid };
    if (mode == .check and opt.max_hidden_steps != 0) return .{ .err = v1_invalid };
    if (mode == .trace and opt.max_states != 0) return .{ .err = v1_unsupported };
    assert(opt.reserved == 0);
    assert(if (mode == .check) opt.max_hidden_steps == 0 else opt.max_states == 0);
    return .{ .ok = opt.* };
}

fn publish_json_handle(
    gpa: std.mem.Allocator,
    json_bytes: []u8,
    out: *?*TigerTlaResultV1,
) i32 {
    assert(json_bytes.len > 0);
    assert(out.* == null);
    const handle = gpa.create(ResultHandleV1) catch {
        gpa.free(json_bytes);
        return v1_oom;
    };
    handle.* = .{ .gpa = gpa, .json_bytes = json_bytes };
    out.* = @ptrCast(handle);
    return v1_ok;
}

fn check_options_v1(
    opt: TigerTlaOptionsV1,
    control: ?*const TigerTlaControlV1,
) api.CheckOptions {
    assert(opt.reserved == 0);
    assert(opt.max_hidden_steps == 0);
    return .{
        .check_deadlock = (opt.flags & v1_flag_no_deadlock) == 0,
        .limits = .{
            .max_states = if (opt.max_states == 0) null else opt.max_states,
            .max_bytes = if (opt.max_bytes == 0) null else opt.max_bytes,
        },
        .control = control_ref(control),
    };
}

fn begin_ws_call_v1(
    gpa: std.mem.Allocator,
    workspace: ?*const TigerTlaWorkspaceV1,
    options: ?*const TigerTlaOptionsV1,
    mode: CallModeV1,
) union(enum) { ok: struct { opt: TigerTlaOptionsV1, parsed: ParsedWorkspaceV1 }, err: i32 } {
    const opt = switch (validate_options_v1(options, mode)) {
        .ok => |o| o,
        .err => |code| return .{ .err = code },
    };
    const parsed = switch (parse_workspace_v1(gpa, workspace)) {
        .ok => |p| p,
        .err => |code| return .{ .err = code },
    };
    assert(parsed.ws.root.bytes.len > 0);
    assert(opt.reserved == 0);
    return .{ .ok = .{ .opt = opt, .parsed = parsed } };
}

fn begin_model_call_v1(
    model_ptr: ?*TigerTlaModelV1,
    options: ?*const TigerTlaOptionsV1,
    mode: CallModeV1,
) union(enum) { ok: struct { model: *api.Model, opt: TigerTlaOptionsV1 }, err: i32 } {
    const raw_model = model_ptr orelse return .{ .err = v1_invalid };
    const opt = switch (validate_options_v1(options, mode)) {
        .ok => |o| o,
        .err => |code| return .{ .err = code },
    };
    assert(opt.reserved == 0);
    assert(if (mode == .check) opt.max_hidden_steps == 0 else opt.max_states == 0);
    return .{ .ok = .{ .model = @ptrCast(raw_model), .opt = opt } };
}

fn publish_result_v1(
    gpa: std.mem.Allocator,
    res: anytype,
    out: *?*TigerTlaResultV1,
    comptime format_fn: anytype,
) i32 {
    assert(out.* == null);
    assert((res.exit_code == 0) == (res.status == .ok));
    const json_bytes = format_fn(gpa, res) catch return v1_oom;
    return publish_json_handle(gpa, json_bytes, out);
}

export fn tiger_tla_abi_version() u32 {
    comptime assert(api.abi_version == 1);
    assert(api.abi_version > 0);
    return api.abi_version;
}

export fn tiger_tla_check_v1(
    workspace: ?*const TigerTlaWorkspaceV1,
    options: ?*const TigerTlaOptionsV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = null;
    const gpa = c_allocator();
    var call = switch (begin_ws_call_v1(gpa, workspace, options, .check)) {
        .ok => |c| c,
        .err => |code| return code,
    };
    defer call.parsed.deinit(gpa);
    var res = api.check(gpa, call.parsed.ws, check_options_v1(call.opt, null)) catch |err| {
        return map_api_error_v1(err);
    };
    defer res.deinit();
    return publish_result_v1(gpa, &res, out, api.formatCheckJson);
}

export fn tiger_tla_validate_trace_v1(
    workspace: ?*const TigerTlaWorkspaceV1,
    options: ?*const TigerTlaOptionsV1,
    ndjson: TigerTlaBytesV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = null;
    const ndjson_slice = bytes_slice(ndjson, false) orelse return v1_invalid;
    const gpa = c_allocator();
    var call = switch (begin_ws_call_v1(gpa, workspace, options, .trace)) {
        .ok => |c| c,
        .err => |code| return code,
    };
    defer call.parsed.deinit(gpa);
    const trace_opts = trace_options_v1(call.opt, null);
    var res = api.validateTrace(gpa, call.parsed.ws, ndjson_slice, trace_opts) catch |err| {
        return map_api_error_v1(err);
    };
    defer res.deinit();
    return publish_result_v1(gpa, &res, out, api.formatTraceJson);
}

export fn tiger_tla_result_json_v1(
    result: ?*const TigerTlaResultV1,
    out_ptr: ?*TigerTlaBytesV1,
) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = .{};
    const res = result orelse return v1_invalid;
    const handle: *const ResultHandleV1 = @ptrCast(@alignCast(res));
    assert(handle.json_bytes.len > 0);
    assert(handle.json_bytes[0] == '{');
    out.* = .{ .ptr = handle.json_bytes.ptr, .len = handle.json_bytes.len };
    return v1_ok;
}

export fn tiger_tla_result_free_v1(result: ?*TigerTlaResultV1) void {
    const res = result orelse return;
    const handle: *ResultHandleV1 = @ptrCast(@alignCast(res));
    assert(handle.json_bytes.len > 0);
    assert(handle.json_bytes[0] == '{');
    const gpa = handle.gpa;
    gpa.free(handle.json_bytes);
    gpa.destroy(handle);
}

fn control_ref(control: ?*const TigerTlaControlV1) ?*const api.Control {
    comptime assert(@alignOf(ControlHandleV1) >= 1);
    const c = control orelse return null;
    const handle: *const ControlHandleV1 = @ptrCast(@alignCast(c));
    return &handle.ctrl;
}

export fn tiger_tla_prepare_v1(
    workspace: ?*const TigerTlaWorkspaceV1,
    out_model_ptr: ?*?*TigerTlaModelV1,
    out_diag_ptr: ?*?*TigerTlaResultV1,
) i32 {
    if (out_diag_ptr) |od| od.* = null;
    const out_model = out_model_ptr orelse return v1_invalid;
    out_model.* = null;
    const gpa = c_allocator();
    var parsed = switch (parse_workspace_v1(gpa, workspace)) {
        .ok => |p| p,
        .err => |code| return code,
    };
    defer parsed.deinit(gpa);
    const prep = api.prepare(gpa, parsed.ws) catch |err| return map_api_error_v1(err);
    switch (prep) {
        .ready => |model| {
            assert(out_model.* == null);
            out_model.* = @ptrCast(model);
            return v1_ok;
        },
        .rejected => |diag_in| {
            var diag = diag_in;
            defer diag.deinit();
            if (out_diag_ptr) |od| {
                const json_bytes = api.formatDiagnosticJson(gpa, &diag) catch return v1_oom;
                const pub_rc = publish_json_handle(gpa, json_bytes, od);
                if (pub_rc != v1_ok) return pub_rc;
            }
            return v1_rejected;
        },
    }
}

export fn tiger_tla_model_check_v1(
    model_ptr: ?*TigerTlaModelV1,
    options: ?*const TigerTlaOptionsV1,
    control: ?*const TigerTlaControlV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = null;
    const call = switch (begin_model_call_v1(model_ptr, options, .check)) {
        .ok => |c| c,
        .err => |code| return code,
    };
    var res = call.model.check(check_options_v1(call.opt, control)) catch |err| {
        return map_api_error_v1(err);
    };
    defer res.deinit();
    return publish_result_v1(c_allocator(), &res, out, api.formatCheckJson);
}

export fn tiger_tla_model_validate_trace_v1(
    model_ptr: ?*TigerTlaModelV1,
    options: ?*const TigerTlaOptionsV1,
    control: ?*const TigerTlaControlV1,
    ndjson: TigerTlaBytesV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = null;
    const ndjson_slice = bytes_slice(ndjson, false) orelse return v1_invalid;
    const call = switch (begin_model_call_v1(model_ptr, options, .trace)) {
        .ok => |c| c,
        .err => |code| return code,
    };
    const trace_opts = trace_options_v1(call.opt, control);
    var res = call.model.validateTrace(ndjson_slice, trace_opts) catch |err| {
        return map_api_error_v1(err);
    };
    defer res.deinit();
    return publish_result_v1(c_allocator(), &res, out, api.formatTraceJson);
}

export fn tiger_tla_model_free_v1(model_ptr: ?*TigerTlaModelV1) void {
    const raw = model_ptr orelse return;
    const model: *api.Model = @ptrCast(raw);
    model.deinit();
}

export fn tiger_tla_control_create_v1(out_ptr: ?*?*TigerTlaControlV1) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = null;
    const gpa = c_allocator();
    const handle = gpa.create(ControlHandleV1) catch return v1_oom;
    handle.* = .{ .gpa = gpa, .ctrl = .{} };
    assert(!handle.ctrl.isCancelled());
    out.* = @ptrCast(handle);
    return v1_ok;
}

export fn tiger_tla_control_cancel_v1(control: ?*TigerTlaControlV1) void {
    const c = control orelse return;
    const handle: *ControlHandleV1 = @ptrCast(@alignCast(c));
    handle.ctrl.cancel();
    assert(handle.ctrl.isCancelled());
}

export fn tiger_tla_control_reset_v1(control: ?*TigerTlaControlV1) void {
    const c = control orelse return;
    const handle: *ControlHandleV1 = @ptrCast(@alignCast(c));
    handle.ctrl.reset();
    assert(!handle.ctrl.isCancelled());
}

fn trace_options_v1(opt: TigerTlaOptionsV1, control: ?*const TigerTlaControlV1) api.TraceOptions {
    assert(opt.reserved == 0);
    assert(opt.max_hidden_steps <= trace_hidden_steps_max);
    return .{
        .max_hidden_steps = opt.max_hidden_steps,
        .require_all_actions = (opt.flags & v1_flag_require_all_actions) != 0,
        .require_all_fields = (opt.flags & v1_flag_require_all_fields) != 0,
        .check_invariants = (opt.flags & v1_flag_skip_invariants) == 0,
        .check_constraints = (opt.flags & v1_flag_skip_constraints) == 0,
        .max_bytes = if (opt.max_bytes == 0) null else opt.max_bytes,
        .control = control_ref(control),
    };
}

export fn tiger_tla_control_free_v1(control: ?*TigerTlaControlV1) void {
    const c = control orelse return;
    const handle: *ControlHandleV1 = @ptrCast(@alignCast(c));
    const gpa = handle.gpa;
    gpa.destroy(handle);
}

export fn tiger_tla_session_create_v1(
    model_ptr: ?*TigerTlaModelV1,
    options: ?*const TigerTlaOptionsV1,
    control: ?*const TigerTlaControlV1,
    out_session_ptr: ?*?*TigerTlaSessionV1,
) i32 {
    const out_session = out_session_ptr orelse return v1_invalid;
    out_session.* = null;
    const call = switch (begin_model_call_v1(model_ptr, options, .trace)) {
        .ok => |c| c,
        .err => |code| return code,
    };
    const sess = call.model.startTraceSession(trace_options_v1(call.opt, control)) catch |err| {
        return map_api_error_v1(err);
    };
    assert(out_session.* == null);
    out_session.* = @ptrCast(sess);
    assert(out_session.* != null);
    return v1_ok;
}

export fn tiger_tla_session_push_v1(
    session_ptr: ?*TigerTlaSessionV1,
    obs_json: TigerTlaBytesV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = null;
    const raw_sess = session_ptr orelse return v1_invalid;
    const obs_slice = bytes_slice(obs_json, false) orelse return v1_invalid;
    const sess: *api.TraceSession = @ptrCast(raw_sess);
    var res = sess.push(obs_slice) catch |err| return map_api_error_v1(err);
    defer res.deinit();
    const gpa = c_allocator();
    const json_bytes = api.formatStepJson(gpa, &res) catch return v1_oom;
    assert(json_bytes.len > 0);
    assert(json_bytes[0] == '{');
    return publish_json_handle(gpa, json_bytes, out);
}

export fn tiger_tla_session_finish_v1(
    session_ptr: ?*TigerTlaSessionV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32 {
    const out = out_ptr orelse return v1_invalid;
    out.* = null;
    const raw_sess = session_ptr orelse return v1_invalid;
    const sess: *api.TraceSession = @ptrCast(raw_sess);
    var res = sess.finish() catch |err| return map_api_error_v1(err);
    defer res.deinit();
    return publish_result_v1(c_allocator(), &res, out, api.formatTraceJson);
}

export fn tiger_tla_session_reset_v1(session_ptr: ?*TigerTlaSessionV1) i32 {
    comptime assert(v1_ok == 0);
    comptime assert(v1_busy < 0);
    const raw_sess = session_ptr orelse return v1_invalid;
    const sess: *api.TraceSession = @ptrCast(raw_sess);
    sess.reset() catch |err| return map_api_error_v1(err);
    return v1_ok;
}

export fn tiger_tla_session_free_v1(session_ptr: ?*TigerTlaSessionV1) void {
    const raw = session_ptr orelse return;
    const sess: *api.TraceSession = @ptrCast(raw);
    sess.deinit();
}

test {
    _ = @import("c_api_tests.zig");
}
