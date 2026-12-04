//! C ABI entry point: `tiger_tla_check_buffers` (see `include/tiger_tla.h`).
//!
//! Every pointer, length, mode and worker count is validated before any work is done; invalid
//! arguments return a negative code and, whenever `out_result` is writable, a zeroed result with
//! `status = runtime_error`, `exit_code = 255` and a NUL-terminated `error_message`.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla");
const types = tiger_tla.types;
const pipeline = tiger_tla.pipeline;
const trace = tiger_tla.trace;

/// Embedded C static libraries must not clobber the host runtime's per-thread `sigaltstack`
/// (e.g. AddressSanitizer or C/C++ signal handlers) or bloat host TLS by 256 KiB per thread.
pub const std_options: std.Options = .{
    .signal_stack_size = null,
};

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
    assert(@intFromEnum(types.TierMode.compare_tiers) == 3);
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
    if (mode > @intFromEnum(types.TierMode.compare_tiers)) return null;
    const tier: types.TierMode = @enumFromInt(mode);
    assert(@intFromEnum(tier) == mode);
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
    out.status = @intFromEnum(types.CheckStatus.runtime_error);
    out.exit_code = types.CheckStatus.runtime_error.exit_code();
    copy_cstr(&out.error_message, rejection.message);
    return rejection.code;
}

/// Copies a `CheckResult` into the C result struct.
pub fn fill_result(out: *TigerTlaCResult, res: *const types.CheckResult) void {
    assert(res.distinct <= res.generated or res.generated == 0);
    assert(res.init_distinct <= res.init_generated or res.init_generated == 0);
    out.* = std.mem.zeroes(TigerTlaCResult);
    out.status = @intFromEnum(res.status);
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
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const gpa = std.heap.smp_allocator;
    const opts: types.CheckOptions = .{
        .workers = request.workers,
        .auto_workers = request.auto_workers,
        .tier_mode = request.mode,
    };
    const cfg: ?[]const u8 = if (request.cfg.len == 0) null else request.cfg;
    var outcome = pipeline.check_buffers_outcome(gpa, io_threaded.io(), request.tla, cfg, opts);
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
    out.status = @intFromEnum(trace.TraceStatus.runtime_error);
    out.exit_code = trace.exit_runtime_error;
    copy_cstr(&out.message, rejection.message);
    return rejection.code;
}

pub fn fill_trace_result(out: *TigerTlaTraceResult, res: *const trace.TraceResult) void {
    assert(res.states_matched <= res.lines_processed or res.lines_processed == 0);
    assert((res.exit_code == 0) == (res.status == .ok));
    out.* = std.mem.zeroes(TigerTlaTraceResult);
    out.status = @intFromEnum(res.status);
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
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const gpa = std.heap.smp_allocator;
    const cfg: ?[]const u8 = if (req.cfg.len == 0) null else req.cfg;
    var res = trace.validate_ndjson(gpa, io_threaded.io(), req.tla, cfg, req.ndjson, req.opts);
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

// ---- tests ----

const testing = std.testing;

const spec_text = "---- MODULE M ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n";
const cfg_text = "INIT Init\nNEXT Next\n";

fn message_of(out: *const TigerTlaCResult) []const u8 {
    const text = std.mem.sliceTo(&out.error_message, 0);
    assert(text.len < out.error_message.len);
    assert(out.error_message[out.error_message.len - 1] == 0);
    return text;
}

fn call(
    tla: ?[*]const u8,
    tla_len: usize,
    cfg: ?[*]const u8,
    cfg_len: usize,
    mode: u32,
    workers: u32,
) struct {
    rc: c_int,
    out: TigerTlaCResult,
} {
    var out: TigerTlaCResult = undefined;
    @memset(std.mem.asBytes(&out), 0xAA);
    const rc = tiger_tla_check_buffers(tla, tla_len, cfg, cfg_len, mode, workers, &out);
    assert(rc <= 0);
    assert(out.error_message[out.error_message.len - 1] == 0);
    return .{ .rc = rc, .out = out };
}

test "c_api: null result pointer is rejected without writing" {
    const n = spec_text.len;
    const rc = tiger_tla_check_buffers(spec_text, n, cfg_text, cfg_text.len, 0, 1, null);
    try testing.expectEqual(rc_null_result, rc);
}

test "c_api: buffer boundary checks" {
    const null_spec = call(null, 10, cfg_text, cfg_text.len, 0, 1);
    try testing.expectEqual(rc_bad_buffer, null_spec.rc);
    try testing.expect(std.mem.startsWith(u8, message_of(&null_spec.out), "invalid TLA+ buffer"));
    try testing.expectEqual(@as(u8, 255), null_spec.out.exit_code);
    try testing.expectEqual(@as(u64, 0), null_spec.out.generated);
    try testing.expectEqual(rc_bad_buffer, call(spec_text, 0, cfg_text, cfg_text.len, 0, 1).rc);
    try testing.expectEqual(rc_bad_buffer, call(null, 0, cfg_text, cfg_text.len, 0, 1).rc);
    const big = call(spec_text, buffer_len_max + 1, cfg_text, cfg_text.len, 0, 1);
    try testing.expectEqual(rc_bad_buffer, big.rc);
    const null_cfg = call(spec_text, spec_text.len, null, 4, 0, 1);
    try testing.expectEqual(rc_bad_buffer, null_cfg.rc);
    try testing.expect(std.mem.startsWith(u8, message_of(&null_cfg.out), "invalid config buffer"));
    // A null config with zero length is a valid request; the check then reports TLC's config error.
    const no_cfg = call(spec_text, spec_text.len, null, 0, 0, 1);
    try testing.expectEqual(rc_ok, no_cfg.rc);
    try testing.expectEqual(@as(u8, 151), no_cfg.out.exit_code);
    try testing.expect(message_of(&no_cfg.out).len > 0);
}

test "c_api: mode and worker validation" {
    const tla: [*]const u8 = spec_text;
    const n = spec_text.len;
    try testing.expectEqual(rc_bad_mode, call(tla, n, cfg_text, cfg_text.len, 4, 1).rc);
    try testing.expectEqual(rc_bad_mode, call(tla, n, cfg_text, cfg_text.len, 0x100, 1).rc);
    try testing.expectEqual(rc_bad_workers, call(tla, n, cfg_text, cfg_text.len, 0, 1025).rc);
    for ([_]u32{ 0, 1, 2, 3 }) |mode| {
        const r = call(tla, n, cfg_text, cfg_text.len, mode, 0);
        try testing.expectEqual(rc_ok, r.rc);
        try testing.expectEqual(@as(u8, 0), r.out.tier_mismatch);
    }
    switch (validate(tla, n, cfg_text, cfg_text.len, 3, 0)) {
        .ok => |r| {
            try testing.expectEqual(types.TierMode.compare_tiers, r.mode);
            try testing.expect(r.auto_workers);
            try testing.expectEqual(@as(u32, 1), r.workers);
        },
        .rejected => return error.TestUnexpectedRejection,
    }
}

test "c_api: valid arguments run the real pipeline" {
    const r = call(spec_text, spec_text.len, cfg_text, cfg_text.len, 1, 4);
    try testing.expectEqual(rc_ok, r.rc);
    try testing.expectEqual(@intFromEnum(types.CheckStatus.ok), r.out.status);
    try testing.expectEqual(@as(u8, 0), r.out.exit_code);
    try testing.expectEqual(@as(u64, 2), r.out.generated);
    try testing.expectEqual(@as(u64, 1), r.out.distinct);
    try testing.expectEqual(@as(u64, 1), r.out.init_distinct);
    try testing.expectEqual(@as(u32, 1), r.out.depth);
    try testing.expectEqual(@as(u8, 0), r.out.violated_name[0]);
}

test "c_api: a violated invariant is a result, not a failure (rc 0, exit 12)" {
    const tla = "---- MODULE M ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\n" ++
        "Next == x < 3 /\\ x' = x + 1\nSmall == x < 2\n====\n";
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Small\n";
    const r = call(tla, tla.len, cfg, cfg.len, 0, 1);
    try testing.expectEqual(rc_ok, r.rc);
    try testing.expectEqual(@as(u8, 12), r.out.exit_code);
    try testing.expectEqualStrings("Small", std.mem.sliceTo(&r.out.violated_name, 0));
    try testing.expectEqual(@as(u64, 3), r.out.distinct);
    const bad = call("garbage", 7, cfg, cfg.len, 0, 1);
    try testing.expectEqual(rc_ok, bad.rc);
    try testing.expectEqual(@as(u8, 150), bad.out.exit_code);
}

test "c_api: fill_result copies counts and truncates strings" {
    var out: TigerTlaCResult = undefined;
    const long_name = "N" ** 200;
    const res: types.CheckResult = .{
        .status = .invariant,
        .violated_name = long_name,
        .generated = 10,
        .distinct = 7,
        .depth = 3,
        .init_generated = 2,
        .init_distinct = 1,
        .used_bitpack = true,
    };
    fill_result(&out, &res);
    try testing.expectEqual(@as(u8, 12), out.exit_code);
    try testing.expectEqual(@as(u8, 1), out.used_bitpack);
    try testing.expectEqual(@as(u64, 7), out.distinct);
    try testing.expectEqual(@as(u32, 3), out.depth);
    try testing.expectEqual(@as(usize, 127), std.mem.sliceTo(&out.violated_name, 0).len);
    try testing.expectEqual(@as(u8, 0), out.error_message[0]);
}

test "c_api: library disables Zig TLS signal stack and runs multi-worker general BFS cleanly" {
    try testing.expectEqual(@as(?u64, null), std_options.signal_stack_size);
    const tla =
        \\---- MODULE CApiPar ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x \in 0..7 /\ y \in 0..7
        \\Next == x' = (x + 1) % 8 /\ y' = (y + 1) % 8
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    const r1 = call(tla, tla.len, cfg, cfg.len, 1, 1);
    const r4 = call(tla, tla.len, cfg, cfg.len, 1, 4);
    try testing.expectEqual(rc_ok, r1.rc);
    try testing.expectEqual(rc_ok, r4.rc);
    try testing.expectEqual(r1.out.distinct, r4.out.distinct);
    try testing.expectEqual(@as(u64, 64), r4.out.distinct);
}

fn call_trace(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    ndjson_ptr: ?[*]const u8,
    ndjson_len: usize,
    max_hidden: u32,
    flags: u32,
) struct { rc: c_int, out: TigerTlaTraceResult } {
    assert(tla_len <= buffer_len_max);
    assert(cfg_len <= buffer_len_max);
    var out: TigerTlaTraceResult = undefined;
    const rc = tiger_tla_validate_trace(
        tla_ptr,
        tla_len,
        cfg_ptr,
        cfg_len,
        ndjson_ptr,
        ndjson_len,
        max_hidden,
        flags,
        &out,
    );
    return .{ .rc = rc, .out = out };
}

test "c_api: tiger_tla_validate_trace validates inputs, matching, divergence, and coverage" {
    const tla =
        \\---- MODULE CTrace ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Next == Inc \/ UNCHANGED x
        \\Inv == x <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const good = "{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n";
    try testing.expectEqual(
        rc_null_result,
        tiger_tla_validate_trace(tla, tla.len, cfg, cfg.len, good, good.len, 0, 0, null),
    );
    try testing.expectEqual(
        rc_bad_buffer,
        call_trace(null, 0, cfg, cfg.len, good, good.len, 0, 0).rc,
    );
    try testing.expectEqual(
        rc_bad_trace_args,
        call_trace(tla, tla.len, cfg, cfg.len, good, good.len, 2000, 0).rc,
    );
    try testing.expectEqual(
        rc_bad_trace_args,
        call_trace(tla, tla.len, cfg, cfg.len, good, good.len, 0, 0x80).rc,
    );

    const ok = call_trace(tla, tla.len, cfg, cfg.len, good, good.len, 0, 0);
    try testing.expectEqual(rc_ok, ok.rc);
    try testing.expectEqual(@as(u8, 0), ok.out.exit_code);
    try testing.expectEqual(@as(u32, 3), ok.out.states_matched);

    const bridged = "{\"x\":0}\n{\"x\":2}\n";
    const gap = call_trace(tla, tla.len, cfg, cfg.len, bridged, bridged.len, 1, 0);
    try testing.expectEqual(rc_ok, gap.rc);
    try testing.expectEqual(@as(u8, 0), gap.out.exit_code);
    try testing.expectEqual(@as(u32, 1), gap.out.hidden_steps_used);

    const bad = "{\"x\":0}\n{\"x\":99}\n";
    const div = call_trace(tla, tla.len, cfg, cfg.len, bad, bad.len, 0, 0);
    try testing.expectEqual(rc_ok, div.rc);
    try testing.expectEqual(trace.exit_diverged, div.out.exit_code);
    try testing.expectEqual(@as(u32, 2), div.out.diverged_line);

    const cov = call_trace(
        tla,
        tla.len,
        cfg,
        cfg.len,
        good,
        good.len,
        0,
        trace_flag_require_all_actions,
    );
    try testing.expectEqual(rc_ok, cov.rc);
    try testing.expectEqual(trace.exit_coverage_failed, cov.out.exit_code);
}
