//! Unit tests for `c_api.zig` covering the legacy and versioned v1 C ABI entry points.
const std = @import("std");
const assert = std.debug.assert;
const c_api = @import("c_api.zig");
const internal = @import("tiger_tla_internal");
const types = internal.types;
const trace = internal.trace;

const testing = std.testing;

const TigerTlaCResult = c_api.TigerTlaCResult;
const TigerTlaTraceResult = c_api.TigerTlaTraceResult;
const TigerTlaBytesV1 = c_api.TigerTlaBytesV1;
const TigerTlaModuleV1 = c_api.TigerTlaModuleV1;
const TigerTlaOptionsV1 = c_api.TigerTlaOptionsV1;
const TigerTlaWorkspaceV1 = c_api.TigerTlaWorkspaceV1;
const TigerTlaResultV1 = c_api.TigerTlaResultV1;
const TigerTlaModelV1 = c_api.TigerTlaModelV1;
const TigerTlaControlV1 = c_api.TigerTlaControlV1;
const TigerTlaSessionV1 = c_api.TigerTlaSessionV1;

extern fn tiger_tla_check_buffers(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    mode_flags: u32,
    workers: u32,
    out_result: ?*TigerTlaCResult,
) c_int;
extern fn tiger_tla_validate_trace(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    ndjson_ptr: ?[*]const u8,
    ndjson_len: usize,
    max_hidden_steps: u32,
    flags: u32,
    out_result: ?*TigerTlaTraceResult,
) c_int;
extern fn tiger_tla_abi_version() u32;
extern fn tiger_tla_check_v1(
    workspace: ?*const TigerTlaWorkspaceV1,
    options: ?*const TigerTlaOptionsV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32;
extern fn tiger_tla_validate_trace_v1(
    workspace: ?*const TigerTlaWorkspaceV1,
    options: ?*const TigerTlaOptionsV1,
    ndjson: TigerTlaBytesV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32;
extern fn tiger_tla_result_json_v1(
    result: ?*const TigerTlaResultV1,
    out_ptr: ?*TigerTlaBytesV1,
) i32;
extern fn tiger_tla_result_free_v1(result: ?*TigerTlaResultV1) void;
extern fn tiger_tla_prepare_v1(
    workspace: ?*const TigerTlaWorkspaceV1,
    out_model_ptr: ?*?*TigerTlaModelV1,
    out_diag_ptr: ?*?*TigerTlaResultV1,
) i32;
extern fn tiger_tla_model_check_v1(
    model_ptr: ?*TigerTlaModelV1,
    options: ?*const TigerTlaOptionsV1,
    control: ?*const TigerTlaControlV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32;
extern fn tiger_tla_model_validate_trace_v1(
    model_ptr: ?*TigerTlaModelV1,
    options: ?*const TigerTlaOptionsV1,
    control: ?*const TigerTlaControlV1,
    ndjson: TigerTlaBytesV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32;
extern fn tiger_tla_model_free_v1(model_ptr: ?*TigerTlaModelV1) void;
extern fn tiger_tla_control_create_v1(out_ptr: ?*?*TigerTlaControlV1) i32;
extern fn tiger_tla_control_cancel_v1(control: ?*TigerTlaControlV1) void;
extern fn tiger_tla_control_reset_v1(control: ?*TigerTlaControlV1) void;
extern fn tiger_tla_control_free_v1(control: ?*TigerTlaControlV1) void;
extern fn tiger_tla_session_create_v1(
    model_ptr: ?*TigerTlaModelV1,
    options: ?*const TigerTlaOptionsV1,
    control: ?*const TigerTlaControlV1,
    out_session_ptr: ?*?*TigerTlaSessionV1,
) i32;
extern fn tiger_tla_session_push_v1(
    session_ptr: ?*TigerTlaSessionV1,
    obs_json: TigerTlaBytesV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32;
extern fn tiger_tla_session_finish_v1(
    session_ptr: ?*TigerTlaSessionV1,
    out_ptr: ?*?*TigerTlaResultV1,
) i32;
extern fn tiger_tla_session_reset_v1(session_ptr: ?*TigerTlaSessionV1) i32;
extern fn tiger_tla_session_free_v1(session_ptr: ?*TigerTlaSessionV1) void;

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
    try testing.expectEqual(c_api.rc_null_result, rc);
}

test "c_api: buffer boundary checks" {
    const null_spec = call(null, 10, cfg_text, cfg_text.len, 0, 1);
    try testing.expectEqual(c_api.rc_bad_buffer, null_spec.rc);
    try testing.expect(std.mem.startsWith(u8, message_of(&null_spec.out), "invalid TLA+ buffer"));
    try testing.expectEqual(@as(u8, 255), null_spec.out.exit_code);
    try testing.expectEqual(@as(u64, 0), null_spec.out.generated);
    try testing.expectEqual(
        c_api.rc_bad_buffer,
        call(spec_text, 0, cfg_text, cfg_text.len, 0, 1).rc,
    );
    try testing.expectEqual(
        c_api.rc_bad_buffer,
        call(null, 0, cfg_text, cfg_text.len, 0, 1).rc,
    );
    const big = call(spec_text, c_api.buffer_len_max + 1, cfg_text, cfg_text.len, 0, 1);
    try testing.expectEqual(c_api.rc_bad_buffer, big.rc);
    const null_cfg = call(spec_text, spec_text.len, null, 4, 0, 1);
    try testing.expectEqual(c_api.rc_bad_buffer, null_cfg.rc);
    try testing.expect(std.mem.startsWith(u8, message_of(&null_cfg.out), "invalid config buffer"));
    // A null config with zero length is a valid request; the check then reports TLC's config error.
    const no_cfg = call(spec_text, spec_text.len, null, 0, 0, 1);
    try testing.expectEqual(c_api.rc_ok, no_cfg.rc);
    try testing.expectEqual(@as(u8, 151), no_cfg.out.exit_code);
    try testing.expect(message_of(&no_cfg.out).len > 0);
}

test "c_api: mode and worker validation" {
    const tla: [*]const u8 = spec_text;
    const n = spec_text.len;
    try testing.expectEqual(c_api.rc_bad_mode, call(tla, n, cfg_text, cfg_text.len, 4, 1).rc);
    try testing.expectEqual(c_api.rc_bad_mode, call(tla, n, cfg_text, cfg_text.len, 0x100, 1).rc);
    try testing.expectEqual(c_api.rc_bad_workers, call(tla, n, cfg_text, cfg_text.len, 0, 1025).rc);
    for ([_]u32{ 0, 1, 2, 3 }) |mode| {
        const r = call(tla, n, cfg_text, cfg_text.len, mode, 0);
        try testing.expectEqual(c_api.rc_ok, r.rc);
        try testing.expectEqual(@as(u8, 0), r.out.tier_mismatch);
    }
    switch (c_api.validate(tla, n, cfg_text, cfg_text.len, 3, 0)) {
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
    try testing.expectEqual(c_api.rc_ok, r.rc);
    try testing.expectEqual(@backingInt(types.CheckStatus.ok), r.out.status);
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
    try testing.expectEqual(c_api.rc_ok, r.rc);
    try testing.expectEqual(@as(u8, 12), r.out.exit_code);
    try testing.expectEqualStrings("Small", std.mem.sliceTo(&r.out.violated_name, 0));
    try testing.expectEqual(@as(u64, 3), r.out.distinct);
    const bad = call("garbage", 7, cfg, cfg.len, 0, 1);
    try testing.expectEqual(c_api.rc_ok, bad.rc);
    try testing.expectEqual(@as(u8, 150), bad.out.exit_code);
}

test "c_api: fill_result copies counts and truncates strings" {
    var out: TigerTlaCResult = undefined;
    const long_name: [200]u8 = @splat('N');
    const res: types.CheckResult = .{
        .status = .invariant,
        .violated_name = &long_name,
        .generated = 10,
        .distinct = 7,
        .depth = 3,
        .init_generated = 2,
        .init_distinct = 1,
        .used_bitpack = true,
    };
    c_api.fill_result(&out, &res);
    try testing.expectEqual(@as(u8, 12), out.exit_code);
    try testing.expectEqual(@as(u8, 1), out.used_bitpack);
    try testing.expectEqual(@as(u64, 7), out.distinct);
    try testing.expectEqual(@as(u32, 3), out.depth);
    try testing.expectEqual(@as(usize, 127), std.mem.sliceTo(&out.violated_name, 0).len);
    try testing.expectEqual(@as(u8, 0), out.error_message[0]);
}

test "c_api: library disables Zig TLS signal stack and runs multi-worker general BFS cleanly" {
    try testing.expectEqual(@as(?u64, null), c_api.std_options.signal_stack_size);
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
    try testing.expectEqual(c_api.rc_ok, r1.rc);
    try testing.expectEqual(c_api.rc_ok, r4.rc);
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
    assert(tla_len <= c_api.buffer_len_max);
    assert(cfg_len <= c_api.buffer_len_max);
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
        c_api.rc_null_result,
        tiger_tla_validate_trace(tla, tla.len, cfg, cfg.len, good, good.len, 0, 0, null),
    );
    try testing.expectEqual(
        c_api.rc_bad_buffer,
        call_trace(null, 0, cfg, cfg.len, good, good.len, 0, 0).rc,
    );
    try testing.expectEqual(
        c_api.rc_bad_trace_args,
        call_trace(tla, tla.len, cfg, cfg.len, good, good.len, 2000, 0).rc,
    );
    try testing.expectEqual(
        c_api.rc_bad_trace_args,
        call_trace(tla, tla.len, cfg, cfg.len, good, good.len, 0, 0x80).rc,
    );

    const ok = call_trace(tla, tla.len, cfg, cfg.len, good, good.len, 0, 0);
    try testing.expectEqual(c_api.rc_ok, ok.rc);
    try testing.expectEqual(@as(u8, 0), ok.out.exit_code);
    try testing.expectEqual(@as(u32, 3), ok.out.states_matched);

    const bridged = "{\"x\":0}\n{\"x\":2}\n";
    const gap = call_trace(tla, tla.len, cfg, cfg.len, bridged, bridged.len, 1, 0);
    try testing.expectEqual(c_api.rc_ok, gap.rc);
    try testing.expectEqual(@as(u8, 0), gap.out.exit_code);
    try testing.expectEqual(@as(u32, 1), gap.out.hidden_steps_used);

    const bad = "{\"x\":0}\n{\"x\":99}\n";
    const div = call_trace(tla, tla.len, cfg, cfg.len, bad, bad.len, 0, 0);
    try testing.expectEqual(c_api.rc_ok, div.rc);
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
        c_api.trace_flag_require_all_actions,
    );
    try testing.expectEqual(c_api.rc_ok, cov.rc);
    try testing.expectEqual(trace.exit_coverage_failed, cov.out.exit_code);
}

test "c_api v1: multi-module check, full counterexample trace, trace diffs, and validation" {
    try testing.expectEqual(@as(u32, 1), tiger_tla_abi_version());
    tiger_tla_result_free_v1(null);
    const helper = "---- MODULE Helper ----\nEXTENDS Naturals\nLim == 2\n====\n";
    const main_mod =
        \\---- MODULE Main ----
        \\EXTENDS Naturals, Helper
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Small == x < Lim
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Small\n";
    const mods = [_]TigerTlaModuleV1{.{
        .name = .{ .ptr = "Helper", .len = 6 },
        .source = .{ .ptr = helper, .len = helper.len },
    }};
    const ws: TigerTlaWorkspaceV1 = .{
        .root = .{
            .name = .{ .ptr = "Main", .len = 4 },
            .source = .{ .ptr = main_mod, .len = main_mod.len },
        },
        .config = .{ .ptr = cfg, .len = cfg.len },
        .modules = &mods,
        .module_count = mods.len,
    };

    // Reject bad struct_size (clearing *out), and enforce max_bytes as fail-closed memory_limit.
    var res_handle: ?*TigerTlaResultV1 = null;
    var bad_opt: TigerTlaOptionsV1 = .{ .struct_size = 4 };
    try testing.expectEqual(c_api.v1_invalid, tiger_tla_check_v1(&ws, &bad_opt, &res_handle));
    try testing.expectEqual(@as(?*TigerTlaResultV1, null), res_handle);

    var mb_handle: ?*TigerTlaResultV1 = null;
    var mb_opt: TigerTlaOptionsV1 = .{ .max_bytes = 64 };
    try testing.expectEqual(c_api.v1_ok, tiger_tla_check_v1(&ws, &mb_opt, &mb_handle));
    defer tiger_tla_result_free_v1(mb_handle);
    var mb_view: TigerTlaBytesV1 = .{};
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(mb_handle, &mb_view));
    const mb_json = mb_view.ptr.?[0..mb_view.len];
    try testing.expect(std.mem.indexOf(u8, mb_json, "\"status\":\"memory_limit\"") != null);

    // Check returns full counterexample trace inside JSON v1.
    try testing.expectEqual(c_api.v1_ok, tiger_tla_check_v1(&ws, null, &res_handle));
    defer tiger_tla_result_free_v1(res_handle);
    var json_view: TigerTlaBytesV1 = .{};
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(res_handle, &json_view));
    const json_slice = json_view.ptr.?[0..json_view.len];
    try testing.expect(std.mem.indexOf(u8, json_slice, "\"status\":\"invariant\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_slice, "\"violated_name\":\"Small\"") != null);
    try testing.expect(std.mem.indexOf(u8, json_slice, "\"trace_text\":\"State 1:") != null);

    // Trace validation returns structured variable diffs.
    var tr_handle: ?*TigerTlaResultV1 = null;
    const bad_ndjson = "{\"x\":0}\n{\"x\":99}\n";
    try testing.expectEqual(
        c_api.v1_ok,
        tiger_tla_validate_trace_v1(
            &ws,
            null,
            .{ .ptr = bad_ndjson, .len = bad_ndjson.len },
            &tr_handle,
        ),
    );
    defer tiger_tla_result_free_v1(tr_handle);
    var tr_view: TigerTlaBytesV1 = .{};
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(tr_handle, &tr_view));
    const tr_slice = tr_view.ptr.?[0..tr_view.len];
    try testing.expect(std.mem.indexOf(u8, tr_slice, "\"status\":\"diverged\"") != null);
    try testing.expect(std.mem.indexOf(u8, tr_slice, "\"diffs\":[{") != null);
}

test "c_api v1: prepared model reuse, rejection diagnostics, and control cancel/reset" {
    tiger_tla_model_free_v1(null);
    tiger_tla_control_free_v1(null);
    tiger_tla_control_cancel_v1(null);
    tiger_tla_control_reset_v1(null);

    // Rejected workspace returns v1_rejected with structured diagnostic JSON.
    const bad_ws: TigerTlaWorkspaceV1 = .{
        .root = .{
            .name = .{ .ptr = "Bad", .len = 3 },
            .source = .{ .ptr = "not valid tla", .len = 13 },
        },
        .config = .{ .ptr = "INIT Init\n", .len = 10 },
    };
    var bad_model: ?*TigerTlaModelV1 = null;
    var bad_diag: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(
        c_api.v1_rejected,
        tiger_tla_prepare_v1(&bad_ws, &bad_model, &bad_diag),
    );
    try testing.expectEqual(@as(?*TigerTlaModelV1, null), bad_model);
    try testing.expect(bad_diag != null);
    defer tiger_tla_result_free_v1(bad_diag);
    var dv: TigerTlaBytesV1 = .{};
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(bad_diag, &dv));
    try testing.expect(std.mem.indexOf(u8, dv.ptr.?[0..dv.len], "\"kind\":\"prepare\"") != null);

    // Prepare valid multi-module model, reuse across traces + check + cancel + reset.
    const helper = "---- MODULE PrepBase ----\nEXTENDS Naturals\nLim == 3\n====\n";
    const main_mod =
        \\---- MODULE PrepMain ----
        \\EXTENDS Naturals, PrepBase
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < Lim /\ x' = x + 1
        \\Safe == x <= Lim
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    const mods = [_]TigerTlaModuleV1{.{
        .name = .{ .ptr = "PrepBase", .len = 8 },
        .source = .{ .ptr = helper, .len = helper.len },
    }};
    const ws: TigerTlaWorkspaceV1 = .{
        .root = .{
            .name = .{ .ptr = "PrepMain", .len = 8 },
            .source = .{ .ptr = main_mod, .len = main_mod.len },
        },
        .config = .{ .ptr = cfg, .len = cfg.len },
        .modules = &mods,
        .module_count = mods.len,
    };
    var model: ?*TigerTlaModelV1 = null;
    var diag: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_prepare_v1(&ws, &model, &diag));
    try testing.expect(model != null and diag == null);
    defer tiger_tla_model_free_v1(model);

    var ctrl: ?*TigerTlaControlV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_control_create_v1(&ctrl));
    defer tiger_tla_control_free_v1(ctrl);

    tiger_tla_control_cancel_v1(ctrl);
    var c_res: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_model_check_v1(model, null, ctrl, &c_res));
    defer tiger_tla_result_free_v1(c_res);
    var cv: TigerTlaBytesV1 = .{};
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(c_res, &cv));
    const c_json = cv.ptr.?[0..cv.len];
    try testing.expect(std.mem.indexOf(u8, c_json, "\"status\":\"cancelled\"") != null);

    tiger_tla_control_reset_v1(ctrl);
    var ok_res: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_model_check_v1(model, null, ctrl, &ok_res));
    defer tiger_tla_result_free_v1(ok_res);
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(ok_res, &cv));
    try testing.expect(std.mem.indexOf(u8, cv.ptr.?[0..cv.len], "\"status\":\"ok\"") != null);

    const good_tr = "{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n";
    var tr_res: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(
        c_api.v1_ok,
        tiger_tla_model_validate_trace_v1(
            model,
            null,
            ctrl,
            .{ .ptr = good_tr, .len = good_tr.len },
            &tr_res,
        ),
    );
    defer tiger_tla_result_free_v1(tr_res);
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(tr_res, &cv));
    try testing.expect(std.mem.indexOf(u8, cv.ptr.?[0..cv.len], "\"states_matched\":3") != null);
}

test "c_api v1: online TraceSession push, hidden steps, lease BUSY, divergence, reset, free" {
    tiger_tla_session_free_v1(null);
    try testing.expectEqual(c_api.v1_invalid, tiger_tla_session_reset_v1(null));

    const tla =
        \\---- MODULE CSess ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Reset == x = 3 /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    const ws: TigerTlaWorkspaceV1 = .{
        .root = .{
            .name = .{ .ptr = "CSess", .len = 5 },
            .source = .{ .ptr = tla, .len = tla.len },
        },
        .config = .{ .ptr = cfg, .len = cfg.len },
    };
    var model: ?*TigerTlaModelV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_prepare_v1(&ws, &model, null));
    defer tiger_tla_model_free_v1(model);

    const opt: TigerTlaOptionsV1 = .{
        .max_hidden_steps = 1,
        .flags = c_api.v1_flag_require_all_actions,
    };
    var sess: ?*TigerTlaSessionV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_session_create_v1(model, &opt, null, &sess));
    try testing.expect(sess != null);

    // Exclusive lease blocks concurrent calls on the parent model with v1_busy.
    var busy_res: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(c_api.v1_busy, tiger_tla_model_check_v1(model, null, null, &busy_res));
    try testing.expectEqual(@as(?*TigerTlaResultV1, null), busy_res);

    var r1: ?*TigerTlaResultV1 = null;
    const s0 = "{\"x\":0}";
    try testing.expectEqual(
        c_api.v1_ok,
        tiger_tla_session_push_v1(sess, .{ .ptr = s0, .len = s0.len }, &r1),
    );
    defer tiger_tla_result_free_v1(r1);
    var v: TigerTlaBytesV1 = .{};
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(r1, &v));
    try testing.expect(std.mem.indexOf(u8, v.ptr.?[0..v.len], "\"kind\":\"step\"") != null);
    try testing.expect(std.mem.indexOf(u8, v.ptr.?[0..v.len], "\"status\":\"ok\"") != null);

    var r2: ?*TigerTlaResultV1 = null;
    const s2 = "{\"x\":2}";
    try testing.expectEqual(
        c_api.v1_ok,
        tiger_tla_session_push_v1(sess, .{ .ptr = s2, .len = s2.len }, &r2),
    );
    defer tiger_tla_result_free_v1(r2);
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(r2, &v));
    try testing.expect(std.mem.indexOf(u8, v.ptr.?[0..v.len], "\"hidden_steps_used\":1") != null);

    var fin: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_session_finish_v1(sess, &fin));
    defer tiger_tla_result_free_v1(fin);
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(fin, &v));
    const fin_json = v.ptr.?[0..v.len];
    try testing.expect(std.mem.indexOf(u8, fin_json, "\"status\":\"coverage_failed\"") != null);

    try testing.expectEqual(c_api.v1_ok, tiger_tla_session_reset_v1(sess));
    var d0: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(
        c_api.v1_ok,
        tiger_tla_session_push_v1(sess, .{ .ptr = s0, .len = s0.len }, &d0),
    );
    tiger_tla_result_free_v1(d0);
    var bad: ?*TigerTlaResultV1 = null;
    const sbad = "{\"x\":99}";
    try testing.expectEqual(
        c_api.v1_ok,
        tiger_tla_session_push_v1(sess, .{ .ptr = sbad, .len = sbad.len }, &bad),
    );
    defer tiger_tla_result_free_v1(bad);
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(bad, &v));
    try testing.expect(std.mem.indexOf(u8, v.ptr.?[0..v.len], "\"status\":\"diverged\"") != null);
    try testing.expect(std.mem.indexOf(u8, v.ptr.?[0..v.len], "\"diffs\":[{") != null);

    // Freeing session releases parent model lease.
    tiger_tla_session_free_v1(sess);
    var chk: ?*TigerTlaResultV1 = null;
    try testing.expectEqual(c_api.v1_ok, tiger_tla_model_check_v1(model, null, null, &chk));
    defer tiger_tla_result_free_v1(chk);
    try testing.expectEqual(c_api.v1_ok, tiger_tla_result_json_v1(chk, &v));
    try testing.expect(std.mem.indexOf(u8, v.ptr.?[0..v.len], "\"status\":\"ok\"") != null);
}
