//! Downstream Zig consumer smoke test: imports ONLY the public `tiger_tla` facade.
const std = @import("std");
const assert = std.debug.assert;
const ttla = @import("tiger_tla");

const base_src =
    \\---- MODULE RingBase ----
    \\EXTENDS Naturals
    \\Nodes == 0..2
    \\NextNode(n) == (n + 1) % 3
    \\====
;

const main_src =
    \\---- MODULE RingMain ----
    \\EXTENDS Naturals, RingBase
    \\VARIABLES holder, step
    \\Init == holder = 0 /\ step = 0
    \\Pass == step < 5 /\ holder' = NextNode(holder) /\ step' = step + 1
    \\Done == step = 5 /\ UNCHANGED <<holder, step>>
    \\Next == Pass \/ Done
    \\Safe == holder \in Nodes /\ step <= 5
    \\Strict == step < 3
    \\====
;

const ok_cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
const viol_cfg = "INIT Init\nNEXT Next\nINVARIANT Strict\n";

fn check_online_session(gpa: std.mem.Allocator, model: *ttla.Model) !void {
    assert(ttla.abi_version == 1);
    const sess = try model.startTraceSession(.{});
    defer sess.deinit();
    if (model.check(.{})) |_| return error.ExpectedBusy else |err| {
        if (err != error.Busy) return error.ExpectedBusy;
    }
    var p1 = try sess.push("{\"holder\":0,\"step\":0}");
    if (p1.status != .ok or p1.step != 1) return error.UnexpectedStep;
    p1.deinit();
    var p2 = try sess.push("{\"holder\":1,\"step\":1}");
    if (p2.status != .ok or p2.step != 2) return error.UnexpectedStep;
    p2.deinit();
    var fin = try sess.finish();
    if (fin.status != .ok or fin.states_matched != 2) return error.UnexpectedFinish;
    fin.deinit();

    try sess.reset();
    var b1 = try sess.push("{\"holder\":0,\"step\":0}");
    b1.deinit();
    var b2 = try sess.push("{\"holder\":2,\"step\":1}");
    if (b2.status != .diverged or b2.step != 2 or b2.failure == null) {
        return error.UnexpectedStepDivergence;
    }
    const step_json = try ttla.formatStepJson(gpa, &b2);
    defer gpa.free(step_json);
    if (std.mem.indexOf(u8, step_json, "\"kind\":\"step\"") == null) return error.BadJson;
    if (std.mem.indexOf(u8, step_json, "\"diffs\":[{") == null) return error.BadJson;
    b2.deinit();
}

fn check_limits_and_violation(gpa: std.mem.Allocator, ws: ttla.Workspace) !void {
    assert(ws.root.bytes.len > 0);
    assert(ws.config != null);
    const viol_ws: ttla.Workspace = .{
        .root = ws.root,
        .modules = ws.modules,
        .config = viol_cfg,
    };
    var viol = try ttla.check(gpa, viol_ws, .{});
    defer viol.deinit();
    if (viol.status != .invariant or viol.trace_text == null) return error.ExpectedViolation;
    const chk_json = try ttla.formatCheckJson(gpa, &viol);
    defer gpa.free(chk_json);
    if (std.mem.indexOf(u8, chk_json, "\"violated_name\":\"Strict\"") == null) {
        return error.BadJson;
    }

    var mem_lim = try ttla.check(gpa, ws, .{ .limits = .{ .max_bytes = 64 } });
    defer mem_lim.deinit();
    if (mem_lim.status != .memory_limit or mem_lim.exit_code == 0) {
        return error.ExpectedMemoryLimit;
    }
    var lim = try ttla.check(gpa, ws, .{ .limits = .{ .max_states = 2 } });
    defer lim.deinit();
    if (lim.status != .state_limit or lim.exit_code == 0) return error.ExpectedStateLimit;

    var ctrl: ttla.Control = .{};
    ctrl.cancel();
    var c_res = try ttla.check(gpa, ws, .{ .control = &ctrl });
    defer c_res.deinit();
    if (c_res.status != .cancelled or c_res.exit_code == 0) return error.ExpectedCancelled;
}

fn run_checks(gpa: std.mem.Allocator) !void {
    assert(ttla.abi_version == 1);
    assert(ttla.json_schema_version == 1);
    const ws: ttla.Workspace = .{
        .root = .{ .name = "RingMain", .bytes = main_src },
        .modules = &.{.{ .name = "RingBase", .bytes = base_src }},
        .config = ok_cfg,
    };

    const model = switch (try ttla.prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            defer diag.deinit();
            return error.PrepareFailed;
        },
    };
    var kept_ok: ttla.TraceResult = undefined;
    var kept_div: ttla.TraceResult = undefined;
    var kept_chk: ttla.CheckResult = undefined;
    {
        defer model.deinit();
        const good_trace =
            "{\"holder\":0,\"step\":0}\n{\"holder\":1,\"step\":1}\n{\"holder\":2,\"step\":2}\n";
        const bad_trace =
            "{\"holder\":0,\"step\":0}\n{\"holder\":2,\"step\":1}\n";
        var i: u32 = 0;
        while (i < 25) : (i += 1) {
            var ok = try model.validateTrace(good_trace, .{});
            if (ok.status != .ok or ok.states_matched != 3) return error.UnexpectedTraceStatus;
            if (i == 24) kept_ok = ok else ok.deinit();

            var div = try model.validateTrace(bad_trace, .{});
            if (div.status != .diverged or div.diverged_line != 2 or div.diffs.len == 0) {
                return error.UnexpectedDivergence;
            }
            if (i == 24) kept_div = div else div.deinit();
        }
        kept_chk = try model.check(.{});
        if (kept_chk.status != .ok or kept_chk.distinct != 6) return error.UnexpectedCheckCount;
        try check_online_session(gpa, model);
    }
    defer kept_ok.deinit();
    defer kept_div.deinit();
    defer kept_chk.deinit();

    const tr_json = try ttla.formatTraceJson(gpa, &kept_div);
    defer gpa.free(tr_json);
    if (std.mem.indexOf(u8, tr_json, "\"schema_version\":1") == null) return error.BadJson;
    if (std.mem.indexOf(u8, tr_json, "\"diffs\":[{") == null) return error.BadJson;
    try check_limits_and_violation(gpa, ws);
}

pub fn main() !void {
    var debug_alloc: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
    defer {
        const leak = debug_alloc.deinit();
        if (leak != 0) @panic("downstream Zig embed smoke test leaked memory");
    }
    try run_checks(debug_alloc.allocator());
    std.debug.print("embed_zig_smoke PASS\n", .{});
}
