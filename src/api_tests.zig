//! Unit tests for `api.zig`.
const api = @import("api.zig");
const std = @import("std");

const testing = std.testing;
const Workspace = api.Workspace;
const CheckResult = api.CheckResult;
const TraceResult = api.TraceResult;
const CheckStatus = api.CheckStatus;
const TraceStatus = api.TraceStatus;
const Control = api.Control;
const prepare = api.prepare;
const check = api.check;

test "api: virtual workspace prepare, repeated trace reuse, and result outlives model" {
    const gpa = testing.allocator;
    const base_mod =
        \\---- MODULE Base ----
        \\EXTENDS Naturals
        \\Cap == 3
        \\====
    ;
    const main_mod =
        \\---- MODULE Main ----
        \\EXTENDS Naturals, Base
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < Cap /\ x' = x + 1
        \\Reset == x = Cap /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x <= Cap
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    const ws: Workspace = .{
        .root = .{ .name = "Main", .bytes = main_mod },
        .modules = &.{.{ .name = "Base", .bytes = base_mod }},
        .config = cfg,
    };
    const model = switch (try prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            defer diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    var saved_ok: TraceResult = undefined;
    var saved_div: TraceResult = undefined;
    var saved_chk: CheckResult = undefined;
    {
        defer model.deinit();
        var i: u32 = 0;
        while (i < 16) : (i += 1) {
            var ok = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n", .{});
            try testing.expectEqual(TraceStatus.ok, ok.status);
            try testing.expectEqual(@as(u32, 3), ok.states_matched);
            if (i == 15) saved_ok = ok else ok.deinit();

            var bad = try model.validateTrace("{\"x\":0}\n{\"x\":99}\n", .{});
            try testing.expectEqual(TraceStatus.diverged, bad.status);
            try testing.expectEqual(@as(u32, 2), bad.diverged_line);
            try testing.expect(bad.diffs.len > 0);
            if (i == 15) saved_div = bad else bad.deinit();
        }
        saved_chk = try model.check(.{});
        try testing.expectEqual(CheckStatus.ok, saved_chk.status);
        try testing.expectEqual(@as(u64, 4), saved_chk.distinct);
    }
    // Results must remain valid and leak-free after `model.deinit()`.
    defer saved_ok.deinit();
    defer saved_div.deinit();
    defer saved_chk.deinit();
    try testing.expectEqual(TraceStatus.ok, saved_ok.status);
    try testing.expectEqual(TraceStatus.diverged, saved_div.status);
    try testing.expectEqual(@as(u64, 4), saved_chk.distinct);
}

test "api: max_states, max_bytes, and cancel fail closed as inconclusive" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Counter ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 100 /\ x' = x + 1
        \\Safe == x <= 100
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    const ws: Workspace = .{ .root = .{ .name = "Counter", .bytes = tla }, .config = cfg };

    try testing.expectError(
        error.InvalidOption,
        check(gpa, ws, .{ .limits = .{ .max_bytes = 0 } }),
    );
    try testing.expectError(
        error.InvalidOption,
        check(gpa, ws, .{ .limits = .{ .max_states = 0 } }),
    );

    // Enforced max_bytes fails closed with .memory_limit and leaves prepared Model reusable.
    const model = switch (try prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();
    var mem_chk = try model.check(.{ .limits = .{ .max_bytes = 64 } });
    defer mem_chk.deinit();
    try testing.expectEqual(CheckStatus.memory_limit, mem_chk.status);
    try testing.expectEqual(@as(u8, 24), mem_chk.exit_code);

    var mem_tr = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n", .{ .max_bytes = 64 });
    defer mem_tr.deinit();
    try testing.expectEqual(TraceStatus.memory_limit, mem_tr.status);
    try testing.expectEqual(@as(u8, 24), mem_tr.exit_code);

    const mem_sess = try model.startTraceSession(.{ .max_bytes = 32 });
    var mem_step = try mem_sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.memory_limit, mem_step.status);
    try testing.expectEqual(@as(u8, 24), mem_step.exit_code);
    mem_step.deinit();
    mem_sess.deinit();

    // Prepared model stays healthy and reusable after hitting memory_limit.
    var ok_after = try model.check(.{});
    defer ok_after.deinit();
    try testing.expectEqual(CheckStatus.ok, ok_after.status);
    try testing.expectEqual(@as(u64, 101), ok_after.distinct);

    var lim = try model.check(.{ .limits = .{ .max_states = 5 } });
    defer lim.deinit();
    try testing.expectEqual(CheckStatus.state_limit, lim.status);
    try testing.expect(lim.exit_code != 0);

    var ctrl: Control = .{};
    ctrl.cancel();
    var c_res = try model.check(.{ .control = &ctrl });
    defer c_res.deinit();
    try testing.expectEqual(CheckStatus.cancelled, c_res.status);
    try testing.expect(c_res.exit_code != 0);

    var t_res = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n", .{ .control = &ctrl });
    defer t_res.deinit();
    try testing.expectEqual(TraceStatus.cancelled, t_res.status);
    try testing.expect(t_res.exit_code != 0);
}

test "api: failing allocator injection leaves zero leaks and prepared model stays reusable" {
    const base_gpa = testing.allocator;
    const tla =
        \\---- MODULE OomSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Safe == x <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    const ws: Workspace = .{ .root = .{ .name = "OomSpec", .bytes = tla }, .config = cfg };

    // Inject OOM at early allocations during `prepare`.
    var fail_at: usize = 0;
    while (fail_at < 24) : (fail_at += 1) {
        var fa = testing.FailingAllocator.init(base_gpa, .{ .fail_index = fail_at });
        if (prepare(fa.allocator(), ws)) |pr| {
            switch (pr) {
                .ready => |m| m.deinit(),
                .rejected => |d| {
                    var diag = d;
                    diag.deinit();
                },
            }
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }

    // Prepare with a failing allocator whose budget triggers mid-trace, then verify reuse works.
    var fa = testing.FailingAllocator.init(base_gpa, .{ .fail_index = std.math.maxInt(usize) });
    const model = switch (try prepare(fa.allocator(), ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();

    const baseline = fa.alloc_index;
    fa.fail_index = baseline + 3;
    try testing.expectError(
        error.OutOfMemory,
        model.validateTrace("{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n", .{}),
    );
    fa.fail_index = std.math.maxInt(usize);
    var recovered = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n", .{});
    defer recovered.deinit();
    try testing.expectEqual(TraceStatus.ok, recovered.status);
    try testing.expectEqual(@as(u32, 3), recovered.states_matched);
}

test "api: independent prepared models run concurrently across host threads" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;
    const WorkerCtx = struct {
        ws: Workspace,
        failed: std.atomic.Value(bool) = .init(false),

        fn run(ctx: *@This()) void {
            const gpa = std.heap.smp_allocator;
            const model = switch (prepare(gpa, ctx.ws) catch {
                ctx.failed.store(true, .release);
                return;
            }) {
                .ready => |m| m,
                .rejected => |d| {
                    var diag = d;
                    diag.deinit();
                    ctx.failed.store(true, .release);
                    return;
                },
            };
            defer model.deinit();
            var i: u32 = 0;
            while (i < 40) : (i += 1) {
                var r = model.validateTrace("{\"x\":0}\n{\"x\":1}\n", .{}) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer r.deinit();
                if (r.status != .ok or r.states_matched != 2) {
                    ctx.failed.store(true, .release);
                    return;
                }
            }
        }
    };
    const tla =
        \\---- MODULE ParSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Safe == x <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    var ctx: WorkerCtx = .{
        .ws = .{ .root = .{ .name = "ParSpec", .bytes = tla }, .config = cfg },
    };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx});
    for (threads) |t| t.join();
    try testing.expect(!ctx.failed.load(.acquire));
}

test "api: TraceSession incremental push, hidden bridge, lease Busy, terminal fail, and reset" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE OnlineSpec ----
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
    const ws: Workspace = .{ .root = .{ .name = "OnlineSpec", .bytes = tla }, .config = cfg };
    const model = switch (try prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();

    const sess = try model.startTraceSession(.{
        .max_hidden_steps = 1,
        .require_all_actions = true,
    });
    // Exclusive lease rejects concurrent calls on parent model.
    try testing.expectError(error.Busy, model.check(.{}));
    try testing.expectError(error.Busy, model.validateTrace("{\"x\":0}\n", .{}));
    try testing.expectError(error.Busy, model.startTraceSession(.{}));

    // Finishing empty session fails closed (never ok).
    var empty_fin = try sess.finish();
    try testing.expectEqual(TraceStatus.parse_error, empty_fin.status);
    empty_fin.deinit();

    // Terminal state rejects subsequent pushes until reset().
    var after_empty = try sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.runtime_error, after_empty.status);
    after_empty.deinit();

    // Reset restores clean state; hidden-step trace exercising Inc only triggers coverage fail.
    try sess.reset();
    var s1 = try sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.ok, s1.status);
    try testing.expectEqual(@as(u32, 1), s1.step);
    try testing.expectEqual(@as(u32, 1), s1.candidates);
    s1.deinit();

    var s2 = try sess.push("{\"x\":2}");
    try testing.expectEqual(TraceStatus.ok, s2.status);
    try testing.expectEqual(@as(u32, 1), s2.hidden_steps_used);
    s2.deinit();

    var cov_fin = try sess.finish();
    try testing.expectEqual(TraceStatus.coverage_failed, cov_fin.status);
    try testing.expect(cov_fin.missing_actions.len == 1);
    cov_fin.deinit();

    // Reset and run full cycle exercising both Inc and Reset, then diverge on next seed.
    try sess.reset();
    for ([_][]const u8{ "{\"x\":0}", "{\"x\":1}", "{\"x\":2}", "{\"x\":3}", "{\"x\":0}" }) |obs| {
        var st = try sess.push(obs);
        try testing.expectEqual(TraceStatus.ok, st.status);
        st.deinit();
    }
    var ok_fin = try sess.finish();
    try testing.expectEqual(TraceStatus.ok, ok_fin.status);
    try testing.expectEqual(@as(u32, 5), ok_fin.states_matched);
    ok_fin.deinit();

    try sess.reset();
    var d1 = try sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.ok, d1.status);
    d1.deinit();
    var d2 = try sess.push("{\"x\":99}");
    try testing.expectEqual(TraceStatus.diverged, d2.status);
    try testing.expect(d2.failure != null and d2.failure.?.diffs.len > 0);
    d2.deinit();
    // Further push stays terminal failed.
    var d3 = try sess.push("{\"x\":1}");
    try testing.expectEqual(TraceStatus.runtime_error, d3.status);
    d3.deinit();

    // Closing session releases lease so parent model works again.
    sess.deinit();
    var chk = try model.check(.{});
    defer chk.deinit();
    try testing.expectEqual(CheckStatus.ok, chk.status);
    try testing.expectEqual(@as(u64, 4), chk.distinct);
}

test "api: TraceSession OOM mid-push forces terminal failed state and recovers on reset" {
    const base_gpa = testing.allocator;
    const tla =
        \\---- MODULE SessOom ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 4 /\ x' = x + 1
        \\Safe == x <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    const ws: Workspace = .{ .root = .{ .name = "SessOom", .bytes = tla }, .config = cfg };

    var fa = testing.FailingAllocator.init(base_gpa, .{ .fail_index = std.math.maxInt(usize) });
    const model = switch (try prepare(fa.allocator(), ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();

    const sess = try model.startTraceSession(.{});
    defer sess.deinit();

    // Inject OOM across early allocations of a push; session must fail closed, then recover.
    var offset: usize = 0;
    while (offset < 12) : (offset += 1) {
        try sess.reset();
        const base_idx = fa.alloc_index;
        fa.fail_index = base_idx + offset;
        if (sess.push("{\"x\":0}")) |ok_step| {
            var st = ok_step;
            st.deinit();
            fa.fail_index = std.math.maxInt(usize);
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            fa.fail_index = std.math.maxInt(usize);
            // Session must be in terminal failed state until reset().
            var blocked = try sess.push("{\"x\":1}");
            try testing.expectEqual(TraceStatus.runtime_error, blocked.status);
            blocked.deinit();
        }
    }

    // After resetting, full multi-step trace must succeed with zero leaks.
    try sess.reset();
    for ([_][]const u8{ "{\"x\":0}", "{\"x\":1}", "{\"x\":2}", "{\"x\":3}" }) |obs| {
        var st = try sess.push(obs);
        try testing.expectEqual(TraceStatus.ok, st.status);
        st.deinit();
    }
    var fin = try sess.finish();
    defer fin.deinit();
    try testing.expectEqual(TraceStatus.ok, fin.status);
    try testing.expectEqual(@as(u32, 4), fin.states_matched);
}
