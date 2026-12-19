//! Unreduced counterexample replay for `--auto-symmetry` (see `auto_symmetry.zig`).

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;

const cand_mod = @import("auto_symmetry_cand.zig");
const parse_mod = @import("auto_symmetry_parse.zig");
const OomError = cand_mod.OomError;
const ParsedTrace = parse_mod.ParsedTrace;
const parse_trace_states = parse_mod.parse_trace_states;

pub fn rows_equal(env: *ModelEnv, a: []const ValueId, b: []const ValueId) OomError!bool {
    assert(a.len == b.len);
    assert(a.len == env.var_count());
    for (a, b) |av, bv| {
        if (av == bv) continue;
        const eq = env.pool.value_eq(av, bv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!eq) return false;
    }
    return true;
}

fn state_in_model(
    env: *ModelEnv,
    prev: ?[]const ValueId,
    cur: []const ValueId,
) OomError!?bool {
    assert(cur.len == env.var_count());
    assert(env.frozen);
    for (env.constraints.items) |cp| {
        const ok = env.eval_pred(cp, cur, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (!ok) return false;
    }
    if (prev) |pr| {
        for (env.action_constraints.items) |acp| {
            const ok = env.eval_pred(acp, pr, cur) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            if (!ok) return false;
        }
    }
    return true;
}

/// Independently replays a counterexample trace reported under `--auto-symmetry` against
/// unreduced `ModelEnv` semantics. Returns `true` iff the trace is a genuine unreduced
/// counterexample for `res.status`; `false` triggers safe fallback to unreduced BFS.
pub fn verify_counterexample_trace(
    gpa: Allocator,
    env: *ModelEnv,
    res: *const types.CheckResult,
) OomError!bool {
    assert(env.frozen);
    assert(env.symmetry == null);
    if (res.status == .ok or res.status == .assumption) return true;
    if (res.status == .runtime_error) return false;
    const text = res.trace_text orelse return false;
    var trace = (try parse_trace_states(gpa, env, text)) orelse return false;
    defer trace.deinit(gpa);
    if (!try replay_init_and_steps(gpa, env, &trace)) return false;
    return verify_terminal_violation(gpa, env, &trace, res);
}

fn replay_init_and_steps(
    gpa: Allocator,
    env: *ModelEnv,
    trace: *const ParsedTrace,
) OomError!bool {
    assert(trace.state_count >= 1);
    assert(env.symmetry == null);
    const n = env.var_count();
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.reset_scratch();
    env.eval_init(&rows) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            env.reset_scratch();
            return false;
        },
    };
    const init_ok = try row_in_list(env, rows.items, n, trace.row(0));
    env.reset_scratch();
    if (!init_ok) return false;
    var i: u32 = 0;
    while (i + 1 < trace.state_count) : (i += 1) {
        const prev: ?[]const ValueId = if (i > 0) trace.row(i - 1) else null;
        const ok_in = (try state_in_model(env, prev, trace.row(i))) orelse {
            env.reset_scratch();
            return false;
        };
        env.reset_scratch();
        if (!ok_in) return false;
        rows.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        env.eval_next(trace.row(i), &rows, &acts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                env.reset_scratch();
                return false;
            },
        };
        const step_ok = try row_in_list(env, rows.items, n, trace.row(i + 1));
        env.reset_scratch();
        if (!step_ok) return false;
    }
    return true;
}

fn row_in_list(
    env: *ModelEnv,
    rows: []const ValueId,
    n: u32,
    target: []const ValueId,
) OomError!bool {
    assert(n > 0);
    assert(target.len == n);
    assert(rows.len % n == 0);
    var off: usize = 0;
    while (off < rows.len) : (off += n) {
        if (try rows_equal(env, rows[off .. off + n], target)) return true;
    }
    return false;
}

fn verify_terminal_violation(
    gpa: Allocator,
    env: *ModelEnv,
    trace: *const ParsedTrace,
    res: *const types.CheckResult,
) OomError!bool {
    assert(trace.state_count >= 1);
    assert(env.symmetry == null);
    const last = trace.row(trace.state_count - 1);
    const prev: ?[]const ValueId = if (trace.state_count >= 2)
        trace.row(trace.state_count - 2)
    else
        null;
    defer env.reset_scratch();
    switch (res.status) {
        .invariant => return verify_invariant_violated(env, last, trace.state_count == 1, res),
        .deadlock => return verify_deadlock_at(gpa, env, prev, last),
        .action_property => {
            const pr = prev orelse return false;
            return verify_action_prop_violated(env, pr, last, res);
        },
        .assertion => return verify_assertion_at(env, last, trace.state_count == 1),
        else => return false,
    }
}

fn verify_invariant_violated(
    env: *ModelEnv,
    state: []const ValueId,
    is_init: bool,
    res: *const types.CheckResult,
) OomError!bool {
    assert(state.len == env.var_count());
    assert(res.status == .invariant);
    const want = res.violated_name;
    for (env.invariants.items) |inv| {
        if (want) |w| if (!std.mem.eql(u8, env.name_text(inv.name), w)) continue;
        const ok = env.eval_pred(inv, state, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!ok) return true;
    }
    if (is_init) {
        for (env.implied_inits.items) |ii| {
            if (want) |w| if (!std.mem.eql(u8, env.name_text(ii.name), w)) continue;
            const ok = env.eval_pred(ii, state, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            if (!ok) return true;
        }
    }
    return false;
}

fn verify_deadlock_at(
    gpa: Allocator,
    env: *ModelEnv,
    prev: ?[]const ValueId,
    state: []const ValueId,
) OomError!bool {
    assert(state.len == env.var_count());
    assert(env.symmetry == null);
    const in_m = (try state_in_model(env, prev, state)) orelse return false;
    if (!in_m) return false;
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(state, &rows, &acts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return acts.items.len == 0;
}

fn verify_action_prop_violated(
    env: *ModelEnv,
    prev: []const ValueId,
    cur: []const ValueId,
    res: *const types.CheckResult,
) OomError!bool {
    assert(prev.len == env.var_count());
    assert(cur.len == env.var_count());
    assert(res.status == .action_property);
    const want = res.violated_name;
    for (env.implied_actions.items) |ap| {
        if (want) |w| if (!std.mem.eql(u8, env.name_text(ap.name), w)) continue;
        const ok = env.eval_pred(ap, prev, cur) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!ok) return true;
    }
    return false;
}

fn verify_assertion_at(
    env: *ModelEnv,
    state: []const ValueId,
    is_init: bool,
) OomError!bool {
    assert(state.len == env.var_count());
    assert(env.frozen);
    for (env.invariants.items) |inv| {
        env.ctx.assert_failed = false;
        _ = env.eval_pred(inv, state, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => if (env.ctx.assert_failed) return true,
        };
    }
    if (is_init) {
        for (env.implied_inits.items) |ii| {
            env.ctx.assert_failed = false;
            _ = env.eval_pred(ii, state, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => if (env.ctx.assert_failed) return true,
            };
        }
    }
    return false;
}

/// Refines `r.eval_nested` for non-initial invariant evaluation failures to match Java TLC's
/// `ModelChecker.java` `keepCallStack` replay semantics: an in-model state exits 76 unless
/// replaying `Next` from its predecessor hits another failing unseen successor (exit 75).
pub fn refine_invariant_eval_nested(
    gpa: Allocator,
    env: *ModelEnv,
    res: *types.CheckResult,
) OomError!void {
    assert(env.frozen);
    if (res.status != .runtime_error or res.eval_code != types.eval_code_invariant) return;
    if (!res.eval_nested or res.initial_violation) return;
    const msg = res.message orelse return;
    const is_cmp_or_eq = std.mem.indexOf(u8, msg, "Attempted to compare ") != null or
        std.mem.indexOf(u8, msg, "Attempted to check equality of ") != null;
    if (!is_cmp_or_eq) return;
    const text = res.trace_text orelse return;
    var trace = (try parse_trace_states(gpa, env, text)) orelse return;
    defer trace.deinit(gpa);
    if (trace.state_count < 2) return;
    const pred = trace.row(trace.state_count - 2);
    const fail = trace.row(trace.state_count - 1);
    defer env.reset_scratch();
    const in_m = (try state_in_model(env, pred, fail)) orelse return;
    if (!in_m) return;
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(pred, &rows, &acts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return,
    };
    const n = env.var_count();
    var off: usize = 0;
    while (off < rows.items.len) : (off += n) {
        const succ = rows.items[off .. off + n];
        if (try rows_equal(env, succ, fail)) continue;
        const sm = (try state_in_model(env, pred, succ)) orelse return;
        if (!sm) continue;
        for (env.invariants.items) |inv| {
            _ = env.eval_pred(inv, succ, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return,
            };
        }
    }
    res.eval_nested = false;
    assert(res.exit_code() == types.exit_eval_invariant);
}

// ==================================================================== unit tests
