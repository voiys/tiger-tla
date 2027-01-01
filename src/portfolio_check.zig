//! Shared hunter checking: predicate hits, admissibility, and independent trace replay.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const pc = @import("portfolio_coord.zig");
const sim_comp = @import("simulate_compiled.zig");
const spec_load = @import("spec_load.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;

pub const HitKind = struct {
    status: types.CheckStatus,
    pred_idx: u32 = invalid,
    name: ?[]const u8 = null,
    msg: []u8,
};

/// The first of `preds` that is false at (`cur`, `nxt`) as a hit of `status`; null when all
/// hold (or one cannot be evaluated). `label` heads the message.
fn first_violated(
    gpa: Allocator,
    env: *ModelEnv,
    preds: []const eval.Pred,
    status: types.CheckStatus,
    label: []const u8,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) error{OutOfMemory}!?HitKind {
    assert(cur.len == env.var_count());
    assert(status == .invariant or status == .property or status == .action_property);
    for (preds, 0..) |p, i| {
        const ok = env.eval_pred(p, cur, nxt) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        if (ok) continue;
        const pname = env.name_text(p.name);
        return .{
            .status = status,
            .pred_idx = @intCast(i),
            .name = pname,
            .msg = try std.fmt.allocPrint(gpa, "{s} {s} is violated.", .{ label, pname }),
        };
    }
    return null;
}

pub fn check_init_preds(
    gpa: Allocator,
    env: *ModelEnv,
    row: []const ValueId,
) error{OutOfMemory}!?HitKind {
    assert(row.len == env.var_count());
    assert(env.frozen);
    const inv = env.invariants.items;
    if (try first_violated(gpa, env, inv, .invariant, "Invariant", row, null)) |hit| return hit;
    const imp = env.implied_inits.items;
    return try first_violated(gpa, env, imp, .property, "Property", row, null);
}

pub fn check_step_preds(
    gpa: Allocator,
    env: *ModelEnv,
    s: []const ValueId,
    t: []const ValueId,
) error{OutOfMemory}!?HitKind {
    assert(s.len == env.var_count());
    assert(t.len == s.len);
    assert(env.frozen);
    const inv = env.invariants.items;
    if (try first_violated(gpa, env, inv, .invariant, "Invariant", t, null)) |hit| return hit;
    const act = env.implied_actions.items;
    return try first_violated(gpa, env, act, .action_property, "Action property", s, t);
}

pub fn state_admissible(
    env: *ModelEnv,
    s: ?[]const ValueId,
    t: []const ValueId,
) error{OutOfMemory}!bool {
    assert(t.len == env.var_count());
    assert(env.frozen);
    for (env.constraints.items) |c| {
        const ok = env.eval_pred(c, t, null) catch |err|
            return oom_or_false(err);
        if (!ok) return false;
    }
    if (s) |prev| {
        for (env.action_constraints.items) |ac| {
            const ok = env.eval_pred(ac, prev, t) catch |err|
                return oom_or_false(err);
            if (!ok) return false;
        }
    }
    return true;
}

fn first_violated_vm(
    gpa: Allocator,
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    preds: []const eval.Pred,
    compiled: []const general_ir.CompiledPred,
    status: types.CheckStatus,
    label: []const u8,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
    pins_action: ?general_ir.CompiledAction,
) error{OutOfMemory}!?HitKind {
    assert(cur.len == env.var_count());
    assert(status == .invariant or status == .property or status == .action_property);
    if (preds.len == 0) return null;
    var which: usize = 0;
    const bad = sim_comp.first_false_unpacked(
        vm,
        env,
        preds,
        compiled,
        cur,
        nxt,
        s_row,
        pins_action,
        &which,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            env.pool.err_msg.clearRetainingCapacity();
            return null;
        },
    };
    if (!bad) return null;
    const pname = env.name_text(preds[which].name);
    return .{
        .status = status,
        .pred_idx = @intCast(which),
        .name = pname,
        .msg = try std.fmt.allocPrint(gpa, "{s} {s} is violated.", .{ label, pname }),
    };
}

pub fn check_init_preds_vm(
    gpa: Allocator,
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    row: []const ValueId,
) error{OutOfMemory}!?HitKind {
    assert(row.len == env.var_count());
    assert(env.frozen);
    if (try first_violated_vm(
        gpa,
        vm,
        env,
        env.invariants.items,
        env.compiled.invariants,
        .invariant,
        "Invariant",
        row,
        null,
        null,
        null,
    )) |hit| return hit;
    return first_violated_vm(
        gpa,
        vm,
        env,
        env.implied_inits.items,
        &.{},
        .property,
        "Property",
        row,
        null,
        null,
        null,
    );
}

pub fn check_step_preds_vm(
    gpa: Allocator,
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s: []const ValueId,
    t: []const ValueId,
    ai: u32,
) error{OutOfMemory}!?HitKind {
    assert(s.len == env.var_count());
    assert(t.len == s.len);
    assert(env.frozen);
    const pins: ?general_ir.CompiledAction = if (ai < env.compiled.actions.len)
        env.compiled.actions[ai]
    else
        null;
    if (try first_violated_vm(
        gpa,
        vm,
        env,
        env.invariants.items,
        env.compiled.invariants,
        .invariant,
        "Invariant",
        t,
        null,
        s,
        pins,
    )) |hit| return hit;
    return first_violated_vm(
        gpa,
        vm,
        env,
        env.implied_actions.items,
        env.compiled.implied_actions,
        .action_property,
        "Action property",
        s,
        t,
        null,
        null,
    );
}

pub const hunter_jit_thresh: u64 = 2000;

pub fn flush_hunter_stats(coord: *pc.RaceCoord, generated: u64, pending: *u64) void {
    assert(pending.* <= generated);
    assert(pending.* <= 1 << 40);
    if (pending.* == 0) return;
    _ = coord.hunter_states.fetchAdd(pending.*, .monotonic);
    pending.* = 0;
}

pub fn maybe_tier_up_hunter_jit(
    gpa: Allocator,
    env: *ModelEnv,
    vm: *const general_ir.VmExec,
) error{OutOfMemory}!void {
    assert(env.frozen);
    assert(env.var_count() > 0);
    if (env.compiled.jit_tried or vm.interp_steps < hunter_jit_thresh) return;
    try env.compiled.ensure_jit(gpa, &env.pool);
}

pub fn collect_hunter_inits(
    hunter: anytype,
    hit_row_out: *[]const ValueId,
) error{OutOfMemory}!?HitKind {
    const env = hunter.env;
    const n = env.var_count();
    assert(n > 0);
    assert(env.frozen);
    hunter.rows.clearRetainingCapacity();
    env.eval_init(&hunter.rows) catch {
        env.reset_scratch();
        return null;
    };
    const total = hunter.rows.items.len / n;
    for (0..total) |k| {
        if (hunter.coord.is_done()) return null;
        const r = hunter.rows.items[k * n .. (k + 1) * n];
        hunter.generated += 1;
        hunter.pending_states += 1;
        if (try check_init_preds_vm(hunter.gpa, &hunter.vm, env, r)) |hit| {
            hit_row_out.* = r;
            return hit;
        }
        if (!try state_admissible_vm(&hunter.vm, env, null, r)) continue;
        try promote_row_soft(hunter.gpa, env, &hunter.starts, r);
    }
    return null;
}

pub fn state_admissible_vm(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s: ?[]const ValueId,
    t: []const ValueId,
) error{OutOfMemory}!bool {
    assert(t.len == env.var_count());
    assert(env.frozen);
    if (env.constraints.items.len > 0) {
        const ok = sim_comp.all_hold_unpacked(
            vm,
            env,
            env.constraints.items,
            env.compiled.constraints,
            t,
            null,
            s,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            env.pool.err_msg.clearRetainingCapacity();
            return false;
        };
        if (!ok) return false;
    }
    if (s) |prev| {
        if (env.action_constraints.items.len > 0) {
            return sim_comp.all_hold_unpacked(
                vm,
                env,
                env.action_constraints.items,
                env.compiled.action_constraints,
                prev,
                t,
                null,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                env.pool.err_msg.clearRetainingCapacity();
                return false;
            };
        }
    }
    return true;
}

/// Independently replays `[S_0, ..., S_k]` from `Init` -> violation on `env` before publishing.
pub fn verify_and_build_result(
    gpa: Allocator,
    env: *ModelEnv,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    hit: HitKind,
    generated: u64,
    diff_trace: bool,
) error{OutOfMemory}!?types.CheckResult {
    const n = env.var_count();
    assert(trace_acts.len >= 1);
    assert(trace_rows.len == trace_acts.len * n);
    const replayed = replay_verify_trace(gpa, env, trace_rows, trace_acts, hit) catch |err| {
        gpa.free(hit.msg);
        return err;
    };
    if (!replayed) {
        gpa.free(hit.msg);
        return null;
    }
    // From here `hit.msg` is ours until it moves into the result on success.
    errdefer gpa.free(hit.msg);
    const trace_text = try spec_load.format_trace_text(
        gpa,
        env,
        trace_rows,
        trace_acts,
        diff_trace,
    );
    errdefer gpa.free(trace_text);
    const vname = if (hit.name) |nm| try gpa.dupe(u8, nm) else null;
    return .{
        .status = hit.status,
        .violated_name = vname,
        .message = hit.msg,
        .trace_text = trace_text,
        .generated = generated,
        .depth = @intCast(trace_acts.len),
    };
}

fn replay_verify_trace(
    gpa: Allocator,
    env: *ModelEnv,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    hit: HitKind,
) error{OutOfMemory}!bool {
    const n = env.var_count();
    assert(trace_acts.len >= 1);
    assert(trace_rows.len == trace_acts.len * n);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);

    const s0 = trace_rows[0..n];
    env.eval_init(&rows) catch |err| return oom_or_false(err);
    var init_ok = false;
    for (0..rows.items.len / n) |k| {
        if (try rows_eql(env, rows.items[k * n .. (k + 1) * n], s0)) {
            init_ok = true;
            break;
        }
    }
    env.reset_scratch();
    if (!init_ok) return false;
    if (trace_acts.len > 1 and !try state_admissible(env, null, s0)) return false;

    for (1..trace_acts.len) |step| {
        const prev = trace_rows[(step - 1) * n .. step * n];
        const cur = trace_rows[step * n .. (step + 1) * n];
        rows.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        env.eval_next(prev, &rows, &acts) catch |err| return oom_or_false(err);
        var matched = false;
        for (acts.items, 0..) |_, k| {
            if (try rows_eql(env, rows.items[k * n .. (k + 1) * n], cur)) {
                matched = true;
                break;
            }
        }
        env.reset_scratch();
        if (!matched) return false;
        if (step + 1 < trace_acts.len and !try state_admissible(env, prev, cur)) return false;
    }
    return verify_terminal_hit(gpa, env, trace_rows, trace_acts.len, hit);
}

fn verify_terminal_hit(
    gpa: Allocator,
    env: *ModelEnv,
    trace_rows: []const ValueId,
    len: usize,
    hit: HitKind,
) error{OutOfMemory}!bool {
    const n = env.var_count();
    assert(len >= 1);
    assert(trace_rows.len == len * n);
    const last = trace_rows[(len - 1) * n .. len * n];
    defer env.reset_scratch();
    return switch (hit.status) {
        .invariant => blk: {
            if (hit.pred_idx >= env.invariants.items.len) break :blk false;
            const preds = env.invariants.items;
            const ok = env.eval_pred(preds[hit.pred_idx], last, null) catch |err|
                return oom_or_false(err);
            break :blk !ok;
        },
        .property => blk: {
            if (hit.pred_idx >= env.implied_inits.items.len) break :blk false;
            const preds = env.implied_inits.items;
            const ok = env.eval_pred(preds[hit.pred_idx], last, null) catch |err|
                return oom_or_false(err);
            break :blk !ok;
        },
        .action_property => blk: {
            if (len < 2 or hit.pred_idx >= env.implied_actions.items.len) break :blk false;
            const prev = trace_rows[(len - 2) * n .. (len - 1) * n];
            const preds = env.implied_actions.items;
            const ok = env.eval_pred(preds[hit.pred_idx], prev, last) catch |err|
                return oom_or_false(err);
            break :blk !ok;
        },
        .deadlock => blk: {
            var rows: std.ArrayList(ValueId) = .empty;
            defer rows.deinit(gpa);
            var acts: std.ArrayList(u32) = .empty;
            defer acts.deinit(gpa);
            env.eval_next(last, &rows, &acts) catch |err| return oom_or_false(err);
            break :blk acts.items.len == 0;
        },
        else => false,
    };
}

fn rows_eql(env: *ModelEnv, a: []const ValueId, b: []const ValueId) error{OutOfMemory}!bool {
    assert(a.len == b.len);
    assert(env.pool.consistent());
    for (a, b) |va, vb| {
        if (va == vb) continue;
        const same = env.pool.value_eq(va, vb) catch |err| return oom_or_false(err);
        if (!same) return false;
    }
    return true;
}

pub fn promote_row(
    gpa: Allocator,
    env: *ModelEnv,
    dst: *std.ArrayList(ValueId),
    row: []const ValueId,
) eval.Error!void {
    assert(row.len == env.var_count());
    const before = dst.items.len;
    errdefer dst.shrinkRetainingCapacity(before);
    try dst.ensureUnusedCapacity(gpa, row.len);
    for (row) |v| {
        const p = try env.pool.promote(v);
        dst.appendAssumeCapacity(p);
    }
    assert(dst.items.len == before + row.len);
}

pub fn promote_row_soft(
    gpa: Allocator,
    env: *ModelEnv,
    dst: *std.ArrayList(ValueId),
    row: []const ValueId,
) error{OutOfMemory}!void {
    assert(row.len == env.var_count());
    assert(env.frozen);
    promote_row(gpa, env, dst, row) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {},
    };
}

/// An evaluation failure other than `OutOfMemory` means "does not hold"; OOM is forwarded.
fn oom_or_false(err: eval.Error) error{OutOfMemory}!bool {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => false,
    };
}
