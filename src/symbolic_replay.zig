//! Concrete counterexample replay and trace formatting helpers for the symbolic backend.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const simulate = @import("simulate.zig");
const schema_mod = @import("symbolic_schema.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_call_depth = schema_mod.max_call_depth;
const const_eval_budget = schema_mod.const_eval_budget;
const SymError = schema_mod.SymError;

pub const ConcreteWitness = struct {
    quant_node: NodeId,
    var_name: StrId,
    val: ValueId,
};

/// Independently verifies `pred` on `(cur, nxt)` through `eval.ModelEnv`.
/// For steps without huge Skolemized `\E`, calls `env.eval_pred` directly.
/// When Skolem witnesses are present (e.g. `\E amt \in 1..10^9 : ...`), checks `w \in eval(S)`
/// and verifies the body with `v := w` bound via `env.bind_const` (zero enumeration, 100% sound!).
pub fn eval_pred_bounded(
    env: *ModelEnv,
    node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(node != invalid and cur.len == env.var_count());
    const prev = env.step_budget;
    env.step_budget = const_eval_budget;
    defer env.step_budget = prev;
    return env.eval_pred(.{ .name = env.vars.items[0], .node = node, .env = env_id }, cur, nxt);
}

/// Index of the first action that holds concretely between `cur` and `nxt`, or -1. Replay
/// failures other than out-of-memory count as "does not hold".
pub fn first_holding_action(
    gpa: Allocator,
    env: *ModelEnv,
    cur: []const ValueId,
    nxt: []const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!i32 {
    assert(cur.len == env.var_count() and nxt.len == cur.len);
    assert(env.frozen);
    for (env.actions.items, 0..) |a, ai| {
        const ok = verify_pred_concrete(gpa, env, a.node, a.env, cur, nxt, witnesses) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            continue;
        };
        if (ok) return @intCast(ai);
    }
    return -1;
}

pub fn verify_pred_concrete(
    gpa: Allocator,
    env: *ModelEnv,
    node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(node != invalid and cur.len == env.var_count());
    defer env.reset_scratch();
    if (witnesses.len > 0) {
        return verify_with_witnesses(gpa, env, node, env_id, cur, nxt, witnesses);
    }
    const direct = eval_pred_bounded(env, node, env_id, cur, nxt);
    if (direct) |ok| return ok else |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        env.abort();
        env.reset_scratch();
        return error.EvalFailed;
    }
}

/// Returns true iff every predicate in `preds` holds concretely on `(cur, nxt)`.
pub fn verify_preds_concrete(
    gpa: Allocator,
    env: *ModelEnv,
    preds: []const eval.Pred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(cur.len == env.var_count());
    for (preds) |p| {
        if (!try verify_pred_concrete(gpa, env, p.node, p.env, cur, nxt, witnesses)) return false;
    }
    return true;
}

/// Returns the name of the first invariant violated concretely on `st`, or null.
pub fn first_failing_inv_concrete(
    gpa: Allocator,
    env: *ModelEnv,
    st: []const ValueId,
) SymError!?StrId {
    assert(st.len == env.var_count());
    for (env.invariants.items) |inv| {
        if (!try verify_pred_concrete(gpa, env, inv.node, inv.env, st, null, &.{})) {
            return inv.name;
        }
    }
    return null;
}

const VerifyGoal = struct { node: NodeId, env: u32, depth: u16 };
const VerifyChoice = struct {
    args_start: u32,
    args_len: u32,
    next_idx: u32,
    env: u32,
    depth: u16,
    snap_start: u32,
    snap_len: u32,
};
const VerifyStepOutcome = enum { progress, fail };

fn verify_with_witnesses(
    gpa: Allocator,
    env: *ModelEnv,
    root: NodeId,
    env0: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(root != invalid and witnesses.len > 0);
    var goals: std.ArrayList(VerifyGoal) = .empty;
    defer goals.deinit(gpa);
    var choices: std.ArrayList(VerifyChoice) = .empty;
    defer choices.deinit(gpa);
    var snaps: std.ArrayList(VerifyGoal) = .empty;
    defer snaps.deinit(gpa);
    try goals.append(gpa, .{ .node = root, .env = env0, .depth = 0 });
    var steps: u32 = 0;
    while (goals.pop()) |g| : (steps += 1) {
        if (steps >= 2048) return false;
        const out = if (g.depth >= max_call_depth)
            VerifyStepOutcome.fail
        else
            try step_verify_goal(gpa, env, g, cur, nxt, witnesses, &goals, &choices, &snaps);
        if (out == .fail) {
            if (!try backtrack_verify(gpa, env, &goals, &choices, &snaps)) return false;
        }
    }
    return true;
}

fn step_verify_goal(
    gpa: Allocator,
    env: *ModelEnv,
    g: VerifyGoal,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
    goals: *std.ArrayList(VerifyGoal),
    choices: *std.ArrayList(VerifyChoice),
    snaps: *std.ArrayList(VerifyGoal),
) SymError!VerifyStepOutcome {
    assert(g.node != invalid and cur.len == env.var_count());
    switch (env.node(g.node)) {
        .label => |lb| {
            try goals.append(gpa, .{ .node = lb.body, .env = g.env, .depth = g.depth });
            return .progress;
        },
        .quant => |q| if (!q.is_forall) {
            if (try try_verify_quant(gpa, env, q, g, cur, nxt, witnesses, goals)) |out| return out;
        },
        .if_expr => |ie| {
            const cond = eval_pred_clean(env, ie.cond, g.env, cur, nxt) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .fail;
            };
            const br = if (cond) ie.then_br else ie.else_br;
            try goals.append(gpa, .{ .node = br, .env = g.env, .depth = g.depth + 1 });
            return .progress;
        },
        .op => |o| {
            const args = env.node_ids(o.args);
            if (o.kind == .and_op or o.kind == .conj_list) {
                for (args) |a| {
                    try goals.append(gpa, .{ .node = a, .env = g.env, .depth = g.depth + 1 });
                }
                return .progress;
            }
            if (o.kind == .or_op or o.kind == .disj_list) {
                return push_verify_disj(gpa, o.args, g, goals, choices, snaps, args);
            }
        },
        .ident, .apply => {
            if (env.expand_goal(g.node, g.env) catch null) |exp| {
                try env.end_persistent();
                try goals.append(gpa, .{ .node = exp.node, .env = exp.env, .depth = g.depth + 1 });
                return .progress;
            }
        },
        else => {},
    }
    const ok = eval_pred_clean(env, g.node, g.env, cur, nxt) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .fail;
    };
    return if (ok) .progress else .fail;
}

fn try_verify_quant(
    gpa: Allocator,
    env: *ModelEnv,
    q: anytype,
    g: VerifyGoal,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
    goals: *std.ArrayList(VerifyGoal),
) SymError!?VerifyStepOutcome {
    assert(g.node != invalid and !q.is_forall);
    const bs = ast.AstStore.get_slice(ast.Bound, &env.store.bounds, q.bounds);
    var benv = g.env;
    for (bs) |b| {
        if (b.is_tuple or b.set_node == invalid) return null;
        for (env.str_ids(b.names)) |vname| {
            const wval = find_witness(witnesses, g.node, vname) orelse return null;
            const in_dom = try verify_witness_domain(env, b.set_node, benv, cur, nxt, wval);
            if (!in_dom) return .fail;
            benv = env.bind_const(benv, vname, wval) catch return .fail;
        }
    }
    try goals.append(gpa, .{ .node = q.body, .env = benv, .depth = g.depth + 1 });
    return .progress;
}

fn push_verify_disj(
    gpa: Allocator,
    args_r: ast.RangeSlice,
    g: VerifyGoal,
    goals: *std.ArrayList(VerifyGoal),
    choices: *std.ArrayList(VerifyChoice),
    snaps: *std.ArrayList(VerifyGoal),
    args: []const NodeId,
) SymError!VerifyStepOutcome {
    assert(args.len == args_r.len);
    if (args.len == 0) return .fail;
    if (args.len > 1) {
        if (choices.items.len >= 64) return .fail;
        const snap_start: u32 = @intCast(snaps.items.len);
        try snaps.appendSlice(gpa, goals.items);
        try choices.append(gpa, .{
            .args_start = args_r.start,
            .args_len = args_r.len,
            .next_idx = 1,
            .env = g.env,
            .depth = g.depth,
            .snap_start = snap_start,
            .snap_len = @intCast(goals.items.len),
        });
    }
    try goals.append(gpa, .{ .node = args[0], .env = g.env, .depth = g.depth + 1 });
    return .progress;
}

fn backtrack_verify(
    gpa: Allocator,
    env: *const ModelEnv,
    goals: *std.ArrayList(VerifyGoal),
    choices: *std.ArrayList(VerifyChoice),
    snaps: *std.ArrayList(VerifyGoal),
) SymError!bool {
    assert(snaps.items.len < invalid);
    if (choices.items.len == 0) return false;
    const ch = &choices.items[choices.items.len - 1];
    assert(ch.next_idx < ch.args_len);
    const snap = snaps.items[ch.snap_start .. ch.snap_start + ch.snap_len];
    goals.clearRetainingCapacity();
    try goals.appendSlice(gpa, snap);
    const nid = env.store.node_ids.items[ch.args_start + ch.next_idx];
    const ch_env = ch.env;
    const ch_depth = ch.depth;
    ch.next_idx += 1;
    if (ch.next_idx >= ch.args_len) {
        snaps.items.len = ch.snap_start;
        _ = choices.pop();
    }
    try goals.append(gpa, .{ .node = nid, .env = ch_env, .depth = ch_depth + 1 });
    return true;
}

fn eval_pred_clean(
    env: *ModelEnv,
    node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(node != invalid and cur.len == env.var_count());
    const tried = eval_pred_bounded(env, node, env_id, cur, nxt);
    if (tried) |ok| {
        env.reset_scratch();
        return ok;
    } else |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        env.abort();
        env.reset_scratch();
        return err;
    }
}

fn verify_witness_domain(
    env: *ModelEnv,
    set_node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    wval: ValueId,
) SymError!bool {
    assert(set_node != invalid and wval != none_val);
    const sv = env.eval_value(
        .{ .name = env.vars.items[0], .node = set_node, .env = env_id },
        cur,
        nxt,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            env.abort();
            env.reset_scratch();
            return false;
        },
    };
    const in_dom = env.pool.contains(sv, wval) catch false;
    env.reset_scratch();
    return in_dom;
}

fn find_witness(ws: []const ConcreteWitness, qnode: NodeId, vname: StrId) ?ValueId {
    assert(qnode != invalid and vname != invalid);
    for (ws) |w| {
        if (w.quant_node == qnode and w.var_name == vname) return w.val;
    }
    return null;
}

pub fn format_trace(
    gpa: Allocator,
    env: *ModelEnv,
    states: []const ValueId,
    acts: []const i32,
    diff_trace: bool,
) SymError![]u8 {
    const n = env.var_count();
    assert(n > 0 and states.len == acts.len * n);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (acts, 0..) |act, i| {
        const row = states[i * n .. (i + 1) * n];
        const prev: ?[]const ValueId = if (diff_trace and i > 0)
            states[(i - 1) * n .. i * n]
        else
            null;
        const nxt: ?[]const ValueId = if (i + 1 < acts.len)
            states[(i + 1) * n .. (i + 2) * n]
        else
            null;
        try format_trace_state(gpa, env, &out, i + 1, act, row, nxt, prev);
    }
    return out.toOwnedSlice(gpa);
}

fn format_trace_state(
    gpa: Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    num: usize,
    act: i32,
    row: []const ValueId,
    nxt: ?[]const ValueId,
    prev: ?[]const ValueId,
) SymError!void {
    assert(num >= 1 and row.len == env.var_count());
    if (num > 1) try out.append(gpa, '\n');
    try out.print(gpa, "State {d}: ", .{num});
    if (act < 0) {
        try out.appendSlice(gpa, "<Initial predicate>\n");
    } else {
        const a = env.actions.items[@intCast(act)];
        try out.print(gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
        env.loc_text(a.node, out) catch return error.OutOfMemory;
        try out.appendSlice(gpa, ">\n");
    }
    if (env.alias) |al| {
        defer env.reset_scratch();
        const mark = out.items.len;
        if (simulate.write_alias(gpa, env, out, al, row, nxt)) return else |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            out.shrinkRetainingCapacity(mark);
        }
    }
    if (prev) |pr| return format_diff_vars(gpa, env, out, row, pr);
    for (env.vars.items, 0..) |v, k| {
        try append_var_eq(gpa, env, out, row.len > 1, v, row[k]);
    }
}

fn append_var_eq(
    gpa: Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    conj: bool,
    v: StrId,
    val: ValueId,
) SymError!void {
    if (conj) try out.appendSlice(gpa, "/\\ ");
    try out.print(gpa, "{s} = ", .{env.name_text(v)});
    env.pool.format_value(val, out) catch return error.EvalFailed;
    try out.append(gpa, '\n');
}

fn format_diff_vars(
    gpa: Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    row: []const ValueId,
    pr: []const ValueId,
) SymError!void {
    assert(row.len == pr.len and row.len == env.var_count());
    var changed: usize = 0;
    for (row, pr) |rv, pv| {
        const same = rv == pv or (env.pool.value_eq(rv, pv) catch false);
        if (!same) changed += 1;
    }
    if (changed == 0) {
        try out.appendSlice(gpa, "(unchanged)\n");
        return;
    }
    for (env.vars.items, 0..) |v, k| {
        const same = row[k] == pr[k] or (env.pool.value_eq(row[k], pr[k]) catch false);
        if (same) continue;
        try append_var_eq(gpa, env, out, changed > 1, v, row[k]);
    }
}
