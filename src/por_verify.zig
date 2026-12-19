//! Unreduced replay of POR counterexample traces.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;

const ValueArena = @typeInfo(@FieldType(value.ValuePool, "arenas")).array.child;

fn rows_equal(pool: *value.ValuePool, a: []const ValueId, b: []const ValueId) value.Error!bool {
    assert(a.len == b.len);
    assert(pool.consistent());
    for (a, b) |va, vb| {
        if (va == vb and pool.get(va).deep) continue;
        if (!try pool.value_eq(va, vb)) return false;
    }
    return true;
}

fn row_in_list(
    pool: *value.ValuePool,
    needle: []const ValueId,
    rows: []const ValueId,
    n: u32,
) value.Error!bool {
    assert(needle.len == n);
    assert(rows.len % @max(n, 1) == 0);
    if (n == 0) return true;
    const count = rows.len / n;
    var k: usize = 0;
    while (k < count) : (k += 1) {
        const cand = rows[k * n .. (k + 1) * n];
        if (try rows_equal(pool, needle, cand)) return true;
    }
    return false;
}

/// Independently replays a counterexample path (permanent ValueIds, `steps * n`) through unreduced
/// `eval.ModelEnv` and hard-asserts `Init(s_0)`, every `Next(s_i, s_{i+1})`, and either
/// `!Inv(s_last)` (`.invariant`) or `Next(s_last) == empty` (`.deadlock`).
pub fn verify_counterexample_trace(
    env: *ModelEnv,
    path: []const ValueId,
    status: types.CheckStatus,
    violated_inv_idx: u32,
) error{OutOfMemory}!void {
    const n = env.var_count();
    assert(n > 0);
    assert(path.len >= n);
    assert(path.len % n == 0);
    assert(!value.ValuePool.is_scratch(path[0]));
    assert(status == .invariant or status == .deadlock);
    var saved_arena: ValueArena = .{};
    std.mem.swap(ValueArena, &saved_arena, &env.pool.arenas[1]);
    defer {
        env.reset_scratch();
        std.mem.swap(ValueArena, &saved_arena, &env.pool.arenas[1]);
        saved_arena.deinit(env.gpa);
    }
    var tmp_rows: std.ArrayList(ValueId) = .empty;
    var tmp_acts: std.ArrayList(u32) = .empty;
    defer tmp_rows.deinit(env.gpa);
    defer tmp_acts.deinit(env.gpa);

    env.reset_scratch();
    env.eval_init(&tmp_rows) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => unreachable,
    };
    const init_ok = row_in_list(&env.pool, path[0..n], tmp_rows.items, n) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => unreachable,
    };
    assert(init_ok);
    const num_states = path.len / n;
    var step_i: usize = 0;
    while (step_i + 1 < num_states) : (step_i += 1) {
        env.reset_scratch();
        tmp_rows.clearRetainingCapacity();
        tmp_acts.clearRetainingCapacity();
        const cur = path[step_i * n .. (step_i + 1) * n];
        const nxt = path[(step_i + 1) * n .. (step_i + 2) * n];
        env.eval_next(cur, &tmp_rows, &tmp_acts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        const step_ok = row_in_list(&env.pool, nxt, tmp_rows.items, n) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        assert(step_ok);
    }
    const last = path[(num_states - 1) * n .. num_states * n];
    try verify_terminal_state(env, last, status, violated_inv_idx, &tmp_rows, &tmp_acts);
}

fn verify_terminal_state(
    env: *ModelEnv,
    last: []const ValueId,
    status: types.CheckStatus,
    violated_inv_idx: u32,
    tmp_rows: *std.ArrayList(ValueId),
    tmp_acts: *std.ArrayList(u32),
) error{OutOfMemory}!void {
    assert(last.len == env.var_count());
    assert(status == .invariant or status == .deadlock);
    env.reset_scratch();
    if (status == .invariant) {
        assert(violated_inv_idx < env.invariants.items.len);
        const ok = env.eval_pred(env.invariants.items[violated_inv_idx], last, null) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
        assert(!ok);
        return;
    }
    tmp_rows.clearRetainingCapacity();
    tmp_acts.clearRetainingCapacity();
    env.eval_next(last, tmp_rows, tmp_acts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => unreachable,
    };
    assert(tmp_acts.items.len == 0);
}
