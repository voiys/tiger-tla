//! Witness decoding into model values and independent `eval.ModelEnv` trace replay.
const std = @import("std");
const btor2_types = @import("btor2_types.zig");
const btor2_witness = @import("btor2_witness.zig");
const copy_value_into = @import("core_ir_const.zig").copy_value_into;
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const spec_load = @import("spec_load.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const assert = std.debug.assert;

const Allocator = std.mem.Allocator;
const BtorError = btor2_types.BtorError;
const Bv256 = btor2_types.Bv256;
const ExportedModel = btor2_types.ExportedModel;
const ModelEnv = eval.ModelEnv;
const ParsedWitness = btor2_witness.ParsedWitness;
const ScalarDomain = btor2_types.ScalarDomain;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const VarMeta = btor2_types.VarMeta;
const free_frame_states = btor2_witness.free_frame_states;
const simulate_witness = btor2_witness.simulate_witness;

// ==================================================================== Decode & replay verify

pub fn decode_and_verify_witness(
    gpa: Allocator,
    env: *ModelEnv,
    model: *const ExportedModel,
    witness: *const ParsedWitness,
    diff_trace: bool,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(witness.verdict == .sat);
    const frames = try simulate_witness(gpa, model, witness);
    defer free_frame_states(gpa, frames);
    const start_f: usize = if (model.use_init_done) 1 else 0;
    if (start_f >= frames.len) return error.WitnessInvalid;

    const n = env.var_count();
    var raw_rows: std.ArrayList(ValueId) = .empty;
    defer raw_rows.deinit(gpa);
    for (start_f..frames.len) |f| {
        const row_start = raw_rows.items.len;
        try raw_rows.resize(gpa, row_start + n);
        try decode_frame_row(env, model, frames[f].values, raw_rows.items[row_start..]);
    }
    return replay_and_format_trace(gpa, env, model, raw_rows.items, witness.bad_idx, diff_trace);
}

fn decode_frame_row(
    env: *ModelEnv,
    model: *const ExportedModel,
    state_vals: []const Bv256,
    out_row: []ValueId,
) BtorError!void {
    assert(out_row.len == model.vars.len);
    assert(state_vals.len == model.states.len);
    for (model.vars, 0..) |vm, vi| {
        const decoded = try decode_var_val(env, model.pool, vm, state_vals);
        out_row[vi] = env.pool.promote(decoded) catch return error.EvalFailed;
    }
}

fn import_val(
    env: *ModelEnv,
    src_pool: *const value.ValuePool,
    v: ValueId,
) BtorError!ValueId {
    assert(v != value.none);
    assert(env.pool.consistent());
    return copy_value_into(env.gpa, &env.pool, src_pool, v) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.EvalFailed,
    };
}

fn decode_var_val(
    env: *ModelEnv,
    src_pool: *const value.ValuePool,
    vm: VarMeta,
    state_vals: []const Bv256,
) BtorError!ValueId {
    assert(vm.first_state < state_vals.len);
    assert(env.pool.consistent());
    return switch (vm.kind) {
        .scalar => decode_scalar_val(env, src_pool, vm.scalar, state_vals[vm.first_state]),
        .function => blk: {
            const keys = try env.gpa.alloc(ValueId, vm.fcn_keys.len);
            defer env.gpa.free(keys);
            const vals = try env.gpa.alloc(ValueId, vm.fcn_keys.len);
            defer env.gpa.free(vals);
            for (0..vm.fcn_keys.len) |i| {
                keys[i] = try import_val(env, src_pool, vm.fcn_keys[i]);
                vals[i] = try decode_scalar_val(
                    env,
                    src_pool,
                    vm.scalar,
                    state_vals[vm.first_state + i],
                );
            }
            break :blk env.pool.mk_fcn_pairs(keys, vals) catch return error.EvalFailed;
        },
        .record => blk: {
            const names = try env.gpa.alloc(StrId, vm.rec_fields.len);
            defer env.gpa.free(names);
            const vals = try env.gpa.alloc(ValueId, vm.rec_fields.len);
            defer env.gpa.free(vals);
            for (vm.rec_fields, 0..) |rf, i| {
                names[i] = rf.name;
                vals[i] = try decode_scalar_val(env, src_pool, rf.dom, state_vals[rf.state_idx]);
            }
            break :blk env.pool.mk_record(names, vals) catch return error.EvalFailed;
        },
        .sequence => blk: {
            const len: usize = @intCast(@min(state_vals[vm.first_state].words[0], vm.seq_cap));
            const items = try env.gpa.alloc(ValueId, len);
            defer env.gpa.free(items);
            for (0..len) |i| {
                const raw_el = state_vals[vm.first_state + 1 + i];
                items[i] = try decode_scalar_val(env, src_pool, vm.scalar, raw_el);
            }
            break :blk env.pool.mk_tuple(items) catch return error.EvalFailed;
        },
    };
}

fn decode_scalar_val(
    env: *ModelEnv,
    src_pool: *const value.ValuePool,
    dom: ScalarDomain,
    raw: Bv256,
) BtorError!ValueId {
    assert(dom.width >= 1);
    assert(env.pool.consistent());
    return switch (dom.kind) {
        .boolean => env.pool.mk_bool(!raw.is_zero()),
        .integer => blk: {
            const code = raw.words[0];
            if (code > dom.max_code) return error.WitnessInvalid;
            const iv: i64 = @as(i64, dom.lo) + @as(i64, @intCast(code));
            break :blk env.pool.mk_int(iv) catch return error.EvalFailed;
        },
        .enumeration => blk: {
            const idx = raw.words[0];
            if (idx >= dom.vals.len) return error.WitnessInvalid;
            break :blk try import_val(env, src_pool, dom.vals[@intCast(idx)]);
        },
        .subset => blk: {
            var elems: std.ArrayList(ValueId) = .empty;
            defer elems.deinit(env.gpa);
            for (dom.vals, 0..) |v, i| {
                if (raw.get_bit(@intCast(i))) {
                    try elems.append(env.gpa, try import_val(env, src_pool, v));
                }
            }
            break :blk env.pool.mk_set(elems.items) catch return error.EvalFailed;
        },
    };
}

fn replay_and_format_trace(
    gpa: Allocator,
    env: *ModelEnv,
    model: *const ExportedModel,
    raw_rows: []const ValueId,
    bad_idx: u32,
    diff_trace: bool,
) BtorError!types.CheckResult {
    const n = env.var_count();
    assert(raw_rows.len >= n);
    assert(raw_rows.len % n == 0);
    const total = raw_rows.len / n;
    var trace_rows: std.ArrayList(ValueId) = .empty;
    defer trace_rows.deinit(gpa);
    var trace_acts: std.ArrayList(i32) = .empty;
    defer trace_acts.deinit(gpa);

    const s0 = raw_rows[0..n];
    if (!try verify_init_row(gpa, env, s0)) return error.TraceReplayFailed;
    try trace_rows.appendSlice(gpa, s0);
    try trace_acts.append(gpa, -1);

    var prev = s0;
    for (1..total) |k| {
        const cur = raw_rows[k * n .. (k + 1) * n];
        if (try rows_equal(env, prev, cur)) continue;
        const act_id = (try find_step_action(gpa, env, prev, cur)) orelse
            return error.TraceReplayFailed;
        try trace_rows.appendSlice(gpa, cur);
        try trace_acts.append(gpa, act_id);
        prev = cur;
        if (try check_row_violation(
            gpa,
            env,
            cur,
            trace_rows.items,
            trace_acts.items,
            diff_trace,
        )) |res| {
            return res;
        }
    }
    if (try check_row_violation(
        gpa,
        env,
        prev,
        trace_rows.items,
        trace_acts.items,
        diff_trace,
    )) |res| {
        return res;
    }
    if (bad_idx < model.bads.len and model.bads[bad_idx].kind == .deadlock) {
        if (try is_deadlock_row(gpa, env, prev)) {
            return build_violation_result(
                gpa,
                env,
                .deadlock,
                null,
                "Deadlock reached.",
                trace_rows.items,
                trace_acts.items,
                diff_trace,
            );
        }
    }
    return error.TraceReplayFailed;
}

fn verify_init_row(gpa: Allocator, env: *ModelEnv, row: []const ValueId) BtorError!bool {
    assert(row.len == env.var_count());
    assert(env.frozen);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    env.eval_init(&rows) catch {
        env.reset_scratch();
        return false;
    };
    defer env.reset_scratch();
    const n = row.len;
    const total = rows.items.len / n;
    for (0..total) |k| {
        if (try rows_equal(env, rows.items[k * n .. (k + 1) * n], row)) return true;
    }
    return false;
}

fn find_step_action(
    gpa: Allocator,
    env: *ModelEnv,
    prev: []const ValueId,
    cur: []const ValueId,
) BtorError!?i32 {
    assert(prev.len == env.var_count());
    assert(cur.len == prev.len);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(prev, &rows, &acts) catch {
        env.reset_scratch();
        return null;
    };
    defer env.reset_scratch();
    const n = prev.len;
    for (acts.items, 0..) |ai, k| {
        const cand = rows.items[k * n .. (k + 1) * n];
        if (try rows_equal(env, cand, cur)) return @intCast(ai);
    }
    return null;
}

fn is_deadlock_row(gpa: Allocator, env: *ModelEnv, row: []const ValueId) BtorError!bool {
    assert(row.len == env.var_count());
    assert(env.frozen);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(row, &rows, &acts) catch {
        env.reset_scratch();
        return false;
    };
    defer env.reset_scratch();
    return acts.items.len == 0;
}

fn check_row_violation(
    gpa: Allocator,
    env: *ModelEnv,
    row: []const ValueId,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    diff_trace: bool,
) BtorError!?types.CheckResult {
    assert(row.len == env.var_count());
    assert(trace_acts.len >= 1);
    for (env.invariants.items) |inv| {
        const ok = env.eval_pred(inv, row, null) catch {
            env.reset_scratch();
            return error.EvalFailed;
        };
        env.reset_scratch();
        if (!ok) {
            const pname = env.name_text(inv.name);
            const msg = try std.fmt.allocPrint(gpa, "Invariant {s} is violated.", .{pname});
            defer gpa.free(msg);
            return try build_violation_result(
                gpa,
                env,
                .invariant,
                pname,
                msg,
                trace_rows,
                trace_acts,
                diff_trace,
            );
        }
    }
    return null;
}

fn build_violation_result(
    gpa: Allocator,
    env: *ModelEnv,
    status: types.CheckStatus,
    vname: ?[]const u8,
    msg: []const u8,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    diff_trace: bool,
) BtorError!types.CheckResult {
    const n = env.var_count();
    assert(trace_acts.len >= 1);
    assert(trace_rows.len == trace_acts.len * n);
    const trace_text = try spec_load.format_trace_text(
        gpa,
        env,
        trace_rows,
        trace_acts,
        diff_trace,
    );
    errdefer gpa.free(trace_text);
    const owned_msg = try gpa.dupe(u8, msg);
    errdefer gpa.free(owned_msg);
    const owned_name = if (vname) |vn| try gpa.dupe(u8, vn) else null;
    return .{
        .status = status,
        .violated_name = owned_name,
        .message = owned_msg,
        .trace_text = trace_text,
        .depth = @intCast(trace_acts.len),
        .symbolic_active = true,
        .symbolic_proved = false,
        .symbolic_k = @intCast(trace_acts.len - 1),
    };
}

/// Values that cannot be compared count as different; OOM propagates.
fn rows_equal(env: *ModelEnv, a: []const ValueId, b: []const ValueId) error{OutOfMemory}!bool {
    assert(a.len == b.len);
    assert(env.pool.consistent());
    for (a, b) |va, vb| {
        if (va == vb) continue;
        const eq = env.pool.value_eq(va, vb) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!eq) return false;
    }
    return true;
}
