//! Counterexample metadata and suffix replay for relaxed-level parallel BFS.
//! Zero mutexes, zero `@import("ast.zig")`.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const grs = @import("general_bfs_ck_relaxed_store.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const Checker = @import("general_bfs_checker.zig").Checker;
const Failure = @import("general_bfs_sym_util.zig").Failure;
const BfsError = @import("general_bfs.zig").BfsError;
const LeafId = packed_row.LeafId;
const ValueId = value.ValueId;
const no_parent = fpset_mod.no_parent;
const Ctx = grs.RelaxedCtx;

pub fn free_failure(gpa: std.mem.Allocator, f: *Failure) void {
    if (f.name) |nm| gpa.free(nm);
    if (f.message) |m| gpa.free(m);
    if (f.custom_trace) |ct| gpa.free(ct);
    f.name = null;
    f.message = null;
    f.custom_trace = null;
}

fn check_constraint_err_meta(
    ck: *Checker,
    last_row: []const ValueId,
    ch: []const ValueId,
    ai: i32,
) BfsError!?Failure {
    assert(last_row.len == ck.n);
    assert(ch.len == ck.n);
    const env = ck.env;
    _ = ck.all_hold_compiled(
        env.constraints.items,
        env.compiled.constraints,
        ch,
        null,
        last_row,
    ) catch |err| {
        const pfx = "Evaluating state constraint failed.\n";
        return try ck.spec_eval_failure(err, pfx, no_parent, ch, ai);
    };
    _ = ck.all_hold_compiled(
        env.action_constraints.items,
        env.compiled.action_constraints,
        last_row,
        ch,
        null,
    ) catch |err| {
        const pfx = "Evaluating action constraint failed.\n";
        return try ck.spec_eval_failure(err, pfx, no_parent, ch, ai);
    };
    return null;
}

fn check_inv_and_act_meta(
    ck: *Checker,
    bf: grs.RelaxedFail,
    last_row: []const ValueId,
    ch: []const ValueId,
) BfsError!Failure {
    assert(last_row.len == ck.n);
    assert(ch.len == ck.n);
    const env = ck.env;
    var which: usize = 0;
    const bad_inv = ck.first_false_compiled(
        env.invariants.items,
        env.compiled.invariants,
        ch,
        null,
        &which,
        null,
        null,
    ) catch |err| {
        const at: Checker.Succ = .{
            .sid = bf.sid,
            .lvl = bf.d_v,
            .s = last_row,
            .t = ch,
            .ai = bf.ai,
        };
        var f = try ck.invariant_failure(err, env.invariants.items[which], at, bf.in_model);
        f.queue_adjust = 0;
        return f;
    };
    if (bad_inv) {
        var f = try ck.violation(
            .invariant,
            env.invariants.items[which],
            no_parent,
            ch,
            bf.ai,
            0,
        );
        f.violated_inv_idx = @intCast(which);
        return f;
    }
    const bad_act = ck.first_false_compiled(
        env.implied_actions.items,
        env.compiled.implied_actions,
        last_row,
        ch,
        &which,
        null,
        null,
    ) catch |err| {
        const pfx = "Evaluating action property failed.\n";
        return ck.spec_eval_failure(err, pfx, no_parent, ch, bf.ai);
    };
    if (bad_act) {
        return ck.violation(
            .action_property,
            env.implied_actions.items[which],
            no_parent,
            ch,
            bf.ai,
            0,
        );
    }
    return .{ .status = .runtime_error, .message = try ck.gpa.dupe(u8, "Unknown failure.") };
}

pub fn build_failure_meta(
    ck: *Checker,
    bf: grs.RelaxedFail,
    last_row: []const ValueId,
    extra: ?[]const ValueId,
) BfsError!Failure {
    assert(last_row.len == ck.n);
    const env = ck.env;
    if (bf.kind == .deadlock) {
        return .{ .status = .deadlock, .message = try ck.gpa.dupe(u8, "Deadlock reached.") };
    }
    if (bf.kind == .next_err) {
        var rows: std.ArrayList(ValueId) = .empty;
        var acts: std.ArrayList(u32) = .empty;
        defer rows.deinit(env.gpa);
        defer acts.deinit(env.gpa);
        for (0..env.actions.items.len) |ai| {
            ck.expand_replay_action(@intCast(ai), last_row, &rows, &acts) catch |err| {
                return ck.spec_eval_failure(err, "", no_parent, null, -1);
            };
        }
        return .{ .status = .runtime_error, .message = try ck.gpa.dupe(u8, "Next err.") };
    }
    const ch = extra.?;
    if (bf.kind == .constraint_err) {
        if (try check_constraint_err_meta(ck, last_row, ch, bf.ai)) |f| return f;
    }
    return check_inv_and_act_meta(ck, bf, last_row, ch);
}

pub fn mat_promote(ck: *Checker, slots: []const LeafId, out: *std.ArrayList(ValueId)) !void {
    assert(slots.len == ck.packed_schema.total_slots);
    var mat_buf: [packed_row.max_vars]ValueId = undefined;
    const rv = @import("general_bfs_dispatch.zig").materialize_row_buf(
        &ck.packed_schema,
        &ck.packed_leaves,
        null,
        &ck.env.pool,
        slots,
        &mat_buf,
    ) catch return error.OutOfMemory;
    try out.ensureUnusedCapacity(ck.gpa, rv.len);
    for (rv) |v| out.appendAssumeCapacity(ck.env.pool.promote(v) catch return error.OutOfMemory);
}

fn replay_suffix_step(
    ck: *Checker,
    ctx: *const Ctx,
    want_cid: u32,
    parent_act: i32,
    path: *std.ArrayList(ValueId),
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) BfsError!void {
    const n = ck.n;
    const stride = ck.packed_schema.total_slots;
    assert(path.items.len >= n);
    assert(parent_act >= 0);
    const cur = path.items[path.items.len - n ..][0..n];
    rows.clearRetainingCapacity();
    acts.clearRetainingCapacity();
    ck.expand_replay_action(@intCast(parent_act), cur, rows, acts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => @panic("Next failed while replaying relaxed counterexample"),
    };
    var slot_buf: [packed_row.max_flat_slots]LeafId = undefined;
    const slots = slot_buf[0..stride];
    for (0..acts.items.len) |k| {
        const cand = rows.items[k * n ..][0..n];
        for (0..n) |vi| {
            const st = ck.packed_schema.var_slot_start[vi];
            const cnt = ck.packed_schema.var_slot_count[vi];
            packed_row.pack_node_master(
                &ck.packed_schema,
                &ck.packed_leaves,
                ck.gpa,
                &ck.env.pool,
                ck.packed_schema.var_roots[vi],
                cand[vi],
                slots[st..][0..cnt],
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => @panic("Pack failed while replaying relaxed counterexample"),
            };
        }
        const acc = packed_row.slot_fp_full(&ck.packed_schema, &ck.packed_leaves, slots);
        const cand_fp = fast_fpset_mod.mix128(acc);
        if (ctx.visited.lookup(cand_fp, ctx.canon_shards) == want_cid) {
            for (cand) |v| {
                const pv = ck.env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => @panic("Promote failed while replaying relaxed CE"),
                };
                path.appendAssumeCapacity(pv);
            }
            return;
        }
    }
    @panic("Missing successor while replaying relaxed counterexample");
}

pub fn reconstruct_failure(ck: *Checker, ctx: *const Ctx, bf: grs.RelaxedFail) BfsError!Failure {
    const gpa = ck.gpa;
    const n = ck.n;
    assert(n > 0);
    assert(bf.sid != no_parent);
    var suffix: std.ArrayList(u32) = .empty;
    defer suffix.deinit(gpa);
    var cur_cid = bf.sid;
    while (true) {
        try suffix.append(gpa, cur_cid);
        const p = ctx.get_canon(cur_cid).parent_cid;
        if (p == no_parent) break;
        cur_cid = p;
    }
    std.mem.reverse(u32, suffix.items);
    var prefix: std.ArrayList(Checker.TraceStep) = .empty;
    defer prefix.deinit(gpa);
    var psid = ctx.seed_orig.get(suffix.items[0]).?;
    while (psid != no_parent) {
        const rec = ck.get_trace_rec(psid) catch unreachable;
        try prefix.append(gpa, .{ .sid = psid, .ordinal = rec.ordinal, .step_act = rec.step_act });
        psid = rec.parent;
    }
    std.mem.reverse(Checker.TraceStep, prefix.items);
    var path: std.ArrayList(ValueId) = .empty;
    defer path.deinit(gpa);
    try path.ensureTotalCapacity(gpa, @as(usize, bf.d_v) * n);
    var actions: std.ArrayList(i32) = .empty;
    defer actions.deinit(gpa);
    try actions.ensureTotalCapacity(gpa, prefix.items.len + suffix.items.len);
    path.appendSliceAssumeCapacity(ck.states.items[@as(usize, prefix.items[0].sid) * n ..][0..n]);
    actions.appendAssumeCapacity(-1);
    var replay_arena: frontier_mod.ValueArena = .{};
    std.mem.swap(frontier_mod.ValueArena, &replay_arena, &ck.env.pool.arenas[1]);
    defer {
        ck.env.reset_scratch();
        std.mem.swap(frontier_mod.ValueArena, &replay_arena, &ck.env.pool.arenas[1]);
        frontier_mod.Frontier.release_arena(&replay_arena, ck.env.gpa);
    }
    ck.env.reset_scratch();
    try ck.trace_replay_steps(prefix.items, &path, &actions);
    var rows: std.ArrayList(ValueId) = .empty;
    var acts: std.ArrayList(u32) = .empty;
    defer rows.deinit(ck.env.gpa);
    defer acts.deinit(ck.env.gpa);
    for (suffix.items[1..]) |cid| {
        const pact = ctx.get_canon(cid).parent_act;
        try replay_suffix_step(ck, ctx, cid, pact, &path, &rows, &acts);
        actions.appendAssumeCapacity(pact);
        ck.env.reset_scratch();
    }
    var extra_vals: std.ArrayList(ValueId) = .empty;
    defer extra_vals.deinit(gpa);
    if (bf.child_slots.len > 0) try mat_promote(ck, bf.child_slots, &extra_vals);
    const last_row = path.items[path.items.len - n ..][0..n];
    const extra_opt: ?[]const ValueId =
        if (extra_vals.items.len > 0) extra_vals.items else null;
    var f = try build_failure_meta(ck, bf, last_row, extra_opt);
    errdefer free_failure(gpa, &f);
    f.extra_row = extra_opt;
    f.extra_act = bf.ai;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try ck.emit_replayed_trace(&out, actions.items.len, path.items, actions.items, f);
    f.custom_trace = try out.toOwnedSlice(gpa);
    f.extra_row = null;
    f.trace_to = no_parent;
    return f;
}
