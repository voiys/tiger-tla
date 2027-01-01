//! Prover: reachability results, state decoding and counterexample formatting over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const prover_types = @import("symbolic_prover_types.zig");
const replay_mod = @import("symbolic_replay.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const collect_lowerer_witnesses = @import("symbolic_driver.zig").collect_lowerer_witnesses;
const format_trace_from_pool = @import("symbolic_driver.zig").format_trace_from_pool;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Prover = @import("symbolic_prover.zig").Prover;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const SymError = schema_mod.SymError;
const ConcreteWitness = replay_mod.ConcreteWitness;
const verify_preds_concrete = replay_mod.verify_preds_concrete;
const VarBinding = prover_types.VarBinding;
const VarDiff = prover_types.VarDiff;
const CtiResult = prover_types.CtiResult;
const ProveResult = prover_types.ProveResult;
const ReachTrace = Prover.ReachTrace;
const VerifiedCti = Prover.VerifiedCti;

const fwd_step_base = @import("symbolic_prover_cti.zig").fwd_step_base;

pub fn decode_and_verify_reach_bidir(
    self: *Prover,
    blow: *Lowerer,
    fstates: []const []SymValId,
    bstates: []const []SymValId,
    f_len: u32,
    b_len: u32,
    extra_row: ?[]const ValueId,
    last_act: ?i32,
    init_step: u32,
) SymError!?ReachTrace {
    const n = self.rt.model.var_count;
    const d: u32 = f_len + b_len;
    assert(blow.solver.has_model);
    assert((extra_row == null) == (last_act == null));
    const trace_len: usize = @as(usize, d) + 1 + @intFromBool(extra_row != null);
    const rows = try self.gpa.alloc(ValueId, trace_len * n);
    errdefer self.gpa.free(rows);
    for (0..d + 1) |t| {
        const st = if (t <= f_len and fstates.len > t)
            fstates[t]
        else
            bstates[d - t];
        for (0..n) |v| rows[t * n + v] = try blow.decode_sym_val(st[v]);
    }
    if (extra_row) |er| {
        assert(er.len == n);
        @memcpy(rows[(d + 1) * n .. (d + 2) * n], er);
    }
    const acts = try self.gpa.alloc(i32, trace_len);
    errdefer self.gpa.free(acts);
    acts[0] = -1;
    if (last_act) |la| acts[d + 1] = la;
    if (self.sym_const_ids.items.len == 0) {
        if (!try self.verify_reach_prefix_bidir(blow, f_len, b_len, rows, acts, init_step)) {
            self.gpa.free(acts);
            self.gpa.free(rows);
            return null;
        }
    } else {
        for (1..d + 1) |t| acts[t] = 0;
    }
    return .{ .rows = rows, .acts = acts };
}

pub fn finish_bmc_reachable(
    self: *Prover,
    old_cti: *CtiResult,
    blow: *Lowerer,
    fstates: []const []SymValId,
    f: u32,
    inv_lits: []const smt.Lit,
) SymError!ProveResult {
    assert(blow.solver.has_model);
    assert(f >= 1);
    assert(fstates.len == f + 1);
    assert(inv_lits.len == self.rt.groups.invariants.len);
    const n = self.rt.model.var_count;
    const rt = (try self.decode_and_verify_reach_bidir(
        blow,
        fstates,
        &.{},
        f,
        0,
        null,
        null,
        0,
    )) orelse return self.finish_triage_unknown(old_cti, f, .verify_failed);
    defer self.gpa.free(rt.rows);
    defer self.gpa.free(rt.acts);
    const s0_vals = rt.rows[(f - 1) * n .. f * n];
    const s1_vals = rt.rows[f * n .. (f + 1) * n];
    const vname = (try self.find_bmc_viol_inv(blow, s1_vals, inv_lits)) orelse
        return self.finish_triage_unknown(old_cti, f, .verify_failed);
    const vc: VerifiedCti = .{ .violated_inv = vname, .act_idx = rt.acts[f] };
    var new_cti = try self.build_cti_two_state(blow, vc, s0_vals, s1_vals);
    errdefer if (new_cti.violated_invariant.len > 0) new_cti.deinit(self.gpa);
    new_cti.reach_depth = f - 1;
    new_cti.triage_depth_explored = f;
    if (self.opts.include_reach_trace) {
        new_cti.reach_trace_text = try format_trace_from_pool(
            self.gpa,
            self.env,
            self.rt.pool.?,
            rt.rows,
            rt.acts,
            self.opts.diff_trace,
        );
    }
    old_cti.deinit(self.gpa);
    old_cti.* = .{ .violated_invariant = &.{} };
    return self.wrap_reachable_result(&new_cti, f - 1);
}

pub fn finish_reachable_zero_concrete(
    self: *Prover,
    cti: *CtiResult,
    s0_vals: []const ValueId,
    cti_act: i32,
    s1_vals: []const ValueId,
    explored: u32,
) SymError!ProveResult {
    const n = self.rt.model.var_count;
    assert(s0_vals.len == n);
    assert(s1_vals.len == n);
    cti.reach_depth = 0;
    cti.triage_depth_explored = explored;
    if (self.opts.include_reach_trace) {
        const rows = try self.gpa.alloc(ValueId, 2 * n);
        defer self.gpa.free(rows);
        @memcpy(rows[0..n], s0_vals);
        @memcpy(rows[n .. 2 * n], s1_vals);
        const acts = [_]i32{ -1, cti_act };
        cti.reach_trace_text = try format_trace_from_pool(
            self.gpa,
            self.env,
            self.rt.pool.?,
            rows,
            &acts,
            self.opts.diff_trace,
        );
    }
    return self.wrap_reachable_result(cti, 0);
}

pub fn wrap_reachable_result(self: *Prover, cti: *CtiResult, reach_d: u32) SymError!ProveResult {
    assert(cti.violated_invariant.len > 0);
    assert(self.rt.groups.invariants.len > 0);
    const msg = try std.fmt.allocPrint(
        self.gpa,
        "Consecution failed on {s} and CTI pre-state s0 is REACHABLE in {d} step(s).",
        .{ cti.violated_invariant, reach_d },
    );
    return self.finish_with_msg(.reachable_bug, true, false, msg, cti);
}

pub fn finish_reachable_bidir(
    self: *Prover,
    cti: *CtiResult,
    blow: *Lowerer,
    fstates: []const []SymValId,
    bstates: []const []SymValId,
    f_len: u32,
    b_len: u32,
    cti_act: i32,
    s1_vals: []const ValueId,
    init_step: u32,
) SymError!ProveResult {
    const d: u32 = f_len + b_len;
    assert(blow.solver.has_model);
    assert(s1_vals.len == self.rt.model.var_count);
    const rt = (try self.decode_and_verify_reach_bidir(
        blow,
        fstates,
        bstates,
        f_len,
        b_len,
        s1_vals,
        cti_act,
        init_step,
    )) orelse return self.finish_triage_unknown(cti, d, .verify_failed);
    defer self.gpa.free(rt.rows);
    defer self.gpa.free(rt.acts);
    cti.reach_depth = d;
    cti.triage_depth_explored = d;
    if (self.opts.include_reach_trace) {
        cti.reach_trace_text = try format_trace_from_pool(
            self.gpa,
            self.env,
            self.rt.pool.?,
            rt.rows,
            rt.acts,
            self.opts.diff_trace,
        );
    }
    return self.wrap_reachable_result(cti, d);
}

pub fn verify_reach_prefix_bidir(
    self: *Prover,
    blow: *Lowerer,
    f_len: u32,
    b_len: u32,
    rows: []const ValueId,
    acts: []i32,
    init_step: u32,
) SymError!bool {
    const n = self.rt.model.var_count;
    const d: u32 = f_len + b_len;
    assert(rows.len >= (d + 1) * n);
    assert(acts.len >= d + 1);
    assert(blow.solver.has_model);
    var step_ws: std.ArrayList(ConcreteWitness) = .empty;
    defer step_ws.deinit(self.gpa);
    try collect_lowerer_witnesses(self.gpa, blow, init_step, &step_ws);
    if (!try verify_preds_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.init,
        rows[0..n],
        null,
        step_ws.items,
    )) return false;
    for (0..d) |t| {
        const cur = rows[t * n .. (t + 1) * n];
        const nxt = rows[(t + 1) * n .. (t + 2) * n];
        const step_id: u32 = if (t < f_len)
            fwd_step_base + @as(u32, @intCast(t)) + 1
        else
            d - @as(u32, @intCast(t));
        const matched = try self.find_concrete_action(blow, cur, nxt, step_id);
        if (matched < 0) return false;
        acts[t + 1] = matched;
    }
    return true;
}

pub fn finish_unreachable(self: *Prover, cti: *CtiResult) SymError!ProveResult {
    assert(cti.violated_invariant.len > 0);
    assert(self.rt.groups.invariants.len > 0);
    const msg = if (cti.unreachable_exact)
        try std.fmt.allocPrint(
            self.gpa,
            "Consecution failed on {s}, but s0 is PROVEN UNREACHABLE (strengthen invariant).",
            .{cti.violated_invariant},
        )
    else
        try std.fmt.allocPrint(
            self.gpa,
            "Consecution failed on {s}; s0 unreachable within depth {d} (strengthen inv).",
            .{ cti.violated_invariant, cti.triage_depth_explored },
        );
    return self.finish_with_msg(.unreachable_strengthen_inv, true, false, msg, cti);
}

pub fn finish_triage_unknown(
    self: *Prover,
    cti: *CtiResult,
    d: u32,
    why: smt.UnknownReason,
) SymError!ProveResult {
    assert(cti.violated_invariant.len > 0);
    assert(self.rt.groups.invariants.len > 0);
    const msg = try std.fmt.allocPrint(
        self.gpa,
        "Consecution failed on {s}, but triage returned unknown ({s}) at depth {d}.",
        .{ cti.violated_invariant, @tagName(why), d },
    );
    return self.finish_with_msg(.unknown, true, false, msg, cti);
}

pub fn make_proved(self: *Prover) SymError!ProveResult {
    assert(self.rt.groups.invariants.len > 0);
    assert(self.var_schemas.len == self.rt.model.var_count);
    const msg = try std.fmt.allocPrint(
        self.gpa,
        "Proved inductive invariant ({d} invariant(s)): Initiation and Consecution both hold.",
        .{self.rt.groups.invariants.len},
    );
    return self.finish_with_msg(.proved, true, true, msg, null);
}

pub fn make_unknown(
    self: *Prover,
    init_proved: bool,
    comptime fmt: []const u8,
    args: anytype,
) SymError!ProveResult {
    assert(fmt.len > 0);
    assert(self.rt.ready);
    const msg = try std.fmt.allocPrint(self.gpa, fmt, args);
    return .{
        .triage = .unknown,
        .initiation_proved = init_proved,
        .consecution_proved = false,
        .invariants_checked = @intCast(self.rt.groups.invariants.len),
        .message = msg,
    };
}

pub fn decode_state(self: *Prover, low: *Lowerer, st: []const SymValId) SymError![]ValueId {
    assert(low.solver.has_model);
    assert(st.len == self.rt.model.var_count);
    assert(st.len > 0);
    const out = try self.gpa.alloc(ValueId, st.len);
    errdefer self.gpa.free(out);
    for (st, 0..) |sv, i| out[i] = try low.decode_sym_val(sv);
    return out;
}

pub fn decode_param_ints(self: *Prover, low: *Lowerer) SymError![]i128 {
    assert(low.solver.has_model);
    assert(low.sym_consts.count() == self.sym_const_ids.items.len);
    const n = self.sym_const_ids.items.len;
    const out = try self.gpa.alloc(i128, n);
    errdefer self.gpa.free(out);
    for (self.sym_const_ids.items, 0..) |sid, i| {
        const sv = low.sym_consts.get(sid) orelse return error.Unsupported;
        out[i] = try low.eval_lin_model(low.vals.items[sv].int_v);
    }
    return out;
}

pub fn pin_sym_consts(self: *Prover, low: *Lowerer, vals: []const i128) SymError!void {
    assert(vals.len == self.sym_const_ids.items.len);
    assert(low.sym_consts.count() == vals.len);
    for (self.sym_const_ids.items, vals) |sid, iv| {
        const sv = low.sym_consts.get(sid) orelse return error.Unsupported;
        const le = low.vals.items[sv].int_v;
        const eq = try low.solver.mk_eq(low.lin_slice(le), le.offset, &.{}, iv);
        try low.solver.assert_lit(eq);
    }
}

pub fn build_cti_init(
    self: *Prover,
    low: *Lowerer,
    vname: StrId,
    s0_vals: []const ValueId,
) SymError!CtiResult {
    assert(vname != invalid);
    assert(s0_vals.len == self.rt.model.var_count);
    assert(low.solver.has_model);
    const inv_copy = try self.gpa.dupe(u8, self.env.name_text(vname));
    errdefer self.gpa.free(inv_copy);
    const pre = try self.format_state_bindings(s0_vals);
    errdefer prover_types.free_owned_slice(VarBinding, self.gpa, pre);
    const params = try self.format_param_bindings(low);
    return .{
        .violated_invariant = inv_copy,
        .pre_state = pre,
        .param_bindings = params,
    };
}

pub fn build_cti_two_state(
    self: *Prover,
    low: *Lowerer,
    vc: VerifiedCti,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
) SymError!CtiResult {
    assert(vc.violated_inv != invalid);
    assert(s0_vals.len == s1_vals.len);
    assert(low.solver.has_model);
    const inv_copy = try self.gpa.dupe(u8, self.env.name_text(vc.violated_inv));
    errdefer self.gpa.free(inv_copy);
    const act_copy: ?[]u8 = if (vc.act_idx >= 0) blk: {
        const a = self.rt.groups.actions[@intCast(vc.act_idx)];
        break :blk try self.gpa.dupe(u8, self.env.name_text(a.name));
    } else null;
    errdefer if (act_copy) |a| self.gpa.free(a);
    const pre = try self.format_state_bindings(s0_vals);
    errdefer prover_types.free_owned_slice(VarBinding, self.gpa, pre);
    const post = try self.format_state_bindings(s1_vals);
    errdefer prover_types.free_owned_slice(VarBinding, self.gpa, post);
    const diffs = try self.build_diff_vars(s0_vals, s1_vals, pre, post);
    errdefer prover_types.free_owned_slice(VarDiff, self.gpa, diffs);
    const params = try self.format_param_bindings(low);
    return .{
        .violated_invariant = inv_copy,
        .action_name = act_copy,
        .pre_state = pre,
        .post_state = post,
        .diff_vars = diffs,
        .param_bindings = params,
    };
}

pub fn format_state_bindings(self: *Prover, vals: []const ValueId) SymError![]VarBinding {
    assert(vals.len == self.rt.model.var_count);
    assert(vals.len > 0);
    const pool = self.rt.pool.?;
    var list = try self.gpa.alloc(VarBinding, vals.len);
    var built: usize = 0;
    errdefer {
        for (list[0..built]) |*b| b.deinit(self.gpa);
        self.gpa.free(list);
    }
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(self.gpa);
    for (self.rt.model.var_names, vals, 0..) |v, val, i| {
        buf.clearRetainingCapacity();
        pool.format_value(val, &buf) catch return error.EvalFailed;
        const nm = try self.gpa.dupe(u8, self.env.name_text(v));
        errdefer self.gpa.free(nm);
        const vs = try self.gpa.dupe(u8, buf.items);
        list[i] = .{ .name = nm, .value = vs };
        built += 1;
    }
    return list;
}

pub fn build_diff_vars(
    self: *Prover,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
    pre: []const VarBinding,
    post: []const VarBinding,
) SymError![]VarDiff {
    assert(s0_vals.len == s1_vals.len);
    assert(pre.len == post.len);
    assert(s0_vals.len == pre.len);
    const pool = self.rt.pool.?;
    var list: std.ArrayList(VarDiff) = .empty;
    errdefer {
        for (list.items) |*d| d.deinit(self.gpa);
        list.deinit(self.gpa);
    }
    for (s0_vals, s1_vals, 0..) |v0, v1, i| {
        const same = v0 == v1 or (pool.value_eq(v0, v1) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => false,
        });
        if (same) continue;
        const nm = try self.gpa.dupe(u8, pre[i].name);
        errdefer self.gpa.free(nm);
        const bf = try self.gpa.dupe(u8, pre[i].value);
        errdefer self.gpa.free(bf);
        const af = try self.gpa.dupe(u8, post[i].value);
        try list.append(self.gpa, .{ .name = nm, .before = bf, .after = af });
    }
    return list.toOwnedSlice(self.gpa);
}

pub fn format_param_bindings(self: *Prover, low: *Lowerer) SymError![]VarBinding {
    assert(low.solver.has_model);
    assert(low.sym_consts.count() == self.sym_const_ids.items.len);
    const n = self.sym_const_ids.items.len;
    if (n == 0) return &.{};
    var list = try self.gpa.alloc(VarBinding, n);
    var built: usize = 0;
    errdefer {
        for (list[0..built]) |*b| b.deinit(self.gpa);
        self.gpa.free(list);
    }
    for (self.sym_const_ids.items, 0..) |sid, i| {
        const sv = low.sym_consts.get(sid) orelse return error.Unsupported;
        const iv = try low.eval_lin_model(low.vals.items[sv].int_v);
        const nm = try self.gpa.dupe(u8, self.env.name_text(sid));
        errdefer self.gpa.free(nm);
        const vs = try std.fmt.allocPrint(self.gpa, "{d}", .{iv});
        list[i] = .{ .name = nm, .value = vs };
        built += 1;
    }
    return list;
}
