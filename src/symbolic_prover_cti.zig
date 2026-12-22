//! Prover: CTI handling, concrete replay and triage over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const prover_types = @import("symbolic_prover_types.zig");
const replay_mod = @import("symbolic_replay.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const collect_lowerer_witnesses = @import("symbolic_driver.zig").collect_lowerer_witnesses;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Prover = @import("symbolic_prover.zig").Prover;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const SymError = schema_mod.SymError;
const ConcreteWitness = replay_mod.ConcreteWitness;
const first_holding_action = replay_mod.first_holding_action;
const verify_preds_concrete = replay_mod.verify_preds_concrete;
const first_failing_inv_concrete = replay_mod.first_failing_inv_concrete;
const CtiResult = prover_types.CtiResult;
const ProveResult = prover_types.ProveResult;
const VerifiedCti = Prover.VerifiedCti;

pub fn handle_cti(
    self: *Prover,
    low: *Lowerer,
    s0: []const SymValId,
    s1: []const SymValId,
    act_lits: []const smt.Lit,
    inv_lits: []const smt.Lit,
) SymError!ProveResult {
    assert(low.solver.has_model);
    assert(s0.len == self.rt.model.var_count);
    assert(s1.len == s0.len);
    const s0_vals = try self.decode_state(low, s0);
    defer self.gpa.free(s0_vals);
    const s1_vals = try self.decode_state(low, s1);
    defer self.gpa.free(s1_vals);
    const param_ints = try self.decode_param_ints(low);
    defer self.gpa.free(param_ints);

    const vc = (try self.verify_cti(low, s0_vals, s1_vals, act_lits, inv_lits)) orelse {
        return self.make_unknown(true, "Consecution CTI rejected during concrete replay.", .{});
    };
    var cti = try self.build_cti_two_state(low, vc, s0_vals, s1_vals);
    errdefer if (cti.violated_invariant.len > 0) cti.deinit(self.gpa);
    return self.triage_cti(&cti, vc.act_idx, s0_vals, s1_vals, param_ints);
}

pub fn verify_cti(
    self: *Prover,
    low: *Lowerer,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
    act_lits: []const smt.Lit,
    inv_lits: []const smt.Lit,
) SymError!?VerifiedCti {
    assert(low.solver.has_model);
    assert(s0_vals.len == s1_vals.len);
    assert(inv_lits.len == self.rt.groups.invariants.len);
    if (self.sym_const_ids.items.len > 0) {
        var act_idx: i32 = -1;
        for (act_lits, 0..) |al, ai| {
            if (low.solver.model_bool(al)) {
                act_idx = @intCast(ai);
                break;
            }
        }
        for (self.rt.groups.invariants, inv_lits) |inv, il| {
            if (!low.solver.model_bool(il)) {
                return .{ .violated_inv = inv.name, .act_idx = act_idx };
            }
        }
        return null;
    }
    return self.verify_cti_concrete(low, s0_vals, s1_vals);
}

pub fn verify_cti_concrete(
    self: *Prover,
    low: *Lowerer,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
) SymError!?VerifiedCti {
    assert(s0_vals.len == self.rt.model.var_count);
    assert(s1_vals.len == s0_vals.len);
    assert(low.solver.has_model);
    if (!try verify_preds_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.invariants,
        s0_vals,
        null,
        &.{},
    )) return null;
    if (!try verify_preds_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.constraints,
        s0_vals,
        null,
        &.{},
    )) return null;
    const act_idx = try self.find_concrete_action(low, s0_vals, s1_vals, 1);
    if (act_idx < 0) return null;
    const bad_inv = (try first_failing_inv_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.invariants,
        s1_vals,
    )) orelse return null;
    return .{ .violated_inv = bad_inv, .act_idx = act_idx };
}

pub fn find_concrete_action(
    self: *Prover,
    low: *Lowerer,
    cur: []const ValueId,
    nxt: []const ValueId,
    step: u32,
) SymError!i32 {
    assert(cur.len == self.rt.model.var_count);
    assert(nxt.len == cur.len);
    assert(low.solver.has_model);
    var step_ws: std.ArrayList(ConcreteWitness) = .empty;
    defer step_ws.deinit(self.gpa);
    try collect_lowerer_witnesses(self.gpa, low, step, &step_ws);
    return first_holding_action(
        self.gpa,
        &self.rt.model,
        self.rt.groups.actions,
        self.rt.pool.?,
        &self.rt.std_ctx,
        cur,
        nxt,
        step_ws.items,
    );
}

pub fn triage_cti(
    self: *Prover,
    cti: *CtiResult,
    cti_act: i32,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
    param_ints: []const i128,
) SymError!ProveResult {
    assert(s0_vals.len == self.rt.model.var_count);
    assert(s1_vals.len == s0_vals.len);
    assert(cti.violated_invariant.len > 0);
    var tlow = try self.make_lowerer();
    defer tlow.deinit();
    try self.pin_sym_consts(&tlow, param_ints);

    var states: std.ArrayList([]SymValId) = .empty;
    defer {
        for (states.items) |st| self.gpa.free(st);
        states.deinit(self.gpa);
    }
    const t0 = try tlow.alloc_state(self.var_schemas);
    try states.append(self.gpa, t0);
    const init_p = try self.encode_init_def(&tlow, t0);
    try tlow.solver.assert_lit(init_p.lit);

    switch (try tlow.solver.solve(&.{})) {
        .unknown => return self.finish_triage_unknown(cti, 0, tlow.solver.last_unknown),
        .unsat => {
            cti.triage_depth_explored = 0;
            cti.unreachable_exact = true;
            return self.finish_unreachable(cti);
        },
        .sat => {},
    }

    var d: u32 = 0;
    while (d <= self.opts.triage_depth) : (d += 1) {
        if (d > 0) try self.unroll_triage_step(&tlow, &states, d);
        const cur = states.items[d];
        const at_s0 = try self.encode_state_eq_concrete(&tlow, cur, s0_vals);
        const ac_ok = if (d > 0)
            try self.encode_action_constraints(&tlow, states.items[d - 1], cur)
        else
            smt.lit_true;
        const goal = try tlow.solver.mk_and(&.{ at_s0, ac_ok });
        switch (try tlow.solver.solve(&.{goal})) {
            .sat => return self.finish_reachable(cti, &tlow, states.items, d, cti_act, s1_vals),
            .unknown => return self.finish_triage_unknown(cti, d, tlow.solver.last_unknown),
            .unsat => {},
        }
        if (d > 0) {
            if (try self.check_triage_bmc_bug(cti, &tlow, states.items, d)) |bug_res| {
                return bug_res;
            }
        }
        cti.triage_depth_explored = d;
        if (d > 0 and try tlow.solver.solve(&.{}) == .unsat) {
            cti.unreachable_exact = true;
            return self.finish_unreachable(cti);
        }
        try tlow.solver.assert_lit(smt.neg(at_s0));
    }
    cti.unreachable_exact = try self.check_garden_of_eden(s0_vals, param_ints);
    return self.finish_unreachable(cti);
}

pub fn unroll_triage_step(
    self: *Prover,
    tlow: *Lowerer,
    states: *std.ArrayList([]SymValId),
    d: u32,
) SymError!void {
    assert(d >= 1);
    assert(states.items.len == d);
    assert(self.rt.groups.actions.len > 0);
    const prev = states.items[d - 1];
    try tlow.solver.assert_lit(try self.encode_constraints(tlow, prev));
    if (d > 1) {
        const ac = try self.encode_action_constraints(tlow, states.items[d - 2], prev);
        try tlow.solver.assert_lit(ac);
    }
    const td = try tlow.alloc_state(self.var_schemas);
    errdefer self.gpa.free(td);
    var disj: std.ArrayList(smt.Lit) = .empty;
    defer disj.deinit(self.gpa);
    for (self.rt.groups.actions) |a| {
        try disj.append(self.gpa, try tlow.lower_pred(a.root, prev, td, .pos, d, true));
    }
    try tlow.solver.assert_lit(try tlow.solver.mk_or(disj.items));
    try states.append(self.gpa, td);
}

pub fn check_triage_bmc_bug(
    self: *Prover,
    cti: *CtiResult,
    tlow: *Lowerer,
    states: []const []SymValId,
    d: u32,
) SymError!?ProveResult {
    assert(d >= 1);
    assert(states.len == d + 1);
    assert(self.rt.groups.invariants.len > 0);
    const cur = states[d];
    const inv_lits = try self.gpa.alloc(smt.Lit, self.rt.groups.invariants.len);
    defer self.gpa.free(inv_lits);
    var bad_disj: std.ArrayList(smt.Lit) = .empty;
    defer bad_disj.deinit(self.gpa);
    var used_sk = false;
    for (self.rt.groups.invariants, 0..) |inv, ii| {
        const lit = try tlow.lower_pred(inv.root, cur, null, .neg, 0, false);
        if (tlow.used_skolem) used_sk = true;
        inv_lits[ii] = lit;
        try bad_disj.append(self.gpa, smt.neg(lit));
    }
    const bad_d = try tlow.solver.mk_or(bad_disj.items);
    return switch (try tlow.solver.solve(&.{bad_d})) {
        .sat => try self.finish_bmc_reachable(cti, tlow, states, d, inv_lits),
        .unknown => try self.finish_triage_unknown(cti, d, tlow.solver.last_unknown),
        .unsat => blk: {
            if (!used_sk) try tlow.solver.assert_lit(smt.neg(bad_d));
            break :blk null;
        },
    };
}

pub fn find_bmc_viol_inv(
    self: *Prover,
    tlow: *Lowerer,
    s1_vals: []const ValueId,
    inv_lits: []const smt.Lit,
) SymError!?StrId {
    assert(tlow.solver.has_model);
    assert(s1_vals.len == self.rt.model.var_count);
    assert(inv_lits.len == self.rt.groups.invariants.len);
    if (self.sym_const_ids.items.len > 0) return self.first_model_viol_inv(tlow, inv_lits);
    return first_failing_inv_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.invariants,
        s1_vals,
    );
}
