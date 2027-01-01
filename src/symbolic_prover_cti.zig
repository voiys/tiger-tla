//! Prover: CTI handling, concrete replay and triage over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir_const = @import("core_ir_const.zig");
const intern = @import("intern.zig");
const prover_frame = @import("symbolic_prover_frame.zig");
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

pub const fwd_step_base: u32 = 0x10000;
const init_step_base: u32 = 0x20000;

const InitCheck = enum(u8) { yes, no, inconclusive };

fn check_init_concrete(self: *Prover, s0_vals: []const ValueId) SymError!InitCheck {
    assert(s0_vals.len == self.rt.model.var_count);
    assert(self.rt.ready);
    if (self.sym_const_ids.items.len > 0) return .inconclusive;
    const ok = verify_preds_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.init,
        s0_vals,
        null,
        &.{},
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .inconclusive,
    };
    return if (ok) .yes else .no;
}

/// Checks for any 1-step bug (`Init -> Next -> ~Inv`) by reusing consecution's `low` solver.
fn try_one_step_bug_in_low(
    self: *Prover,
    low: *Lowerer,
    cctx: Prover.ConsecutionCtx,
    old_cti: *CtiResult,
) SymError!?ProveResult {
    assert(cctx.s0.len == self.rt.model.var_count);
    assert(cctx.s1.len == cctx.s0.len);
    const init_p = try self.encode_init_def_step(low, cctx.s0, init_step_base);
    var assumps: [3]smt.Lit = .{ cctx.bad1, init_p.lit, cctx.ac_s1_lit };
    const n_assumps: usize = if (self.rt.groups.action_constraints.len > 0) 3 else 2;
    if (try low.solver.solve(assumps[0..n_assumps]) != .sat) return null;
    if (cctx.act_def != smt.lit_true and !low.solver.model_bool(cctx.act_def)) return null;
    if (cctx.post_def != smt.lit_true and !low.solver.model_bool(cctx.post_def)) return null;
    const ns0 = try self.decode_state(low, cctx.s0);
    defer self.gpa.free(ns0);
    const ns1 = try self.decode_state(low, cctx.s1);
    defer self.gpa.free(ns1);
    const vc = (try self.verify_cti(low, ns0, ns1, cctx.act_lits, cctx.inv_lits)) orelse
        return null;
    if (self.sym_const_ids.items.len == 0) {
        if (!try self.verify_init_step_concrete(low, init_step_base, ns0)) return null;
    }
    var new_cti = try self.build_cti_two_state(low, vc, ns0, ns1);
    errdefer if (new_cti.violated_invariant.len > 0) new_cti.deinit(self.gpa);
    old_cti.deinit(self.gpa);
    old_cti.* = .{ .violated_invariant = &.{} };
    return try self.finish_reachable_zero_concrete(&new_cti, ns0, vc.act_idx, ns1, 1);
}

pub fn handle_cti(
    self: *Prover,
    low: *Lowerer,
    cctx: Prover.ConsecutionCtx,
) SymError!ProveResult {
    assert(low.solver.has_model);
    assert(cctx.s0.len == self.rt.model.var_count);
    assert(cctx.s1.len == cctx.s0.len);
    const s0_vals = try self.decode_state(low, cctx.s0);
    defer self.gpa.free(s0_vals);
    const s1_vals = try self.decode_state(low, cctx.s1);
    defer self.gpa.free(s1_vals);
    const param_ints = try self.decode_param_ints(low);
    defer self.gpa.free(param_ints);

    const vc = (try self.verify_cti(low, s0_vals, s1_vals, cctx.act_lits, cctx.inv_lits)) orelse {
        return self.make_unknown(true, "Consecution CTI rejected during concrete replay.", .{});
    };
    var cti = try self.build_cti_two_state(low, vc, s0_vals, s1_vals);
    errdefer if (cti.violated_invariant.len > 0) cti.deinit(self.gpa);
    const init_chk = try check_init_concrete(self, s0_vals);
    if (init_chk == .yes) {
        return self.finish_reachable_zero_concrete(&cti, s0_vals, vc.act_idx, s1_vals, 0);
    }
    if (self.opts.triage_depth >= 1) {
        if (try try_one_step_bug_in_low(self, low, cctx, &cti)) |bug_res| {
            return bug_res;
        }
    }
    return self.triage_cti(&cti, vc.act_idx, s0_vals, s1_vals, param_ints, init_chk == .no);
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

/// If `Init` has exactly one concrete state (no symbolic constants), returns its `ValueId`s
/// copied into `self.rt.pool` so `f_0` can be lowered as constants; otherwise returns `null`.
fn unique_concrete_init(self: *Prover) SymError!?[]ValueId {
    assert(self.rt.ready);
    assert(self.env.frozen);
    if (self.sym_const_ids.items.len > 0 or self.env.init_preds.items.len == 0) return null;
    const n: usize = self.rt.model.var_count;
    const r0 = try self.gpa.alloc(ValueId, n);
    defer self.gpa.free(r0);
    const r1 = try self.gpa.alloc(ValueId, n);
    defer self.gpa.free(r1);
    defer {
        if (self.env.drivers.items.len != 0) self.env.abort();
        self.env.reset_scratch();
    }
    self.env.start_init() catch |err| {
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    };
    const has0 = self.env.next_init(r0) catch |err| {
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    };
    if (!has0) return null;
    const out = try self.gpa.alloc(ValueId, n);
    errdefer self.gpa.free(out);
    for (r0, 0..) |v, i| {
        const cp = core_ir_const.copy_value_into(
            self.gpa,
            self.rt.pool.?,
            &self.env.pool,
            v,
        ) catch |err| {
            self.gpa.free(out);
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        };
        out[i] = self.rt.pool.?.promote_keep_lazy(cp) catch |err| {
            self.gpa.free(out);
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        };
    }
    const has1 = self.env.next_init(r1) catch |err| {
        self.gpa.free(out);
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    };
    if (has1) {
        self.gpa.free(out);
        return null;
    }
    const ok = verify_preds_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.init,
        out,
        null,
        &.{},
    ) catch |err| {
        self.gpa.free(out);
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    };
    if (!ok) {
        self.gpa.free(out);
        return null;
    }
    return out;
}

fn make_const_state(
    self: *Prover,
    low: *Lowerer,
    vals: []const ValueId,
) SymError![]SymValId {
    assert(vals.len == self.rt.model.var_count);
    assert(vals.len > 0);
    const st = try self.gpa.alloc(SymValId, vals.len);
    errdefer self.gpa.free(st);
    for (vals, 0..) |cv, i| st[i] = try low.sym_from_const_value(cv);
    return st;
}

fn free_state_list(self: *Prover, list: *std.ArrayList([]SymValId)) void {
    assert(self.rt.ready);
    assert(list.items.len <= 2048);
    for (list.items) |st| self.gpa.free(st);
    list.deinit(self.gpa);
}

fn check_step0_and_goe(
    self: *Prover,
    blow: *Lowerer,
    frame: *const prover_frame.FramePlan,
    bstates: *std.ArrayList([]SymValId),
    cti: *CtiResult,
    cti_act: i32,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
    concrete_init_false: bool,
) SymError!?ProveResult {
    assert(bstates.items.len == 1);
    assert(s0_vals.len == self.rt.model.var_count);
    if (!concrete_init_false) {
        const init0 = try self.encode_init_def_step(blow, bstates.items[0], init_step_base);
        switch (try blow.solver.solve(&.{init0.lit})) {
            .sat => return try self.finish_reachable_bidir(
                cti,
                blow,
                &.{},
                bstates.items,
                0,
                0,
                cti_act,
                s1_vals,
                init_step_base,
            ),
            .unknown => return try self.finish_triage_unknown(cti, 0, blow.solver.last_unknown),
            .unsat => {},
        }
    }
    cti.triage_depth_explored = 0;
    try unroll_backward_step(self, blow, frame, bstates, s0_vals, 1);
    if (blow.solver.unsat_level0) {
        cti.unreachable_exact = true;
        return try self.finish_unreachable(cti);
    }
    return switch (try blow.solver.solve(&.{})) {
        .unsat => blk: {
            cti.unreachable_exact = true;
            break :blk try self.finish_unreachable(cti);
        },
        .unknown => if (self.opts.triage_depth == 0)
            try self.finish_unreachable(cti)
        else
            try self.finish_triage_unknown(cti, 1, blow.solver.last_unknown),
        .sat => if (self.opts.triage_depth == 0) try self.finish_unreachable(cti) else null,
    };
}

/// Runs concrete/SMT `Init(s0)` + 1-step Garden-of-Eden first, then bidirectional
/// meet-in-the-middle (`f_0 ->* f_F == b_B ->* b_0 = s0`) up to `triage_depth`.
/// Backward states NEVER assume `Inv(b_k)`; forward states check `~Inv(f_F)` to catch bugs
/// even when consecution picked an unreachable CTI on an unconstrained variable.
pub fn triage_cti(
    self: *Prover,
    cti: *CtiResult,
    cti_act: i32,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
    param_ints: []const i128,
    concrete_init_false: bool,
) SymError!ProveResult {
    assert(s0_vals.len == self.rt.model.var_count);
    assert(s1_vals.len == s0_vals.len);
    assert(cti.violated_invariant.len > 0);
    var frame = try prover_frame.FramePlan.build(self);
    defer frame.deinit(self.gpa);
    var blow = try self.make_lowerer();
    defer blow.deinit();
    try self.pin_sym_consts(&blow, param_ints);

    var bstates: std.ArrayList([]SymValId) = .empty;
    defer free_state_list(self, &bstates);
    try bstates.append(self.gpa, try make_const_state(self, &blow, s0_vals));
    if (try check_step0_and_goe(
        self,
        &blow,
        &frame,
        &bstates,
        cti,
        cti_act,
        s0_vals,
        s1_vals,
        concrete_init_false,
    )) |res| return res;

    var fstates: std.ArrayList([]SymValId) = .empty;
    defer free_state_list(self, &fstates);
    if (try unique_concrete_init(self)) |init_vals| {
        defer self.gpa.free(init_vals);
        try fstates.append(self.gpa, try make_const_state(self, &blow, init_vals));
    } else {
        const f0 = try blow.alloc_state(self.var_schemas);
        try fstates.append(self.gpa, f0);
        const init_f0 = try self.encode_init_def(&blow, f0);
        try blow.solver.assert_lit(init_f0.lit);
        if (blow.solver.unsat_level0) {
            cti.unreachable_exact = true;
            return self.finish_unreachable(cti);
        }
    }

    var d: u32 = 1;
    while (d <= self.opts.triage_depth) : (d += 1) {
        if (try step_bidir_depth(
            self,
            &blow,
            &frame,
            &fstates,
            &bstates,
            cti,
            cti_act,
            s0_vals,
            s1_vals,
            d,
        )) |res| return res;
    }
    if (try blow.solver.solve(&.{}) == .unsat) cti.unreachable_exact = true;
    return self.finish_unreachable(cti);
}

fn step_bidir_depth(
    self: *Prover,
    blow: *Lowerer,
    frame: *const prover_frame.FramePlan,
    fstates: *std.ArrayList([]SymValId),
    bstates: *std.ArrayList([]SymValId),
    cti: *CtiResult,
    cti_act: i32,
    s0_vals: []const ValueId,
    s1_vals: []const ValueId,
    d: u32,
) SymError!?ProveResult {
    assert(d >= 1);
    assert(fstates.items.len >= 1);
    assert(bstates.items.len >= 2);
    const want_f: u32 = d / 2;
    const want_b: u32 = d - want_f;
    var grew_f = false;
    while (fstates.items.len <= want_f) {
        const nf: u32 = @intCast(fstates.items.len);
        try unroll_forward_step(self, blow, frame, fstates, nf);
        grew_f = true;
    }
    while (bstates.items.len <= want_b) {
        const nb: u32 = @intCast(bstates.items.len);
        try unroll_backward_step(self, blow, frame, bstates, s0_vals, nb);
    }
    if (blow.solver.unsat_level0) {
        cti.unreachable_exact = true;
        return try self.finish_unreachable(cti);
    }
    const meet = try self.encode_states_eq(blow, fstates.items[want_f], bstates.items[want_b]);
    switch (try blow.solver.solve(&.{meet})) {
        .sat => return try self.finish_reachable_bidir(
            cti,
            blow,
            fstates.items,
            bstates.items,
            want_f,
            want_b,
            cti_act,
            s1_vals,
            0,
        ),
        .unknown => return try self.finish_triage_unknown(cti, d, blow.solver.last_unknown),
        .unsat => {},
    }
    if (grew_f) {
        if (try self.check_triage_bmc_bug(cti, blow, fstates.items, want_f)) |bug_res| {
            return bug_res;
        }
    }
    cti.triage_depth_explored = d;
    return null;
}

pub fn unroll_forward_step(
    self: *Prover,
    blow: *Lowerer,
    frame: *const prover_frame.FramePlan,
    fstates: *std.ArrayList([]SymValId),
    f: u32,
) SymError!void {
    assert(f >= 1);
    assert(fstates.items.len == f);
    assert(self.rt.groups.actions.len > 0);
    const prev = fstates.items[f - 1];
    try blow.solver.assert_lit(try self.encode_constraints(blow, prev));
    const nxt = try blow.alloc_state(self.var_schemas);
    errdefer self.gpa.free(nxt);
    var disj: std.ArrayList(smt.Lit) = .empty;
    defer disj.deinit(self.gpa);
    const fstep = fwd_step_base + f;
    for (self.rt.groups.actions) |a| {
        try disj.append(self.gpa, try blow.lower_pred(a.root, prev, nxt, .pos, fstep, true));
    }
    try blow.solver.assert_lit(try blow.solver.mk_or(disj.items));
    try prover_frame.emit_frame_axioms(self, frame, blow, prev, nxt, disj.items);
    try blow.solver.assert_lit(try self.encode_action_constraints(blow, prev, nxt));
    try fstates.append(self.gpa, nxt);
}

pub fn unroll_backward_step(
    self: *Prover,
    blow: *Lowerer,
    frame: *const prover_frame.FramePlan,
    bstates: *std.ArrayList([]SymValId),
    s0_vals: []const ValueId,
    k: u32,
) SymError!void {
    assert(k >= 1);
    assert(bstates.items.len == k);
    assert(self.rt.groups.actions.len > 0);
    const nxt = bstates.items[k - 1];
    const prev = try blow.alloc_state(self.var_schemas);
    errdefer self.gpa.free(prev);
    try blow.solver.assert_lit(try self.encode_constraints(blow, prev));
    var disj: std.ArrayList(smt.Lit) = .empty;
    defer disj.deinit(self.gpa);
    for (self.rt.groups.actions) |a| {
        try disj.append(self.gpa, try blow.lower_pred(a.root, prev, nxt, .pos, k, true));
    }
    try blow.solver.assert_lit(try blow.solver.mk_or(disj.items));
    try prover_frame.emit_frame_axioms(self, frame, blow, prev, nxt, disj.items);
    try blow.solver.assert_lit(try self.encode_action_constraints(blow, prev, nxt));
    const eq_s0 = try self.encode_state_eq_concrete(blow, prev, s0_vals);
    try blow.solver.assert_lit(smt.neg(eq_s0));
    try bstates.append(self.gpa, prev);
}

pub fn check_triage_bmc_bug(
    self: *Prover,
    cti: *CtiResult,
    blow: *Lowerer,
    fstates: []const []SymValId,
    f: u32,
) SymError!?ProveResult {
    assert(f >= 1);
    assert(fstates.len == f + 1);
    assert(self.rt.groups.invariants.len > 0);
    const cur = fstates[f];
    const inv_lits = try self.gpa.alloc(smt.Lit, self.rt.groups.invariants.len);
    defer self.gpa.free(inv_lits);
    var bad_disj: std.ArrayList(smt.Lit) = .empty;
    defer bad_disj.deinit(self.gpa);
    var used_sk = false;
    for (self.rt.groups.invariants, 0..) |inv, ii| {
        const lit = try blow.lower_pred(inv.root, cur, null, .neg, 0, false);
        if (blow.used_skolem) used_sk = true;
        inv_lits[ii] = lit;
        try bad_disj.append(self.gpa, smt.neg(lit));
    }
    const bad_f = try blow.solver.mk_or(bad_disj.items);
    return switch (try blow.solver.solve(&.{bad_f})) {
        .sat => try self.finish_bmc_reachable(cti, blow, fstates, f, inv_lits),
        .unknown => try self.finish_triage_unknown(cti, f, blow.solver.last_unknown),
        .unsat => blk: {
            if (!used_sk) try blow.solver.assert_lit(smt.neg(bad_f));
            break :blk null;
        },
    };
}

pub fn find_bmc_viol_inv(
    self: *Prover,
    blow: *Lowerer,
    s1_vals: []const ValueId,
    inv_lits: []const smt.Lit,
) SymError!?StrId {
    assert(blow.solver.has_model);
    assert(s1_vals.len == self.rt.model.var_count);
    assert(inv_lits.len == self.rt.groups.invariants.len);
    if (self.sym_const_ids.items.len > 0) return self.first_model_viol_inv(blow, inv_lits);
    return first_failing_inv_concrete(
        self.gpa,
        &self.rt.model,
        self.rt.pool.?,
        &self.rt.std_ctx,
        self.rt.groups.invariants,
        s1_vals,
    );
}
