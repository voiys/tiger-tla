//! CDCL loop: 1-UIP analysis, restarts, solve entry point, and model verification.

const std = @import("std");
const assert = std.debug.assert;
const rat = @import("smt_rat.zig");
const smt = @import("smt.zig");
const smt_simplex = @import("smt_simplex.zig");
const types = @import("smt_types.zig");

const Solver = smt.Solver;
const BoolVar = types.BoolVar;
const Lit = types.Lit;
const ArithVar = types.ArithVar;
const ArithError = types.ArithError;
const Error = types.Error;
const SolveStatus = types.SolveStatus;
const lit_true = types.lit_true;
const no_clause = types.no_clause;
const binary_reason_bit = types.binary_reason_bit;
const pos = types.pos;
const neg = types.neg;
const var_of = types.var_of;
const is_neg = types.is_neg;
const checked_add = rat.checked_add;
const checked_mul = rat.checked_mul;

fn luby(index: u32) u32 {
    assert(index >= 1);
    var size: u32 = 1;
    var seq: u32 = 0;
    var steps: u32 = 0;
    while (size < index + 1) : (steps += 1) {
        assert(steps < 32);
        seq += 1;
        size = 2 * size + 1;
    }
    var rem = index;
    steps = 0;
    while (size - 1 != rem) : (steps += 1) {
        assert(steps < 32);
        size = (size - 1) >> 1;
        seq -= 1;
        rem = rem % size;
    }
    const out: u32 = @as(u32, 1) << @intCast(seq);
    assert(out >= 1);
    return out;
}

// ---------------------------------------------------------------- 1-UIP conflict analysis

pub fn analyze_conflict(self: *Solver) Error!struct { bt_level: u32, unsat: bool } {
    assert(self.confl_buf.items.len < (1 << 24));
    var max_lvl: u32 = 0;
    for (self.confl_buf.items) |l| {
        const lv = self.levels.items[var_of(l)];
        if (lv > max_lvl) max_lvl = lv;
    }
    if (max_lvl == 0) return .{ .bt_level = 0, .unsat = true };
    if (max_lvl < self.cur_level()) try self.cancel_until(max_lvl);
    assert(max_lvl == self.cur_level());

    self.learnt_buf.clearRetainingCapacity();
    self.to_clear.clearRetainingCapacity();
    try self.learnt_buf.append(self.gpa, lit_true); // placeholder for 1-UIP
    var path_c: u32 = 0;
    for (self.confl_buf.items) |l| {
        try self.analyze_add_lit(l, max_lvl, &path_c);
    }
    assert(path_c >= 1);

    var idx: usize = self.trail.items.len;
    var uip: Lit = lit_true;
    while (idx > 0) {
        idx -= 1;
        const p = self.trail.items[idx];
        const pv = var_of(p);
        if (!self.seen.items[pv]) continue;
        self.seen.items[pv] = false;
        path_c -= 1;
        if (path_c == 0) {
            uip = neg(p);
            break;
        }
        try self.resolve_reason(pv, max_lvl, &path_c);
    }
    self.learnt_buf.items[0] = uip;
    try minimize_learnt(self);
    for (self.to_clear.items) |v| self.seen.items[v] = false;
    self.var_inc /= 0.95;
    return .{ .bt_level = self.finish_learnt(), .unsat = false };
}

pub fn minimize_learnt(self: *Solver) Error!void {
    assert(self.learnt_buf.items.len >= 1);
    assert(self.vals.items.len >= 1);
    if (self.learnt_buf.items.len <= 2) return;
    var abs_levels: u64 = 0;
    for (self.learnt_buf.items[1..]) |l| {
        const lv = self.levels.items[var_of(l)];
        abs_levels |= (@as(u64, 1) << @intCast(lv & 63));
    }
    var w: usize = 1;
    for (self.learnt_buf.items[1..]) |l| {
        if (!try lit_is_redundant(self, var_of(l), abs_levels)) {
            self.learnt_buf.items[w] = l;
            w += 1;
        }
    }
    self.learnt_buf.items.len = w;
}

pub fn lit_is_redundant(self: *Solver, start_v: BoolVar, abs_levels: u64) Error!bool {
    assert(start_v < self.vals.items.len);
    assert(self.seen.items[start_v]);
    if (self.reasons.items[start_v] == no_clause) return false;
    const top = self.to_clear.items.len;
    self.min_stack.clearRetainingCapacity();
    try self.min_stack.append(self.gpa, start_v);
    while (self.min_stack.items.len > 0) {
        const v = self.min_stack.pop().?;
        const r = self.reasons.items[v];
        assert(r != no_clause);
        if ((r & binary_reason_bit) != 0) {
            const w = var_of(r & ~binary_reason_bit);
            if (!try min_visit_antecedent(self, w, abs_levels, top)) return false;
            continue;
        }
        const cl = self.clauses.items[r];
        const lits = self.clause_lits.items[cl.start..][0..cl.len];
        for (lits) |l| {
            const w = var_of(l);
            if (w == v) continue;
            if (!try min_visit_antecedent(self, w, abs_levels, top)) return false;
        }
    }
    return true;
}

fn min_visit_antecedent(
    self: *Solver,
    w: BoolVar,
    abs_levels: u64,
    rollback_top: usize,
) Error!bool {
    assert(w < self.vals.items.len);
    assert(rollback_top <= self.to_clear.items.len);
    if (self.seen.items[w] or self.levels.items[w] == 0) return true;
    const lv_bit = @as(u64, 1) << @intCast(self.levels.items[w] & 63);
    if (self.reasons.items[w] == no_clause or (lv_bit & abs_levels) == 0) {
        for (self.to_clear.items[rollback_top..]) |u| self.seen.items[u] = false;
        self.to_clear.items.len = rollback_top;
        return false;
    }
    self.seen.items[w] = true;
    try self.to_clear.append(self.gpa, w);
    try self.min_stack.append(self.gpa, w);
    return true;
}

pub fn analyze_add_lit(self: *Solver, l: Lit, cur_dl: u32, path_c: *u32) Error!void {
    const v = var_of(l);
    assert(v < self.vals.items.len);
    if (self.seen.items[v] or self.levels.items[v] == 0) return;
    self.seen.items[v] = true;
    try self.to_clear.append(self.gpa, v);
    self.bump_var_activity(v);
    if (self.levels.items[v] == cur_dl) {
        path_c.* += 1;
    } else {
        try self.learnt_buf.append(self.gpa, l);
    }
}

pub fn resolve_reason(self: *Solver, pv: BoolVar, cur_dl: u32, path_c: *u32) Error!void {
    const r = self.reasons.items[pv];
    assert(r != no_clause);
    if ((r & binary_reason_bit) != 0) {
        const rlit = r & ~binary_reason_bit;
        try self.analyze_add_lit(neg(rlit), cur_dl, path_c);
        return;
    }
    const cl = self.clauses.items[r];
    const lits = self.clause_lits.items[cl.start..][0..cl.len];
    if (cl.learned and cl.lbd > 2) {
        const nlbd = try self.compute_lbd(lits);
        if (nlbd < cl.lbd) self.clauses.items[r].lbd = nlbd;
    }
    for (lits) |l| {
        if (var_of(l) == pv) continue;
        try self.analyze_add_lit(l, cur_dl, path_c);
    }
}

pub fn finish_learnt(self: *Solver) u32 {
    assert(self.learnt_buf.items.len >= 1);
    return self.move_max_level_second(self.learnt_buf.items);
}

pub fn move_max_level_second(self: *const Solver, lits: []Lit) u32 {
    assert(lits.len >= 1);
    if (lits.len == 1) return 0;
    var max_i: usize = 1;
    var max_lv = self.levels.items[var_of(lits[1])];
    var i: usize = 2;
    while (i < lits.len) : (i += 1) {
        const lv = self.levels.items[var_of(lits[i])];
        if (lv > max_lv) {
            max_lv = lv;
            max_i = i;
        }
    }
    const tmp = lits[1];
    lits[1] = lits[max_i];
    lits[max_i] = tmp;
    assert(self.levels.items[var_of(lits[1])] == max_lv);
    return max_lv;
}

pub fn compute_lbd(self: *Solver, lits: []const Lit) Error!u16 {
    assert(lits.len >= 1);
    assert(self.vals.items.len >= 1);
    const need = @as(usize, self.cur_level()) + 1;
    if (self.level_marks.items.len < need) {
        try self.level_marks.appendNTimes(self.gpa, 0, need - self.level_marks.items.len);
    }
    self.level_mark_gen +%= 1;
    if (self.level_mark_gen == 0) {
        @memset(self.level_marks.items, 0);
        self.level_mark_gen = 1;
    }
    const gen = self.level_mark_gen;
    var count: u16 = 0;
    for (lits) |l| {
        const lv = self.levels.items[var_of(l)];
        if (lv == 0) continue;
        if (lv >= self.level_marks.items.len) {
            try self.level_marks.appendNTimes(self.gpa, 0, lv + 1 - self.level_marks.items.len);
        }
        if (self.level_marks.items[lv] != gen) {
            self.level_marks.items[lv] = gen;
            if (count < std.math.maxInt(u16)) count += 1;
        }
    }
    return if (count == 0) 1 else count;
}

fn is_clause_locked(self: *const Solver, cid: u32) bool {
    assert(cid < self.clauses.items.len);
    const cl = self.clauses.items[cid];
    assert(cl.len >= 2);
    const l0 = self.clause_lits.items[cl.start];
    const l1 = self.clause_lits.items[cl.start + 1];
    return self.reasons.items[var_of(l0)] == cid or self.reasons.items[var_of(l1)] == cid;
}

pub fn reduce_db(self: *Solver) Error!void {
    assert(self.cur_level() == 0);
    assert(self.clauses.items.len <= no_clause);
    self.reduce_scratch.clearRetainingCapacity();
    for (self.clauses.items, 0..) |cl, cid_usize| {
        if (!cl.active or !cl.learned or cl.lbd <= 2 or cl.len <= 2) continue;
        const cid: u32 = @intCast(cid_usize);
        if (is_clause_locked(self, cid)) continue;
        try self.reduce_scratch.append(self.gpa, cid);
    }
    if (self.reduce_scratch.items.len < 64) return;
    const Ctx = struct {
        clauses: []const types.Clause,
        fn worse(ctx: @This(), a: u32, b: u32) bool {
            const ca = ctx.clauses[a];
            const cb = ctx.clauses[b];
            if (ca.lbd != cb.lbd) return ca.lbd > cb.lbd;
            return ca.len > cb.len;
        }
    };
    std.mem.sort(u32, self.reduce_scratch.items, Ctx{ .clauses = self.clauses.items }, Ctx.worse);
    const to_del = self.reduce_scratch.items.len / 2;
    for (self.reduce_scratch.items[0..to_del]) |cid| {
        self.clauses.items[cid].active = false;
        self.clauses.items[cid].len = 0;
        self.num_learnts -= 1;
    }
    compact_watches_and_lits(self);
}

fn compact_watches_and_lits(self: *Solver) void {
    assert(self.cur_level() == 0);
    assert(self.watches.items.len == self.vals.items.len * 2);
    for (self.watches.items) |*wlist| {
        var w: usize = 0;
        for (wlist.items) |item| {
            if (self.clauses.items[item.clause].active) {
                wlist.items[w] = item;
                w += 1;
            }
        }
        wlist.items.len = w;
    }
    var write_pos: u32 = 0;
    for (self.clauses.items) |*cl| {
        if (!cl.active) continue;
        if (cl.start != write_pos) {
            const src = self.clause_lits.items[cl.start..][0..cl.len];
            const dst = self.clause_lits.items[write_pos..][0..cl.len];
            std.mem.copyForwards(Lit, dst, src);
            cl.start = write_pos;
        }
        write_pos += cl.len;
    }
    self.clause_lits.items.len = write_pos;
}

// ---------------------------------------------------------------- CDCL(T) solve loop

pub fn solve(self: *Solver, assumptions: []const Lit) Error!SolveStatus {
    assert(self.trail_lim.items.len == 0);
    self.has_model = false;
    self.last_unknown = .none;
    if (self.overflowed) {
        self.last_unknown = .overflow;
        return .unknown;
    }
    if (self.unsat_level0) return .unsat;

    self.eff_assumps.clearRetainingCapacity();
    try self.eff_assumps.ensureTotalCapacity(
        self.gpa,
        self.scope_acts.items.len + assumptions.len,
    );
    self.eff_assumps.appendSliceAssumeCapacity(self.scope_acts.items);
    self.eff_assumps.appendSliceAssumeCapacity(assumptions);

    const status = try self.cdcl_loop();
    if (status == .sat) {
        if (!try self.save_and_verify_model()) {
            self.last_unknown = .verify_failed;
            try self.cancel_until(0);
            return .unknown;
        }
    }
    try self.cancel_until(0);
    return status;
}

fn maybe_reduce_db(self: *Solver) Error!void {
    assert(self.vals.items.len >= 1);
    assert(self.clauses.items.len <= no_clause);
    if (self.total_conflicts < self.next_reduce_conflicts) return;
    try self.cancel_until(0);
    try reduce_db(self);
    self.reduce_count += 1;
    self.next_reduce_conflicts = self.total_conflicts +| (2000 +| 300 *| self.reduce_count);
}

fn try_incremental_theory(self: *Solver) Error!types.SimplexStatus {
    assert(self.qhead == self.trail.items.len);
    assert(self.svars.items.len == self.col_rows.items.len);
    if (!self.theory_dirty or self.theory_bounds_since_check < 8) return .feasible;
    if (self.budget.max_pivots == 0) return .feasible;
    self.theory_dirty = false;
    self.theory_bounds_since_check = 0;
    const saved_pivots = self.pivots_used;
    self.pivots_used = 0;
    const st = try smt_simplex.check_rational_capped(
        self,
        @min(self.budget.max_pivots, 64),
        false,
    );
    self.pivots_used = saved_pivots;
    return st;
}

fn record_cdcl_conflict(
    self: *Solver,
    conflicts: *u32,
    since_restart: *u32,
) Error!?SolveStatus {
    assert(self.vals.items.len >= 1);
    assert(self.confl_buf.items.len < (1 << 24));
    conflicts.* += 1;
    self.total_conflicts +|= 1;
    since_restart.* += 1;
    if (conflicts.* > self.budget.max_conflicts) {
        self.last_unknown = .conflicts;
        return .unknown;
    }
    if (!try self.handle_conflict()) return .unsat;
    return null;
}

pub fn cdcl_loop(self: *Solver) Error!SolveStatus {
    assert(self.cur_level() == 0);
    assert(self.vals.items.len >= 1);
    var conflicts: u32 = 0;
    var gmi_cuts: u32 = 0;
    var restart_idx: u32 = 1;
    var restart_limit: u32 = 100;
    var conflicts_since_restart: u32 = 0;
    const assumps = self.eff_assumps.items;

    while (true) {
        if (self.budget.clock) |io| {
            if (std.Io.Timestamp.now(io.*, .awake).nanoseconds >= self.budget.deadline_ns) {
                self.last_unknown = .deadline;
                return .unknown;
            }
        }
        if (self.overflowed) {
            self.last_unknown = .overflow;
            return .unknown;
        }
        if (try self.propagate()) {
            if (try record_cdcl_conflict(self, &conflicts, &conflicts_since_restart)) |st| {
                return st;
            }
            continue;
        }
        if (conflicts_since_restart >= restart_limit) {
            conflicts_since_restart = 0;
            restart_idx += 1;
            restart_limit = 100 * luby(restart_idx);
            const keep = @min(self.cur_level(), @as(u32, @intCast(assumps.len)));
            try self.cancel_until(keep);
            try maybe_reduce_db(self);
        }
        if (try self.decide_next_assumption(assumps)) |st| return st;
        if (self.qhead < self.trail.items.len) continue;
        const inc_st = try try_incremental_theory(self);
        if (inc_st == .unknown) return .unknown;
        if (inc_st == .unsat) {
            if (try record_cdcl_conflict(self, &conflicts, &conflicts_since_restart)) |st| {
                return st;
            }
            continue;
        }
        if (try self.pick_and_decide_var()) continue;
        // All Boolean variables assigned: run exact QF_LIA Simplex + GMI cuts + Integer B&B!
        const tst = try self.check_integer(&gmi_cuts);
        switch (tst) {
            .feasible => return .sat,
            .cut => continue,
            .unknown => return .unknown,
            .unsat => {
                if (try record_cdcl_conflict(self, &conflicts, &conflicts_since_restart)) |st| {
                    return st;
                }
            },
        }
    }
}

pub fn handle_conflict(self: *Solver) Error!bool {
    assert(self.confl_buf.items.len < (1 << 24));
    const res = try self.analyze_conflict();
    if (res.unsat) {
        self.unsat_level0 = true;
        return false;
    }
    try self.cancel_until(res.bt_level);
    if (self.learnt_buf.items.len == 1) {
        if (!try self.enqueue_checked(self.learnt_buf.items[0], no_clause)) return false;
        return true;
    }
    const lbd = try self.compute_lbd(self.learnt_buf.items);
    const cid = try self.store_clause(self.learnt_buf.items, true, lbd);
    try self.attach_clause(cid);
    const ok = try self.enqueue_checked(self.learnt_buf.items[0], cid);
    assert(ok);
    return true;
}

pub fn decide_next_assumption(self: *Solver, assumps: []const Lit) Error!?SolveStatus {
    assert(self.qhead == self.trail.items.len);
    while (self.cur_level() < assumps.len) {
        const a = assumps[self.cur_level()];
        switch (self.lit_val(a)) {
            .t => try self.new_decision_level(),
            .f => return .unsat,
            .undef => {
                try self.new_decision_level();
                const ok = try self.enqueue_checked(a, no_clause);
                assert(ok);
                return null;
            },
        }
    }
    return null;
}

pub fn pick_and_decide_var(self: *Solver) Error!bool {
    assert(self.qhead == self.trail.items.len);
    var guard: usize = 0;
    while (self.heap_pop()) |v| : (guard += 1) {
        assert(guard <= self.vals.items.len);
        if (self.vals.items[v] != .undef) continue;
        try self.new_decision_level();
        const lit = if (self.saved_phase.items[v]) pos(v) else neg(pos(v));
        const ok = try self.enqueue_checked(lit, no_clause);
        assert(ok);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------- model & verification

pub fn save_and_verify_model(self: *Solver) Error!bool {
    assert(self.vals.items.len >= 1);
    self.saved_bools.clearRetainingCapacity();
    try self.saved_bools.ensureTotalCapacity(self.gpa, self.vals.items.len);
    for (self.vals.items) |tv| {
        self.saved_bools.appendAssumeCapacity(tv == .t);
    }
    self.saved_ints.clearRetainingCapacity();
    try self.saved_ints.ensureTotalCapacity(self.gpa, self.orig_vars.items.len);
    for (self.orig_vars.items) |svar| {
        const v = self.svars.items[svar].val;
        if (!v.is_int()) return false;
        self.saved_ints.appendAssumeCapacity(v.num);
    }
    if (!self.verify_saved_model()) return false;
    self.has_model = true;
    return true;
}

pub fn eval_slack_int(self: *const Solver, svar: u32) ArithError!i128 {
    assert(svar < self.svars.items.len);
    const sv = self.svars.items[svar];
    if (sv.is_orig) {
        assert(sv.val.is_int());
        return sv.val.num;
    }
    assert(sv.slack_def_idx < self.slack_defs.items.len);
    const def = self.slack_defs.items[sv.slack_def_idx];
    assert(def.svar == svar);
    var acc: i128 = 0;
    const slice = self.slack_terms.items[def.terms_start..][0..def.terms_len];
    for (slice) |t| {
        const prod = try checked_mul(t.coeff, self.saved_ints.items[t.var_id]);
        acc = try checked_add(acc, prod);
    }
    return acc;
}

pub fn verify_saved_model(self: *const Solver) bool {
    assert(self.saved_bools.items.len == self.vals.items.len);
    // 1. Verify every effective assumption holds.
    for (self.eff_assumps.items) |a| {
        if (!self.saved_lit_val(a)) return false;
    }
    // 2. Verify every input clause holds.
    for (self.clauses.items) |cl| {
        if (cl.learned or !cl.active) continue;
        var sat_cl = false;
        const lits = self.clause_lits.items[cl.start..][0..cl.len];
        for (lits) |l| {
            if (self.saved_lit_val(l)) {
                sat_cl = true;
                break;
            }
        }
        if (!sat_cl) return false;
    }
    // 3. Verify every theory atom matches the integer assignment.
    for (self.atom_of_bvar.items, 0..) |atom_opt, bv| {
        const atom = atom_opt orelse continue;
        const val = self.eval_slack_int(atom.svar) catch |err| switch (err) {
            error.ArithmeticOverflow => return false,
        };
        const expected = val <= atom.bound;
        if (self.saved_bools.items[bv] != expected) return false;
    }
    return true;
}

pub inline fn saved_lit_val(self: *const Solver, l: Lit) bool {
    const b = self.saved_bools.items[var_of(l)];
    return if (is_neg(l)) !b else b;
}

pub fn model_bool(self: *const Solver, lit: Lit) bool {
    assert(self.has_model);
    assert(var_of(lit) < self.saved_bools.items.len);
    return self.saved_lit_val(lit);
}

pub fn model_int(self: *const Solver, var_id: ArithVar) i128 {
    assert(self.has_model);
    assert(var_id < self.saved_ints.items.len);
    return self.saved_ints.items[var_id];
}
