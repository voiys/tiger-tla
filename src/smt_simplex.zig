//! Dutertre-de Moura Simplex tableau: bound assertion, pivoting, and conflicts.

const std = @import("std");
const assert = std.debug.assert;
const rat = @import("smt_rat.zig");
const smt = @import("smt.zig");
const types = @import("smt_types.zig");

const bland_pivot_threshold: u32 = 200;

const Solver = smt.Solver;
const Lit = types.Lit;
const ArithError = types.ArithError;
const Error = types.Error;
const lit_true = types.lit_true;
const invalid_u32 = types.invalid_u32;
const neg = types.neg;
const Bound = types.Bound;
const LinTerm = types.LinTerm;
const RowTerm = types.RowTerm;
const SimplexStatus = types.SimplexStatus;
const dedup_lits = types.dedup_lits;
const find_row_coeff = types.find_row_coeff;
const col_remove_row = types.col_remove_row;
const Rat = rat.Rat;

pub fn mark_row_dirty(self: *Solver, ridx: u32) void {
    assert(ridx < self.rows.items.len);
    assert(self.row_in_dirty.items.len == self.rows.items.len);
    if (self.row_in_dirty.items[ridx]) return;
    self.row_in_dirty.items[ridx] = true;
    self.dirty_rows.appendAssumeCapacity(ridx);
}

// ---------------------------------------------------------------- Simplex & Integer B&B

fn notify_bound_tightened(self: *Solver, svar: u32, is_upper: bool, val: i128) void {
    assert(svar < self.svars.items.len);
    assert(self.row_in_dirty.items.len == self.rows.items.len);
    const sv = &self.svars.items[svar];
    self.theory_dirty = true;
    self.theory_bounds_since_check +|= 1;
    if (sv.is_basic) {
        self.mark_row_dirty(sv.row_idx);
        return;
    }
    const cmp = sv.val.cmp_int(val) catch {
        self.overflowed = true;
        return;
    };
    const need_move = if (is_upper) cmp == .gt else cmp == .lt;
    if (need_move) self.update_nonbasic(svar, Rat.from_int(val));
}

/// Asserts `svar <= val` (if `is_upper`) or `svar >= val` (else). Returns true on immediate
/// `lb > ub` contradiction (recording explanation in `self.confl_buf`).
pub fn assert_svar_bound(
    self: *Solver,
    svar: u32,
    is_upper: bool,
    val: i128,
    reason: Lit,
    level: u32,
    is_branch: bool,
) Error!bool {
    assert(svar < self.svars.items.len);
    assert(self.svars.items.len == self.col_rows.items.len);
    const sv = &self.svars.items[svar];
    if (is_upper) {
        if (sv.ub) |ub| if (val >= ub.val) return false;
        if (sv.lb) |lb| {
            if (val < lb.val) {
                try self.record_bound_conflict(lb, .{
                    .val = val,
                    .reason = reason,
                    .is_branch = is_branch,
                });
                return true;
            }
        }
        try self.bound_trail.append(self.gpa, .{
            .svar = svar,
            .is_upper = true,
            .prev = sv.ub,
            .level = level,
        });
        sv.ub = .{ .val = val, .reason = reason, .is_branch = is_branch };
        notify_bound_tightened(self, svar, true, val);
        return false;
    }
    if (sv.lb) |lb| if (val <= lb.val) return false;
    if (sv.ub) |ub| {
        if (val > ub.val) {
            try self.record_bound_conflict(.{
                .val = val,
                .reason = reason,
                .is_branch = is_branch,
            }, ub);
            return true;
        }
    }
    try self.bound_trail.append(self.gpa, .{
        .svar = svar,
        .is_upper = false,
        .prev = sv.lb,
        .level = level,
    });
    sv.lb = .{ .val = val, .reason = reason, .is_branch = is_branch };
    notify_bound_tightened(self, svar, false, val);
    return false;
}

pub fn record_bound_conflict(self: *Solver, lb: Bound, ub: Bound) Error!void {
    assert(lb.val > ub.val);
    self.confl_buf.clearRetainingCapacity();
    if (!lb.is_branch and lb.reason != lit_true) {
        try self.confl_buf.append(self.gpa, neg(lb.reason));
    }
    if (!ub.is_branch and ub.reason != lit_true and ub.reason != lb.reason) {
        try self.confl_buf.append(self.gpa, neg(ub.reason));
    }
    assert(self.confl_buf.items.len <= 2);
}

pub fn update_nonbasic(self: *Solver, col: u32, new_val: Rat) void {
    assert(col < self.svars.items.len);
    assert(!self.svars.items[col].is_basic);
    const delta = Rat.sub(new_val, self.svars.items[col].val) catch {
        self.overflowed = true;
        return;
    };
    if (delta.num == 0) return;
    self.svars.items[col].val = new_val;
    for (self.col_rows.items[col].items) |ridx| {
        const row = &self.rows.items[ridx];
        const coeff = find_row_coeff(row.terms.items, col) orelse continue;
        const prod = Rat.mul(coeff, delta) catch {
            self.overflowed = true;
            return;
        };
        self.svars.items[row.basic].val = Rat.add(self.svars.items[row.basic].val, prod) catch {
            self.overflowed = true;
            return;
        };
        self.mark_row_dirty(ridx);
    }
}

pub fn repair_nonbasic_bounds(self: *Solver) bool {
    assert(self.svars.items.len == self.col_rows.items.len);
    assert(self.row_in_dirty.items.len == self.rows.items.len);
    if (!self.nonbasic_dirty) return !self.overflowed;
    self.nonbasic_dirty = false;
    for (self.svars.items, 0..) |sv, idx| {
        if (sv.is_basic) continue;
        if (sv.lb) |lb| {
            const cmp = sv.val.cmp_int(lb.val) catch {
                self.overflowed = true;
                return false;
            };
            if (cmp == .lt) self.update_nonbasic(@intCast(idx), Rat.from_int(lb.val));
        }
        if (sv.ub) |ub| {
            const cmp = self.svars.items[idx].val.cmp_int(ub.val) catch {
                self.overflowed = true;
                return false;
            };
            if (cmp == .gt) self.update_nonbasic(@intCast(idx), Rat.from_int(ub.val));
        }
        if (self.overflowed) return false;
    }
    return !self.overflowed;
}

pub fn check_rational(self: *Solver) Error!SimplexStatus {
    assert(self.svars.items.len == self.col_rows.items.len);
    assert(self.row_in_dirty.items.len == self.rows.items.len);
    return check_rational_capped(self, self.budget.max_pivots, true);
}

pub fn check_rational_capped(
    self: *Solver,
    step_cap: u32,
    record_unknown: bool,
) Error!SimplexStatus {
    assert(self.svars.items.len == self.col_rows.items.len);
    assert(self.row_in_dirty.items.len == self.rows.items.len);
    if (self.overflowed) {
        self.last_unknown = .overflow;
        return .unknown;
    }
    if (!self.repair_nonbasic_bounds()) {
        self.last_unknown = .overflow;
        return .unknown;
    }
    var steps: u32 = 0;
    while (steps < step_cap) : (steps += 1) {
        if (self.overflowed) {
            self.last_unknown = .overflow;
            return .unknown;
        }
        if (self.pivots_used >= self.budget.max_pivots) {
            if (!record_unknown) return .feasible;
            self.last_unknown = .pivots;
            return .unknown;
        }
        const use_bland = steps >= bland_pivot_threshold;
        const viol = self.pick_violated_basic(use_bland) catch {
            self.last_unknown = .overflow;
            return .unknown;
        };
        const pick = viol orelse return .feasible;
        const enter = self.pick_entering_col(pick.ridx, pick.need_inc, use_bland) catch {
            self.last_unknown = .overflow;
            return .unknown;
        };
        if (enter) |col| {
            self.pivots_used += 1;
            const target = if (pick.need_inc)
                Rat.from_int(self.svars.items[pick.basic].lb.?.val)
            else
                Rat.from_int(self.svars.items[pick.basic].ub.?.val);
            self.pivot(pick.ridx, col, target) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ArithmeticOverflow => {
                    self.overflowed = true;
                    self.last_unknown = .overflow;
                    return .unknown;
                },
            };
        } else {
            try self.explain_row_conflict(pick.ridx, pick.need_inc);
            return .unsat;
        }
    }
    if (!record_unknown) return .feasible;
    self.last_unknown = .pivots;
    return .unknown;
}

const ViolatedBasic = struct { ridx: u32, basic: u32, need_inc: bool };

fn row_violation(self: *const Solver, ridx: u32) ArithError!?ViolatedBasic {
    assert(ridx < self.rows.items.len);
    const basic = self.rows.items[ridx].basic;
    const sv = self.svars.items[basic];
    assert(sv.is_basic);
    if (sv.lb) |lb| {
        if (try sv.val.cmp_int(lb.val) == .lt) {
            return .{ .ridx = ridx, .basic = basic, .need_inc = true };
        }
    }
    if (sv.ub) |ub| {
        if (try sv.val.cmp_int(ub.val) == .gt) {
            return .{ .ridx = ridx, .basic = basic, .need_inc = false };
        }
    }
    return null;
}

/// Picks a violated basic row from `dirty_rows` (sparsest row first, Bland fallback).
pub fn pick_violated_basic(self: *Solver, use_bland: bool) ArithError!?ViolatedBasic {
    assert(self.rows.items.len <= self.svars.items.len);
    assert(self.dirty_rows.items.len <= self.rows.items.len);
    var best: ?ViolatedBasic = null;
    var best_deg: usize = std.math.maxInt(usize);
    var w: usize = 0;
    var found: u32 = 0;
    var i: usize = 0;
    const items = self.dirty_rows.items;
    while (i < items.len) : (i += 1) {
        const ridx = items[i];
        const viol = try row_violation(self, ridx);
        if (viol == null) {
            self.row_in_dirty.items[ridx] = false;
            continue;
        }
        items[w] = ridx;
        w += 1;
        const v = viol.?;
        if (use_bland) {
            if (best == null or v.basic < best.?.basic) best = v;
        } else {
            const deg = self.rows.items[ridx].terms.items.len;
            if (best == null or deg < best_deg or
                (deg == best_deg and v.basic < best.?.basic))
            {
                best = v;
                best_deg = deg;
            }
            found += 1;
            if (found >= 24) {
                i += 1;
                while (i < items.len) : (i += 1) {
                    items[w] = items[i];
                    w += 1;
                }
                break;
            }
        }
    }
    self.dirty_rows.items.len = w;
    return best;
}

/// Picks an eligible entering column: prefers bounded-in-direction columns (avoiding unbounded
/// ray drift), then unimodular (`|coeff| == 1`) columns to preserve integrality, then sparsest
/// column occurrence (Markowitz), with Bland fallback after `bland_pivot_threshold` steps.
pub fn pick_entering_col(
    self: *const Solver,
    ridx: u32,
    need_inc: bool,
    use_bland: bool,
) ArithError!?u32 {
    assert(ridx < self.rows.items.len);
    assert(self.rows.items.len <= self.svars.items.len);
    const terms = self.rows.items[ridx].terms.items;
    var best_col: ?u32 = null;
    var best_lim = false;
    var best_uni = false;
    var best_occ: usize = std.math.maxInt(usize);
    for (terms) |rt| {
        const sv = self.svars.items[rt.col];
        assert(!sv.is_basic);
        const want_inc_col = (rt.coeff.num > 0) == need_inc;
        const ok = if (want_inc_col)
            (sv.ub == null or try sv.val.cmp_int(sv.ub.?.val) == .lt)
        else
            (sv.lb == null or try sv.val.cmp_int(sv.lb.?.val) == .gt);
        if (!ok) continue;
        if (use_bland) return rt.col;
        const lim = if (want_inc_col) sv.ub != null else sv.lb != null;
        const uni = rt.coeff.den == 1 and (rt.coeff.num == 1 or rt.coeff.num == -1);
        const occ = self.col_rows.items[rt.col].items.len;
        const better = best_col == null or (lim and !best_lim) or
            (lim == best_lim and uni and !best_uni) or
            (lim == best_lim and uni == best_uni and occ < best_occ);
        if (better) {
            best_col = rt.col;
            best_lim = lim;
            best_uni = uni;
            best_occ = occ;
            if (lim and uni and occ <= 1) return rt.col;
        }
    }
    return best_col;
}

pub fn explain_row_conflict(self: *Solver, ridx: u32, need_inc: bool) Error!void {
    assert(ridx < self.rows.items.len);
    self.confl_buf.clearRetainingCapacity();
    const row = &self.rows.items[ridx];
    const bsv = self.svars.items[row.basic];
    const bbound = if (need_inc) bsv.lb.? else bsv.ub.?;
    if (!bbound.is_branch and bbound.reason != lit_true) {
        try self.confl_buf.append(self.gpa, neg(bbound.reason));
    }
    for (row.terms.items) |rt| {
        const sv = self.svars.items[rt.col];
        const use_ub = (rt.coeff.num > 0) == need_inc;
        const cb = if (use_ub) sv.ub.? else sv.lb.?;
        if (!cb.is_branch and cb.reason != lit_true) {
            try self.confl_buf.append(self.gpa, neg(cb.reason));
        }
    }
    dedup_lits(&self.confl_buf);
}

fn build_pivot_row_sorted(
    self: *Solver,
    old_terms: []const RowTerm,
    leave_var: u32,
    enter_col: u32,
    a_ij: Rat,
) Error!void {
    assert(a_ij.num != 0);
    assert(old_terms.len >= 1);
    self.row_scratch.clearRetainingCapacity();
    try self.row_scratch.ensureTotalCapacity(self.gpa, old_terms.len);
    const inv_a = try Rat.div(Rat.one, a_ij);
    var inserted = false;
    for (old_terms) |rt| {
        if (rt.col == enter_col) continue;
        if (!inserted and leave_var < rt.col) {
            self.row_scratch.appendAssumeCapacity(.{ .col = leave_var, .coeff = inv_a });
            inserted = true;
        }
        const nc = try Rat.neg(try Rat.div(rt.coeff, a_ij));
        self.row_scratch.appendAssumeCapacity(.{ .col = rt.col, .coeff = nc });
    }
    if (!inserted) self.row_scratch.appendAssumeCapacity(.{ .col = leave_var, .coeff = inv_a });
}

fn sync_row_col_occ(
    self: *Solver,
    ridx: u32,
    old_terms: []const RowTerm,
    new_terms: []const RowTerm,
    skip_remove_col: u32,
) Error!void {
    assert(ridx < self.rows.items.len);
    assert(old_terms.len < (1 << 24));
    var ia: usize = 0;
    var ib: usize = 0;
    while (ia < old_terms.len or ib < new_terms.len) {
        if (ia < old_terms.len and (ib >= new_terms.len or old_terms[ia].col < new_terms[ib].col)) {
            if (old_terms[ia].col != skip_remove_col) {
                col_remove_row(&self.col_rows.items[old_terms[ia].col], ridx);
            }
            ia += 1;
        } else if (ib < new_terms.len and
            (ia >= old_terms.len or new_terms[ib].col < old_terms[ia].col))
        {
            try self.col_rows.items[new_terms[ib].col].append(self.gpa, ridx);
            ib += 1;
        } else {
            ia += 1;
            ib += 1;
        }
    }
}

pub fn pivot(self: *Solver, ridx: u32, enter_col: u32, target_basic_val: Rat) Error!void {
    assert(ridx < self.rows.items.len);
    assert(!self.svars.items[enter_col].is_basic);
    const leave_var = self.rows.items[ridx].basic;
    assert(self.svars.items[leave_var].is_basic);
    const a_ij = find_row_coeff(self.rows.items[ridx].terms.items, enter_col).?;
    assert(a_ij.num != 0);

    const diff_val = try Rat.sub(target_basic_val, self.svars.items[leave_var].val);
    const theta = try Rat.div(diff_val, a_ij);
    try build_pivot_row_sorted(
        self,
        self.rows.items[ridx].terms.items,
        leave_var,
        enter_col,
        a_ij,
    );

    self.svars.items[leave_var].val = target_basic_val;
    self.svars.items[enter_col].val = try Rat.add(self.svars.items[enter_col].val, theta);
    self.mark_row_dirty(ridx);
    for (self.col_rows.items[enter_col].items) |other_ridx| {
        if (other_ridx == ridx) continue;
        const orow = &self.rows.items[other_ridx];
        const c = find_row_coeff(orow.terms.items, enter_col) orelse continue;
        const delta = try Rat.mul(c, theta);
        self.svars.items[orow.basic].val = try Rat.add(self.svars.items[orow.basic].val, delta);
        self.mark_row_dirty(other_ridx);
    }

    try sync_row_col_occ(
        self,
        ridx,
        self.rows.items[ridx].terms.items,
        self.row_scratch.items,
        enter_col,
    );
    self.rows.items[ridx].basic = enter_col;
    std.mem.swap(std.ArrayList(RowTerm), &self.rows.items[ridx].terms, &self.row_scratch);
    self.svars.items[leave_var].is_basic = false;
    self.svars.items[leave_var].row_idx = invalid_u32;
    self.svars.items[enter_col].is_basic = true;
    self.svars.items[enter_col].row_idx = ridx;
    try self.substitute_col_out(ridx, enter_col);
}

fn merge_row_scaled(
    self: *Solver,
    old_terms: []const RowTerm,
    piv_terms: []const RowTerm,
    enter_col: u32,
    scale: Rat,
) Error!void {
    assert(scale.num != 0);
    assert(old_terms.len < (1 << 24));
    self.row_scratch.clearRetainingCapacity();
    try self.row_scratch.ensureTotalCapacity(self.gpa, old_terms.len + piv_terms.len);
    var ia: usize = 0;
    var ib: usize = 0;
    while (ia < old_terms.len or ib < piv_terms.len) {
        if (ia < old_terms.len and old_terms[ia].col == enter_col) {
            ia += 1;
            continue;
        }
        if (ia < old_terms.len and (ib >= piv_terms.len or old_terms[ia].col < piv_terms[ib].col)) {
            self.row_scratch.appendAssumeCapacity(old_terms[ia]);
            ia += 1;
        } else if (ib < piv_terms.len and
            (ia >= old_terms.len or piv_terms[ib].col < old_terms[ia].col))
        {
            const nc = try Rat.mul(scale, piv_terms[ib].coeff);
            if (nc.num != 0) {
                self.row_scratch.appendAssumeCapacity(.{ .col = piv_terms[ib].col, .coeff = nc });
            }
            ib += 1;
        } else {
            const prod = try Rat.mul(scale, piv_terms[ib].coeff);
            const sum = try Rat.add(old_terms[ia].coeff, prod);
            if (sum.num != 0) {
                self.row_scratch.appendAssumeCapacity(.{ .col = old_terms[ia].col, .coeff = sum });
            }
            ia += 1;
            ib += 1;
        }
    }
}

pub fn substitute_col_out(self: *Solver, pivot_ridx: u32, enter_col: u32) Error!void {
    assert(pivot_ridx < self.rows.items.len);
    assert(self.svars.items[enter_col].is_basic);
    self.affected_scratch.clearRetainingCapacity();
    try self.affected_scratch.appendSlice(self.gpa, self.col_rows.items[enter_col].items);
    const piv_terms = self.rows.items[pivot_ridx].terms.items;
    for (self.affected_scratch.items) |ridx| {
        if (ridx == pivot_ridx) continue;
        const old_terms = self.rows.items[ridx].terms.items;
        const c = find_row_coeff(old_terms, enter_col) orelse continue;
        try merge_row_scaled(self, old_terms, piv_terms, enter_col, c);
        try sync_row_col_occ(self, ridx, old_terms, self.row_scratch.items, enter_col);
        std.mem.swap(std.ArrayList(RowTerm), &self.rows.items[ridx].terms, &self.row_scratch);
    }
    self.col_rows.items[enter_col].clearRetainingCapacity();
    assert(self.col_rows.items[enter_col].items.len == 0);
}

fn tighten_var_bound(b: *types.IntBounds, lo_cand: ?i128, hi_cand: ?i128) bool {
    assert(b.lo == null or b.hi == null or b.lo.? <= b.hi.?);
    assert(lo_cand != null or hi_cand != null);
    if (lo_cand) |lc| {
        if (b.lo == null or lc > b.lo.?) b.lo = lc;
    }
    if (hi_cand) |hc| {
        if (b.hi == null or hc < b.hi.?) b.hi = hc;
    }
    return b.lo == null or b.hi == null or b.lo.? <= b.hi.?;
}

fn soft_i128(r: error{ArithmeticOverflow}!i128) ?i128 {
    return r catch |err| switch (err) {
        error.ArithmeticOverflow => null,
    };
}

fn add_term_bounds(
    lo: *?i128,
    hi: *?i128,
    coeff: i128,
    b: types.IntBounds,
) void {
    assert(coeff != 0);
    assert(b.lo == null or b.hi == null or b.lo.? <= b.hi.?);
    const lo_src = if (coeff > 0) b.lo else b.hi;
    const hi_src = if (coeff > 0) b.hi else b.lo;
    if (lo.* != null and lo_src != null) {
        const p = soft_i128(rat.checked_mul(coeff, lo_src.?));
        lo.* = if (p) |pv| soft_i128(rat.checked_add(lo.*.?, pv)) else null;
    } else lo.* = null;
    if (hi.* != null and hi_src != null) {
        const p = soft_i128(rat.checked_mul(coeff, hi_src.?));
        hi.* = if (p) |pv| soft_i128(rat.checked_add(hi.*.?, pv)) else null;
    } else hi.* = null;
}

fn other_terms_bounds(
    bounds: []const types.IntBounds,
    terms: []const LinTerm,
    skip_idx: usize,
) types.IntBounds {
    assert(skip_idx < terms.len);
    assert(terms.len >= 2);
    var min_other: ?i128 = 0;
    var max_other: ?i128 = 0;
    for (terms, 0..) |tj, j| {
        if (j == skip_idx) continue;
        add_term_bounds(&min_other, &max_other, tj.coeff, bounds[tj.var_id]);
    }
    return .{ .lo = min_other, .hi = max_other };
}

fn relax_slack_bounds(
    bounds: []types.IntBounds,
    terms: []const LinTerm,
    s_lo: ?i128,
    s_hi: ?i128,
) bool {
    assert(terms.len >= 2);
    assert(s_lo != null or s_hi != null);
    for (terms, 0..) |tk, k| {
        const oth = other_terms_bounds(bounds, terms, k);
        var lo_c: ?i128 = null;
        var hi_c: ?i128 = null;
        if (s_hi != null and oth.lo != null) {
            if (soft_i128(rat.checked_sub(s_hi.?, oth.lo.?))) |rhs| {
                if (tk.coeff > 0) hi_c = @divFloor(rhs, tk.coeff) else {
                    const neg_r = soft_i128(rat.checked_sub(0, rhs));
                    const neg_c = soft_i128(rat.checked_sub(0, tk.coeff));
                    if (neg_r != null and neg_c != null) lo_c = -@divFloor(-neg_r.?, neg_c.?);
                }
            }
        }
        if (s_lo != null and oth.hi != null) {
            if (soft_i128(rat.checked_sub(s_lo.?, oth.hi.?))) |rhs| {
                if (tk.coeff > 0) {
                    if (soft_i128(rat.checked_sub(0, rhs))) |nr| lo_c = -@divFloor(nr, tk.coeff);
                } else {
                    const neg_r = soft_i128(rat.checked_sub(0, rhs));
                    const neg_c = soft_i128(rat.checked_sub(0, tk.coeff));
                    if (neg_r != null and neg_c != null) hi_c = @divFloor(neg_r.?, neg_c.?);
                }
            }
        }
        if (lo_c != null or hi_c != null) {
            if (!tighten_var_bound(&bounds[tk.var_id], lo_c, hi_c)) return false;
        }
    }
    return true;
}

pub fn infer_level0_bounds(self: *Solver) Error!bool {
    assert(self.svars.items.len == self.col_rows.items.len);
    if (self.scope_acts.items.len != 0 or self.trail_lim.items.len != 0) return false;
    if (self.overflowed or self.unsat_level0) return false;
    if (self.qhead < self.trail.items.len) {
        if (try self.propagate()) {
            self.unsat_level0 = true;
            return false;
        }
    }
    if (self.overflowed or self.unsat_level0) return false;
    const n_orig = self.orig_vars.items.len;
    if (self.level0_bounds_trail_len == self.trail.items.len and
        self.level0_bounds_slacks == self.slack_defs.items.len and
        self.level0_bounds_cache.items.len == n_orig)
    {
        return true;
    }
    self.level0_bounds_cache.clearRetainingCapacity();
    try self.level0_bounds_cache.ensureTotalCapacity(self.gpa, n_orig);
    for (self.orig_vars.items) |svar| {
        const sv = self.svars.items[svar];
        const lo = if (sv.lb) |b| b.val else null;
        const hi = if (sv.ub) |b| b.val else null;
        if (lo != null and hi != null and lo.? > hi.?) return false;
        self.level0_bounds_cache.appendAssumeCapacity(.{ .lo = lo, .hi = hi });
    }
    var pass: u32 = 0;
    while (pass < 2) : (pass += 1) {
        for (self.slack_defs.items) |def| {
            const sv = self.svars.items[def.svar];
            const s_lo = if (sv.lb) |b| b.val else null;
            const s_hi = if (sv.ub) |b| b.val else null;
            if (s_lo == null and s_hi == null) continue;
            const slice = self.slack_terms.items[def.terms_start..][0..def.terms_len];
            if (!relax_slack_bounds(self.level0_bounds_cache.items, slice, s_lo, s_hi)) {
                return false;
            }
        }
    }
    self.level0_bounds_trail_len = self.trail.items.len;
    self.level0_bounds_slacks = self.slack_defs.items.len;
    assert(self.level0_bounds_cache.items.len == n_orig);
    return true;
}

pub fn lin_expr_level0_bounds(
    self: *Solver,
    terms: []const LinTerm,
    offset: i128,
) Error!types.IntBounds {
    assert(terms.len < (1 << 24));
    assert(self.orig_vars.items.len <= self.svars.items.len);
    if (terms.len == 0) return .{ .lo = offset, .hi = offset };
    if (!try infer_level0_bounds(self)) return .{};
    var lo: ?i128 = offset;
    var hi: ?i128 = offset;
    const cache = self.level0_bounds_cache.items;
    for (terms) |t| add_term_bounds(&lo, &hi, t.coeff, cache[t.var_id]);
    if (lo != null and hi != null and lo.? > hi.?) return .{};
    return .{ .lo = lo, .hi = hi };
}
