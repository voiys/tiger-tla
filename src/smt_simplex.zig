//! Dutertre-de Moura Simplex tableau: bound assertion, pivoting, and conflicts.

const std = @import("std");
const assert = std.debug.assert;
const rat = @import("smt_rat.zig");
const smt = @import("smt.zig");
const types = @import("smt_types.zig");

const Solver = smt.Solver;
const Lit = types.Lit;
const ArithError = types.ArithError;
const Error = types.Error;
const lit_true = types.lit_true;
const invalid_u32 = types.invalid_u32;
const neg = types.neg;
const Bound = types.Bound;
const SimplexStatus = types.SimplexStatus;
const dedup_lits = types.dedup_lits;
const find_row_coeff = types.find_row_coeff;
const col_remove_row = types.col_remove_row;
const Rat = rat.Rat;

// ---------------------------------------------------------------- Simplex & Integer B&B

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
    const sv = &self.svars.items[svar];
    if (is_upper) {
        if (sv.ub) |ub| {
            if (val >= ub.val) return false;
        }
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
        if (!sv.is_basic) {
            const cmp = sv.val.cmp_int(val) catch {
                self.overflowed = true;
                return false;
            };
            if (cmp == .gt) self.update_nonbasic(svar, Rat.from_int(val));
        }
        return false;
    }
    if (sv.lb) |lb| {
        if (val <= lb.val) return false;
    }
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
    if (!sv.is_basic) {
        const cmp = sv.val.cmp_int(val) catch {
            self.overflowed = true;
            return false;
        };
        if (cmp == .lt) self.update_nonbasic(svar, Rat.from_int(val));
    }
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
    }
}

pub fn repair_nonbasic_bounds(self: *Solver) bool {
    assert(self.svars.items.len == self.col_rows.items.len);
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
    if (self.overflowed) {
        self.last_unknown = .overflow;
        return .unknown;
    }
    if (!self.repair_nonbasic_bounds()) {
        self.last_unknown = .overflow;
        return .unknown;
    }
    var steps: u32 = 0;
    while (steps < self.budget.max_pivots) : (steps += 1) {
        if (self.overflowed) {
            self.last_unknown = .overflow;
            return .unknown;
        }
        if (self.pivots_used >= self.budget.max_pivots) {
            self.last_unknown = .pivots;
            return .unknown;
        }
        const viol = self.pick_violated_basic() catch {
            self.last_unknown = .overflow;
            return .unknown;
        };
        const pick = viol orelse return .feasible;
        const enter = self.pick_entering_col(pick.ridx, pick.need_inc) catch {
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
    self.last_unknown = .pivots;
    return .unknown;
}

const ViolatedBasic = struct { ridx: u32, basic: u32, need_inc: bool };

/// Bland's rule: smallest variable ID among basic variables violating a bound.
pub fn pick_violated_basic(self: *Solver) ArithError!?ViolatedBasic {
    assert(self.rows.items.len <= self.svars.items.len);
    var best: ?ViolatedBasic = null;
    for (self.rows.items, 0..) |row, ridx| {
        const sv = self.svars.items[row.basic];
        assert(sv.is_basic);
        if (best) |b| {
            if (row.basic >= b.basic) continue;
        }
        if (sv.lb) |lb| {
            if (try sv.val.cmp_int(lb.val) == .lt) {
                best = .{ .ridx = @intCast(ridx), .basic = row.basic, .need_inc = true };
                continue;
            }
        }
        if (sv.ub) |ub| {
            if (try sv.val.cmp_int(ub.val) == .gt) {
                best = .{ .ridx = @intCast(ridx), .basic = row.basic, .need_inc = false };
            }
        }
    }
    return best;
}

/// Bland's rule: smallest column ID in `row` that can move `basic` toward its violated bound.
pub fn pick_entering_col(self: *const Solver, ridx: u32, need_inc: bool) ArithError!?u32 {
    assert(ridx < self.rows.items.len);
    const terms = self.rows.items[ridx].terms.items;
    // Row terms are kept sorted by `col`, so the first eligible term has the smallest col ID.
    for (terms) |rt| {
        const sv = self.svars.items[rt.col];
        assert(!sv.is_basic);
        const want_inc_col = (rt.coeff.num > 0) == need_inc;
        if (want_inc_col) {
            if (sv.ub == null or try sv.val.cmp_int(sv.ub.?.val) == .lt) return rt.col;
        } else {
            if (sv.lb == null or try sv.val.cmp_int(sv.lb.?.val) == .gt) return rt.col;
        }
    }
    return null;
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

pub fn pivot(self: *Solver, ridx: u32, enter_col: u32, target_basic_val: Rat) Error!void {
    assert(ridx < self.rows.items.len);
    assert(!self.svars.items[enter_col].is_basic);
    const leave_var = self.rows.items[ridx].basic;
    assert(self.svars.items[leave_var].is_basic);
    const a_ij = find_row_coeff(self.rows.items[ridx].terms.items, enter_col).?;
    assert(a_ij.num != 0);

    const diff_val = try Rat.sub(target_basic_val, self.svars.items[leave_var].val);
    const theta = try Rat.div(diff_val, a_ij);
    // Build new pivot row: enter_col = (1/a_ij)*leave_var + sum_{k!=enter} (-a_ik/a_ij)*k.
    self.row_scratch.clearRetainingCapacity();
    const inv_a = try Rat.div(Rat.one, a_ij);
    try self.row_scratch.append(self.gpa, .{ .col = leave_var, .coeff = inv_a });
    for (self.rows.items[ridx].terms.items) |rt| {
        if (rt.col == enter_col) continue;
        const nc = try Rat.neg(try Rat.div(rt.coeff, a_ij));
        try self.row_scratch.append(self.gpa, .{ .col = rt.col, .coeff = nc });
    }
    try self.compress_row_scratch();

    // Update values of leave_var, enter_col, and every other basic row referencing enter_col.
    self.svars.items[leave_var].val = target_basic_val;
    self.svars.items[enter_col].val = try Rat.add(self.svars.items[enter_col].val, theta);
    for (self.col_rows.items[enter_col].items) |other_ridx| {
        if (other_ridx == ridx) continue;
        const orow = &self.rows.items[other_ridx];
        const c = find_row_coeff(orow.terms.items, enter_col) orelse continue;
        const delta = try Rat.mul(c, theta);
        self.svars.items[orow.basic].val = try Rat.add(self.svars.items[orow.basic].val, delta);
    }

    // Replace pivot row terms & update column occurrence lists.
    for (self.rows.items[ridx].terms.items) |rt| {
        col_remove_row(&self.col_rows.items[rt.col], ridx);
    }
    self.rows.items[ridx].basic = enter_col;
    self.rows.items[ridx].terms.clearRetainingCapacity();
    try self.rows.items[ridx].terms.appendSlice(self.gpa, self.row_scratch.items);
    for (self.rows.items[ridx].terms.items) |rt| {
        try self.col_rows.items[rt.col].append(self.gpa, ridx);
    }
    self.svars.items[leave_var].is_basic = false;
    self.svars.items[leave_var].row_idx = invalid_u32;
    self.svars.items[enter_col].is_basic = true;
    self.svars.items[enter_col].row_idx = ridx;

    // Substitute `enter_col` out of all other rows referencing it.
    try self.substitute_col_out(ridx, enter_col);
}

pub fn substitute_col_out(self: *Solver, pivot_ridx: u32, enter_col: u32) Error!void {
    assert(pivot_ridx < self.rows.items.len);
    assert(self.svars.items[enter_col].is_basic);
    var affected: std.ArrayList(u32) = .empty;
    defer affected.deinit(self.gpa);
    try affected.appendSlice(self.gpa, self.col_rows.items[enter_col].items);
    for (affected.items) |ridx| {
        if (ridx == pivot_ridx) continue;
        const c = find_row_coeff(self.rows.items[ridx].terms.items, enter_col) orelse continue;
        self.row_scratch.clearRetainingCapacity();
        for (self.rows.items[ridx].terms.items) |rt| {
            if (rt.col != enter_col) try self.row_scratch.append(self.gpa, rt);
        }
        for (self.rows.items[pivot_ridx].terms.items) |pt| {
            try self.row_scratch.append(self.gpa, .{
                .col = pt.col,
                .coeff = try Rat.mul(c, pt.coeff),
            });
        }
        try self.compress_row_scratch();
        for (self.rows.items[ridx].terms.items) |rt| {
            col_remove_row(&self.col_rows.items[rt.col], ridx);
        }
        self.rows.items[ridx].terms.clearRetainingCapacity();
        try self.rows.items[ridx].terms.appendSlice(self.gpa, self.row_scratch.items);
        for (self.rows.items[ridx].terms.items) |rt| {
            try self.col_rows.items[rt.col].append(self.gpa, ridx);
        }
    }
    assert(self.col_rows.items[enter_col].items.len == 0);
}
