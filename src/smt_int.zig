//! Integer reasoning: parity cuts, GMI cuts, patching, and branch-and-bound.

const std = @import("std");
const assert = std.debug.assert;
const rat = @import("smt_rat.zig");
const smt = @import("smt.zig");
const types = @import("smt_types.zig");

const Solver = smt.Solver;
const Lit = types.Lit;
const ArithError = types.ArithError;
const Error = types.Error;
const LinTerm = types.LinTerm;
const lit_true = types.lit_true;
const lit_false = types.lit_false;
const no_clause = types.no_clause;
const neg = types.neg;
const SimplexStatus = types.SimplexStatus;
const dedup_lits = types.dedup_lits;
const find_row_coeff = types.find_row_coeff;
const Rat = rat.Rat;

/// Exact Diophantine parity check: if a row `b = sum a_j x_j` has all fractional-coeff
/// columns fixed (`lb == ub`), and `sum_{a_j not int} a_j * val(x_j)` is non-integral,
/// then NO integer solution exists! Handles unbounded parity (`x = 2y /\ x = 2z + 1`).
pub fn check_fixed_mod1(self: *Solver) Error!bool {
    assert(self.rows.items.len <= self.svars.items.len);
    for (self.rows.items) |row| {
        if (self.svars.items[row.basic].val.is_int()) continue;
        var all_frac_fixed = true;
        var frac_sum = Rat.zero;
        for (row.terms.items) |rt| {
            if (rt.coeff.is_int()) continue;
            const sv = self.svars.items[rt.col];
            if (sv.lb == null or sv.ub == null or sv.lb.?.val != sv.ub.?.val) {
                all_frac_fixed = false;
                break;
            }
            const term = Rat.mul(rt.coeff, Rat.from_int(sv.lb.?.val)) catch {
                all_frac_fixed = false;
                break;
            };
            frac_sum = Rat.add(frac_sum, term) catch {
                all_frac_fixed = false;
                break;
            };
        }
        if (!all_frac_fixed or frac_sum.is_int()) continue;
        self.confl_buf.clearRetainingCapacity();
        for (row.terms.items) |rt| {
            if (rt.coeff.is_int()) continue;
            const sv = self.svars.items[rt.col];
            const lb = sv.lb.?;
            const ub = sv.ub.?;
            if (!lb.is_branch and lb.reason != lit_true) {
                try self.confl_buf.append(self.gpa, neg(lb.reason));
            }
            if (!ub.is_branch and ub.reason != lit_true) {
                try self.confl_buf.append(self.gpa, neg(ub.reason));
            }
        }
        dedup_lits(&self.confl_buf);
        return true;
    }
    return false;
}

pub fn pick_fractional_orig(self: *const Solver) ?u32 {
    assert(self.orig_vars.items.len <= self.svars.items.len);
    var best: ?u32 = null;
    var best_span: u128 = std.math.maxInt(u128);
    for (self.orig_vars.items) |svar| {
        const sv = self.svars.items[svar];
        if (sv.val.is_int()) continue;
        var span: u128 = std.math.maxInt(u128) - 1;
        if (sv.lb != null and sv.ub != null and sv.ub.?.val >= sv.lb.?.val) {
            const diff = rat.checked_sub(sv.ub.?.val, sv.lb.?.val) catch std.math.maxInt(i128);
            if (diff >= 0) span = @intCast(diff);
        }
        if (best == null or span < best_span) {
            best = svar;
            best_span = span;
        }
    }
    return best;
}

/// Nudges non-fixed non-basic columns by small integers to satisfy basic integrality cheaply.
pub fn patch_int_vars(self: *Solver) void {
    assert(self.svars.items.len == self.col_rows.items.len);
    for (self.svars.items, 0..) |sv, col_usize| {
        if (sv.is_basic or !sv.val.is_int()) continue;
        if (sv.lb != null and sv.ub != null and sv.lb.?.val == sv.ub.?.val) continue;
        self.try_patch_col(@intCast(col_usize));
    }
}

/// Maps an `ArithError` result to `null`; `ArithError` carries no `OutOfMemory`.
fn overflow_to_null(result: anytype) ?@typeInfo(@TypeOf(result)).error_union.payload {
    assert(@typeInfo(@TypeOf(result)) == .error_union);
    assert(@typeInfo(@TypeOf(result)).error_union.error_set == ArithError);
    return result catch |err| switch (err) {
        error.ArithmeticOverflow => null,
    };
}

pub fn try_patch_col(self: *Solver, col: u32) void {
    assert(col < self.svars.items.len);
    assert(!self.svars.items[col].is_basic);
    for (self.col_rows.items[col].items) |ridx| {
        const row = &self.rows.items[ridx];
        const bval = self.svars.items[row.basic].val;
        if (bval.is_int()) continue;
        const coeff = find_row_coeff(row.terms.items, col) orelse continue;
        if (coeff.den <= 1 or coeff.den > 16) continue;
        var step: i128 = 1;
        while (step <= coeff.den) : (step += 1) {
            for ([_]i128{ step, -step }) |delta| {
                const add = overflow_to_null(Rat.mul(coeff, Rat.from_int(delta))) orelse continue;
                const cand = overflow_to_null(Rat.add(bval, add)) orelse continue;
                if (!cand.is_int()) continue;
                const keeps = self.delta_keeps_bounds(col, delta) catch |err| switch (err) {
                    error.ArithmeticOverflow => false,
                };
                if (keeps) {
                    self.apply_col_delta(col, delta);
                    return;
                }
            }
        }
    }
}

pub fn delta_keeps_bounds(self: *const Solver, col: u32, delta: i128) ArithError!bool {
    assert(col < self.svars.items.len);
    assert(delta != 0);
    const csv = self.svars.items[col];
    const nv = try rat.checked_add(csv.val.num, delta);
    if (csv.lb) |lb| if (nv < lb.val) return false;
    if (csv.ub) |ub| if (nv > ub.val) return false;
    for (self.col_rows.items[col].items) |ridx| {
        const row = &self.rows.items[ridx];
        const coeff = find_row_coeff(row.terms.items, col) orelse continue;
        const d = try Rat.mul(coeff, Rat.from_int(delta));
        const bsv = self.svars.items[row.basic];
        const nb = try Rat.add(bsv.val, d);
        if (bsv.lb) |lb| if (try nb.cmp_int(lb.val) == .lt) return false;
        if (bsv.ub) |ub| if (try nb.cmp_int(ub.val) == .gt) return false;
    }
    return true;
}

pub fn apply_col_delta(self: *Solver, col: u32, delta: i128) void {
    assert(col < self.svars.items.len);
    assert(!self.svars.items[col].is_basic);
    const csv = &self.svars.items[col];
    assert(csv.val.is_int());
    csv.val = Rat.from_int(rat.checked_add(csv.val.num, delta) catch unreachable);
    for (self.col_rows.items[col].items) |ridx| {
        const row = &self.rows.items[ridx];
        const coeff = find_row_coeff(row.terms.items, col) orelse continue;
        const d = Rat.mul(coeff, Rat.from_int(delta)) catch unreachable;
        self.svars.items[row.basic].val = Rat.add(
            self.svars.items[row.basic].val,
            d,
        ) catch unreachable;
        self.mark_row_dirty(ridx);
    }
}

/// Aligns non-basic columns in fractional rows onto bounds (or pivots free columns basic)
/// so every fractional-coeff non-basic column satisfies the GMI cut precondition.
pub fn align_nonbasics_for_gmi(self: *Solver) Error!SimplexStatus {
    assert(self.rows.items.len <= self.svars.items.len);
    var steps: u32 = 0;
    while (steps < 64) : (steps += 1) {
        if (self.find_unaligned_col()) |hit| {
            const sv = self.svars.items[hit.col];
            if (sv.lb) |lb| {
                self.update_nonbasic(hit.col, Rat.from_int(lb.val));
            } else if (sv.ub) |ub| {
                self.update_nonbasic(hit.col, Rat.from_int(ub.val));
            } else {
                const bsv = self.svars.items[self.rows.items[hit.ridx].basic];
                const tgt = Rat.from_int(bsv.val.floor_int());
                self.pivot(hit.ridx, hit.col, tgt) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ArithmeticOverflow => return .feasible,
                };
            }
            const st = try self.check_rational();
            if (st != .feasible) return st;
            continue;
        }
        break;
    }
    return .feasible;
}

const UnalignedCol = struct { ridx: u32, col: u32 };

pub fn find_unaligned_col(self: *const Solver) ?UnalignedCol {
    assert(self.rows.items.len <= self.svars.items.len);
    // Prefer bounded/one-sided non-bound columns first (strictly decreases non-bound count).
    for (self.rows.items, 0..) |row, ridx| {
        if (self.svars.items[row.basic].val.is_int()) continue;
        for (row.terms.items) |rt| {
            if (rt.coeff.is_int()) continue;
            const sv = self.svars.items[rt.col];
            if (!sv.val.is_int()) continue;
            const at_lb = sv.lb != null and sv.val.num == sv.lb.?.val;
            const at_ub = sv.ub != null and sv.val.num == sv.ub.?.val;
            if (!at_lb and !at_ub and (sv.lb != null or sv.ub != null)) {
                return .{ .ridx = @intCast(ridx), .col = rt.col };
            }
        }
    }
    for (self.rows.items, 0..) |row, ridx| {
        if (self.svars.items[row.basic].val.is_int()) continue;
        for (row.terms.items) |rt| {
            if (rt.coeff.is_int()) continue;
            const sv = self.svars.items[rt.col];
            if (sv.lb == null and sv.ub == null) {
                return .{ .ridx = @intCast(ridx), .col = rt.col };
            }
        }
    }
    return null;
}

const GmiTerm = struct { col: u32, at_lb: bool, bound_val: i128, h: Rat };

/// Attempts to derive an exact Gomory Mixed-Integer (GMI) cut from any fractional row.
/// Prefers immediate conflicts, then sparsest / smallest-LCM cuts on unbounded rows.
pub fn try_gomory_cut(self: *Solver, cuts_used: *u32) Error!?SimplexStatus {
    assert(self.rows.items.len <= self.svars.items.len);
    if (cuts_used.* >= self.budget.max_gmi_cuts) return null;
    var best_terms: std.ArrayList(LinTerm) = .empty;
    defer best_terms.deinit(self.gpa);
    var best_reasons: std.ArrayList(Lit) = .empty;
    defer best_reasons.deinit(self.gpa);
    var best_off: i128 = 0;
    var best_score: u64 = std.math.maxInt(u64);
    var cur_terms: std.ArrayList(LinTerm) = .empty;
    defer cur_terms.deinit(self.gpa);
    var cur_reasons: std.ArrayList(Lit) = .empty;
    defer cur_reasons.deinit(self.gpa);
    for (0..self.rows.items.len) |ridx| {
        const bsv = self.svars.items[self.rows.items[ridx].basic];
        if (bsv.val.is_int()) continue;
        cur_terms.clearRetainingCapacity();
        cur_reasons.clearRetainingCapacity();
        const built = (try self.build_gmi_row_cut(
            @intCast(ridx),
            &cur_terms,
            &cur_reasons,
        )) orelse continue;
        if (cur_terms.items.len == 0) {
            return self.emit_gmi_cut_clause(
                cur_terms.items,
                built.off,
                &cur_reasons,
                cuts_used,
            );
        }
        const is_unb = bsv.is_orig and (bsv.lb == null or bsv.ub == null);
        if (cur_terms.items.len > (if (is_unb) @as(usize, 16) else @as(usize, 6))) continue;
        const unb_pen: u64 = if (is_unb) 0 else 1000;
        const n_terms: u64 = @intCast(cur_terms.items.len);
        const score = unb_pen + n_terms * 100 + @as(u64, @intCast(built.lcm));
        if (score < best_score) {
            best_score = score;
            best_off = built.off;
            best_terms.clearRetainingCapacity();
            try best_terms.appendSlice(self.gpa, cur_terms.items);
            best_reasons.clearRetainingCapacity();
            try best_reasons.appendSlice(self.gpa, cur_reasons.items);
        }
    }
    if (best_score == std.math.maxInt(u64)) return null;
    return self.emit_gmi_cut_clause(best_terms.items, best_off, &best_reasons, cuts_used);
}

const BuiltCut = struct { off: i128, lcm: i128 };

pub fn build_gmi_row_cut(
    self: *Solver,
    ridx: u32,
    cut_terms: *std.ArrayList(LinTerm),
    reasons: *std.ArrayList(Lit),
) Error!?BuiltCut {
    assert(ridx < self.rows.items.len);
    const row = &self.rows.items[ridx];
    const f0 = self.svars.items[row.basic].val.frac();
    assert(f0.num > 0);
    assert(f0.num < f0.den);
    const one_m_f0: Rat = .{ .num = f0.den - f0.num, .den = f0.den };
    var gterms: std.ArrayList(GmiTerm) = .empty;
    defer gterms.deinit(self.gpa);
    var lcm: i128 = 1;
    for (row.terms.items) |rt| {
        const sv = self.svars.items[rt.col];
        if (!sv.val.is_int()) return null;
        if (rt.coeff.is_int()) continue;
        const at_lb = sv.lb != null and !sv.lb.?.is_branch and sv.val.num == sv.lb.?.val;
        const at_ub = sv.ub != null and !sv.ub.?.is_branch and sv.val.num == sv.ub.?.val;
        if (!at_lb and !at_ub) return null;
        if (at_lb and at_ub) {
            if (sv.lb.?.reason != lit_true) try reasons.append(self.gpa, neg(sv.lb.?.reason));
            if (sv.ub.?.reason != lit_true) try reasons.append(self.gpa, neg(sv.ub.?.reason));
            continue;
        }
        const c = if (at_lb) (overflow_to_null(rt.coeff.neg()) orelse return null) else rt.coeff;
        const r = c.frac();
        const cmp_r = overflow_to_null(r.cmp(f0)) orelse return null;
        const h_res = if (cmp_r != .gt)
            Rat.div(r, f0)
        else
            Rat.div(.{ .num = r.den - r.num, .den = r.den }, one_m_f0);
        const h = overflow_to_null(h_res) orelse return null;
        lcm = overflow_to_null(rat.lcm_i128(lcm, h.den)) orelse return null;
        if (lcm > 1000) return null;
        const bnd = if (at_lb) sv.lb.? else sv.ub.?;
        if (bnd.reason != lit_true) try reasons.append(self.gpa, neg(bnd.reason));
        try gterms.append(self.gpa, .{
            .col = rt.col,
            .at_lb = at_lb,
            .bound_val = bnd.val,
            .h = h,
        });
    }
    const off = (try self.scale_gmi_terms(gterms.items, lcm, cut_terms)) orelse return null;
    return .{ .off = off, .lcm = lcm };
}

pub fn scale_gmi_terms(
    self: *const Solver,
    gterms: []const GmiTerm,
    lcm: i128,
    cut_terms: *std.ArrayList(LinTerm),
) Error!?i128 {
    assert(lcm >= 1);
    assert(cut_terms.items.len == 0);
    const max_cut_coeff: i128 = 1000;
    if (lcm > max_cut_coeff) return null;
    var offset: i128 = lcm;
    for (gterms) |gt| {
        const scale_res = rat.checked_mul(gt.h.num, @divExact(lcm, gt.h.den));
        const scale = overflow_to_null(scale_res) orelse return null;
        if (scale > max_cut_coeff or scale < -max_cut_coeff) return null;
        const prod = overflow_to_null(rat.checked_mul(scale, gt.bound_val)) orelse return null;
        if (gt.at_lb) {
            offset = overflow_to_null(rat.checked_add(offset, prod)) orelse return null;
            const neg_s = overflow_to_null(rat.checked_neg(scale)) orelse return null;
            if (!try self.append_svar_to_orig(gt.col, neg_s, cut_terms)) return null;
        } else {
            offset = overflow_to_null(rat.checked_sub(offset, prod)) orelse return null;
            if (!try self.append_svar_to_orig(gt.col, scale, cut_terms)) return null;
        }
    }
    for (cut_terms.items) |t| {
        if (t.coeff > max_cut_coeff or t.coeff < -max_cut_coeff) return null;
    }
    return offset;
}

pub fn append_svar_to_orig(
    self: *const Solver,
    svar: u32,
    mult: i128,
    out: *std.ArrayList(LinTerm),
) Error!bool {
    assert(svar < self.svars.items.len);
    assert(mult != 0);
    const sv = self.svars.items[svar];
    if (sv.is_orig) {
        try out.append(self.gpa, .{ .var_id = sv.slack_def_idx, .coeff = mult });
        return true;
    }
    const def = self.slack_defs.items[sv.slack_def_idx];
    assert(def.svar == svar);
    const slice = self.slack_terms.items[def.terms_start..][0..def.terms_len];
    for (slice) |t| {
        const c = rat.checked_mul(t.coeff, mult) catch |err| switch (err) {
            error.ArithmeticOverflow => return false,
        };
        try out.append(self.gpa, .{ .var_id = t.var_id, .coeff = c });
    }
    return true;
}

pub fn emit_gmi_cut_clause(
    self: *Solver,
    cut_terms: []const LinTerm,
    offset: i128,
    reasons: *std.ArrayList(Lit),
    cuts_used: *u32,
) Error!?SimplexStatus {
    assert(cuts_used.* < self.budget.max_gmi_cuts);
    const cut_lit = self.mk_le_zero_core(cut_terms, offset) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ArithmeticOverflow => return null,
    };
    dedup_lits(reasons);
    if (cut_lit == lit_true) return null;
    if (cut_lit == lit_false or self.lit_val(cut_lit) == .f) {
        self.confl_buf.clearRetainingCapacity();
        if (cut_lit != lit_false) try self.confl_buf.append(self.gpa, cut_lit);
        try self.confl_buf.appendSlice(self.gpa, reasons.items);
        dedup_lits(&self.confl_buf);
        return .unsat;
    }
    if (self.lit_val(cut_lit) == .t) return null;
    var lemma: std.ArrayList(Lit) = .empty;
    defer lemma.deinit(self.gpa);
    try lemma.ensureTotalCapacity(self.gpa, reasons.items.len + 1);
    lemma.appendAssumeCapacity(cut_lit);
    for (reasons.items) |r| {
        if (r != cut_lit and r != lit_false) lemma.appendAssumeCapacity(r);
    }
    const max_lv: u32 = if (lemma.items.len >= 2)
        self.move_max_level_second(lemma.items)
    else
        0;
    try self.cancel_until(max_lv);
    if (lemma.items.len == 1) {
        if (!try self.enqueue_checked(cut_lit, no_clause)) {
            self.unsat_level0 = true;
            return .unsat;
        }
    } else {
        const lbd = try self.compute_lbd(lemma.items);
        const cid = try self.store_clause(lemma.items, true, lbd);
        try self.attach_clause(cid);
        const ok = try self.enqueue_checked(cut_lit, cid);
        assert(ok);
    }
    cuts_used.* += 1;
    return .cut;
}

pub fn has_unbounded_frac_orig(self: *const Solver) bool {
    assert(self.orig_vars.items.len <= self.svars.items.len);
    for (self.orig_vars.items) |svar| {
        const sv = self.svars.items[svar];
        if (sv.val.is_int()) continue;
        if (sv.lb == null or sv.ub == null) return true;
    }
    return false;
}

/// Bounded iterative branch-and-bound over integer variables.
/// Returns `.feasible`, `.cut` (new GMI lemma enqueued), `.unsat`, or `.unknown`.
pub fn check_integer(self: *Solver, gmi_cuts_used: *u32) Error!SimplexStatus {
    assert(self.bb_stack.items.len == 0);
    self.pivots_used = 0;
    const r0 = try self.check_rational();
    if (r0 != .feasible) return r0;
    if (self.pick_fractional_orig() == null) return .feasible;
    self.patch_int_vars();
    if (self.pick_fractional_orig() == null) return .feasible;
    if (try self.check_fixed_mod1()) return .unsat;
    if (self.has_unbounded_frac_orig()) {
        const fp = try self.align_nonbasics_for_gmi();
        if (fp != .feasible) return fp;
        if (self.pick_fractional_orig() == null) return .feasible;
        if (try self.check_fixed_mod1()) return .unsat;
        if (try self.try_gomory_cut(gmi_cuts_used)) |gmi_st| return gmi_st;
    }

    const base_mark: u32 = @intCast(self.bound_trail.items.len);
    self.bb_reasons.clearRetainingCapacity();
    defer {
        self.bb_stack.clearRetainingCapacity();
        self.undo_bounds_to(base_mark);
    }
    return self.run_bb_loop();
}

pub fn run_bb_loop(self: *Solver) Error!SimplexStatus {
    assert(self.bb_stack.items.len == 0);
    const first = self.pick_fractional_orig().?;
    const mark0: u32 = @intCast(self.bound_trail.items.len);
    const f0 = self.svars.items[first].val.floor_int();
    const sv0 = self.svars.items[first];
    try self.bb_stack.append(self.gpa, .{
        .svar = first,
        .floor_val = f0,
        .undo_mark = mark0,
        .phase = .try_left,
        .first_upper = !(sv0.lb == null and sv0.ub != null),
    });
    var nodes: u32 = 0;
    while (self.bb_stack.items.len > 0) : (nodes += 1) {
        if (self.overflowed) {
            self.last_unknown = .overflow;
            return .unknown;
        }
        if (nodes >= self.budget.max_bb_nodes) {
            self.last_unknown = .bb_nodes;
            return .unknown;
        }
        const res = try self.step_bb_node();
        if (res == .feasible or res == .unknown) return res;
    }
    self.confl_buf.clearRetainingCapacity();
    try self.confl_buf.appendSlice(self.gpa, self.bb_reasons.items);
    dedup_lits(&self.confl_buf);
    return .unsat;
}

pub fn step_bb_node(self: *Solver) Error!SimplexStatus {
    assert(self.bb_stack.items.len > 0);
    const top = &self.bb_stack.items[self.bb_stack.items.len - 1];
    if (top.phase == .cleanup) {
        self.undo_bounds_to(top.undo_mark);
        _ = self.bb_stack.pop();
        return .unsat;
    }
    const svar = top.svar;
    const is_first = top.phase == .try_left;
    const is_upper = if (is_first) top.first_upper else !top.first_upper;
    const bound_val = if (is_upper) top.floor_val else rat.checked_add(top.floor_val, 1) catch {
        self.overflowed = true;
        return .unknown;
    };
    if (is_first) {
        top.phase = .try_right;
    } else {
        self.undo_bounds_to(top.undo_mark);
        top.phase = .cleanup;
    }
    const immediate = try self.assert_svar_bound(
        svar,
        is_upper,
        bound_val,
        lit_true,
        self.cur_level(),
        true,
    );
    if (immediate) {
        try self.bb_reasons.appendSlice(self.gpa, self.confl_buf.items);
        return .unsat;
    }
    const st = try self.check_rational();
    if (st == .unknown) return .unknown;
    if (st == .unsat) {
        try self.bb_reasons.appendSlice(self.gpa, self.confl_buf.items);
        return .unsat;
    }
    if (try self.check_fixed_mod1()) {
        try self.bb_reasons.appendSlice(self.gpa, self.confl_buf.items);
        return .unsat;
    }
    const next_frac = self.pick_fractional_orig() orelse return .feasible;
    if (self.bb_stack.items.len >= self.budget.max_bb_depth) {
        self.last_unknown = .bb_depth;
        return .unknown;
    }
    const mk: u32 = @intCast(self.bound_trail.items.len);
    const svn = self.svars.items[next_frac];
    const fl = svn.val.floor_int();
    try self.bb_stack.append(self.gpa, .{
        .svar = next_frac,
        .floor_val = fl,
        .undo_mark = mk,
        .phase = .try_left,
        .first_upper = !(svn.lb == null and svn.ub != null),
    });
    return .unsat;
}
