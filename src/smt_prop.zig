//! SAT assignment, trail management, and Boolean/theory propagation.

const std = @import("std");
const assert = std.debug.assert;
const rat = @import("smt_rat.zig");
const smt = @import("smt.zig");
const types = @import("smt_types.zig");

const Solver = smt.Solver;
const Lit = types.Lit;
const Error = types.Error;
const lit_true = types.lit_true;
const no_clause = types.no_clause;
const binary_reason_bit = types.binary_reason_bit;
const pos = types.pos;
const neg = types.neg;
const var_of = types.var_of;
const is_neg = types.is_neg;
const Tri = types.Tri;
const checked_add = rat.checked_add;

// ---------------------------------------------------------------- SAT assignment & propagation

pub inline fn lit_val(self: *const Solver, l: Lit) Tri {
    const v = self.vals.items[var_of(l)];
    if (v == .undef) return .undef;
    const positive = (v == .t);
    return if (positive != is_neg(l)) .t else .f;
}

pub inline fn cur_level(self: *const Solver) u32 {
    assert(self.trail_lim.items.len <= self.vals.items.len + 4096);
    return @intCast(self.trail_lim.items.len);
}

pub fn new_decision_level(self: *Solver) Error!void {
    assert(self.trail.items.len <= self.vals.items.len);
    const mark: u32 = @intCast(self.trail.items.len);
    try self.trail_lim.append(self.gpa, mark);
    assert(self.trail_lim.items.len > 0);
}

pub fn enqueue_checked(self: *Solver, lit: Lit, reason: u32) Error!bool {
    assert(var_of(lit) < self.vals.items.len);
    const cur = self.lit_val(lit);
    if (cur == .t) return true;
    if (cur == .f) return false;
    const v = var_of(lit);
    self.vals.items[v] = if (is_neg(lit)) .f else .t;
    self.levels.items[v] = self.cur_level();
    self.reasons.items[v] = reason;
    self.saved_phase.items[v] = !is_neg(lit);
    try self.trail.append(self.gpa, lit);
    assert(self.lit_val(lit) == .t);
    return true;
}

pub fn cancel_until(self: *Solver, target_level: u32) Error!void {
    assert(target_level <= self.cur_level());
    if (self.cur_level() <= target_level) return;
    const cut = self.trail_lim.items[target_level];
    var i = self.trail.items.len;
    while (i > cut) {
        i -= 1;
        const l = self.trail.items[i];
        const v = var_of(l);
        self.vals.items[v] = .undef;
        self.reasons.items[v] = no_clause;
        if (v > 0) try self.heap_insert(v);
    }
    self.trail.items.len = cut;
    self.trail_lim.items.len = target_level;
    self.qhead = cut;
    self.undo_bounds(target_level);
    assert(self.cur_level() == target_level);
}

pub fn undo_bounds(self: *Solver, target_level: u32) void {
    assert(self.svars.items.len > 0 or self.bound_trail.items.len == 0);
    while (self.bound_trail.items.len > 0) {
        const top = self.bound_trail.items[self.bound_trail.items.len - 1];
        if (top.level <= target_level) break;
        _ = self.bound_trail.pop();
        if (top.is_upper) {
            self.svars.items[top.svar].ub = top.prev;
        } else {
            self.svars.items[top.svar].lb = top.prev;
        }
    }
    assert(self.bound_trail.items.len == 0 or
        self.bound_trail.items[self.bound_trail.items.len - 1].level <= target_level);
}

pub fn undo_bounds_to(self: *Solver, mark: u32) void {
    assert(mark <= self.bound_trail.items.len);
    while (self.bound_trail.items.len > mark) {
        const top = self.bound_trail.pop().?;
        if (top.is_upper) {
            self.svars.items[top.svar].ub = top.prev;
        } else {
            self.svars.items[top.svar].lb = top.prev;
        }
    }
    assert(self.bound_trail.items.len == mark);
}

/// Propagates Boolean unit clauses and eager single-variable theory bounds.
/// Returns true if a conflict was recorded in `self.confl_buf`.
pub fn propagate(self: *Solver) Error!bool {
    assert(self.qhead <= self.trail.items.len);
    self.confl_buf.clearRetainingCapacity();
    while (self.qhead < self.trail.items.len) {
        const p = self.trail.items[self.qhead];
        self.qhead += 1;
        if (try self.propagate_lit_theory(p)) return true;
        if (try self.propagate_lit_watches(p)) return true;
    }
    assert(self.qhead == self.trail.items.len);
    return false;
}

pub fn propagate_lit_theory(self: *Solver, p: Lit) Error!bool {
    assert(self.lit_val(p) == .t);
    const atom = self.atom_of_bvar.items[var_of(p)] orelse return false;
    const is_upper = !is_neg(p);
    const bound_val = if (is_upper) atom.bound else checked_add(atom.bound, 1) catch {
        self.overflowed = true;
        return false;
    };
    const lvl = self.levels.items[var_of(p)];
    if (try self.assert_svar_bound(atom.svar, is_upper, bound_val, p, lvl, false)) {
        return true;
    }
    return self.propagate_same_var_atoms(atom.svar, p);
}

pub fn propagate_same_var_atoms(self: *Solver, svar: u32, reason_lit: Lit) Error!bool {
    assert(svar < self.svars.items.len);
    assert(self.lit_val(reason_lit) == .t);
    const sv = self.svars.items[svar];
    const bin_reason = binary_reason_bit | reason_lit;
    for (self.atoms_of_svar.items[svar].items) |aref| {
        const alit = pos(aref.bvar);
        if (sv.ub) |ub| {
            if (ub.val <= aref.bound) {
                const st = self.lit_val(alit);
                if (st == .f) {
                    try self.record_pair_conflict(ub.reason, neg(alit));
                    return true;
                }
                if (st == .undef) _ = try self.enqueue_checked(alit, bin_reason);
            }
        }
        if (sv.lb) |lb| {
            if (lb.val > aref.bound) {
                const nlit = neg(alit);
                const st = self.lit_val(nlit);
                if (st == .f) {
                    try self.record_pair_conflict(lb.reason, alit);
                    return true;
                }
                if (st == .undef) _ = try self.enqueue_checked(nlit, bin_reason);
            }
        }
    }
    return false;
}

pub fn record_pair_conflict(self: *Solver, a: Lit, b: Lit) Error!void {
    assert(self.lit_val(a) == .t);
    assert(self.lit_val(b) == .t);
    self.confl_buf.clearRetainingCapacity();
    if (a != lit_true) try self.confl_buf.append(self.gpa, neg(a));
    if (b != lit_true and b != a) try self.confl_buf.append(self.gpa, neg(b));
    assert(self.confl_buf.items.len <= 2);
}

pub fn propagate_lit_watches(self: *Solver, p: Lit) Error!bool {
    assert(p < self.watches.items.len);
    var i: usize = 0;
    var j: usize = 0;
    while (i < self.watches.items[p].items.len) {
        const w = self.watches.items[p].items[i];
        i += 1;
        if (self.lit_val(w.blocker) == .t) {
            self.watches.items[p].items[j] = w;
            j += 1;
            continue;
        }
        const cl = self.clauses.items[w.clause];
        const lits = self.clause_lits.items[cl.start..][0..cl.len];
        const false_lit = neg(p);
        if (lits[0] == false_lit) {
            lits[0] = lits[1];
            lits[1] = false_lit;
        }
        assert(lits[1] == false_lit);
        const first = lits[0];
        if (first != w.blocker and self.lit_val(first) == .t) {
            self.watches.items[p].items[j] = .{ .clause = w.clause, .blocker = first };
            j += 1;
            continue;
        }
        if (try self.relink_watch(w.clause, lits)) continue;
        self.watches.items[p].items[j] = .{ .clause = w.clause, .blocker = first };
        j += 1;
        if (self.lit_val(first) == .f) {
            while (i < self.watches.items[p].items.len) : (i += 1) {
                self.watches.items[p].items[j] = self.watches.items[p].items[i];
                j += 1;
            }
            self.watches.items[p].items.len = j;
            self.confl_buf.clearRetainingCapacity();
            try self.confl_buf.appendSlice(self.gpa, lits);
            return true;
        }
        _ = try self.enqueue_checked(first, w.clause);
    }
    self.watches.items[p].items.len = j;
    return false;
}

pub fn relink_watch(self: *Solver, cid: u32, lits: []Lit) Error!bool {
    assert(lits.len >= 2);
    var k: usize = 2;
    while (k < lits.len) : (k += 1) {
        if (self.lit_val(lits[k]) != .f) {
            const tmp = lits[1];
            lits[1] = lits[k];
            lits[k] = tmp;
            try self.watches.items[neg(lits[1])].append(
                self.gpa,
                .{ .clause = cid, .blocker = lits[0] },
            );
            assert(self.lit_val(lits[1]) != .f);
            return true;
        }
    }
    return false;
}
