//! Linear-arithmetic atoms, slack interning, tableau rows, and finite sets.

const std = @import("std");
const assert = std.debug.assert;
const rat = @import("smt_rat.zig");
const smt = @import("smt.zig");
const types = @import("smt_types.zig");

const Solver = smt.Solver;
const Lit = types.Lit;
const ArithVar = types.ArithVar;
const Error = types.Error;
const LinTerm = types.LinTerm;
const FiniteSet = types.FiniteSet;
const lit_true = types.lit_true;
const lit_false = types.lit_false;
const no_clause = types.no_clause;
const pos = types.pos;
const neg = types.neg;
const var_of = types.var_of;
const RowTerm = types.RowTerm;
const Row = types.Row;
const AtomKey = types.AtomKey;
const Rat = rat.Rat;

// ---------------------------------------------------------------- linear arithmetic atoms

/// Encodes `sum(terms) + offset <= 0` as a canonicalized, interned boolean literal.
pub fn mk_le_zero(self: *Solver, terms: []const LinTerm, offset: i128) Error!Lit {
    assert(self.trail_lim.items.len == 0);
    assert(terms.len < (1 << 24));
    return self.mk_le_zero_core(terms, offset);
}

pub fn mk_le_zero_core(self: *Solver, terms: []const LinTerm, offset: i128) Error!Lit {
    assert(terms.len < (1 << 24));
    try self.canonicalize_terms(terms);
    const canon = self.term_scratch.items;
    if (canon.len == 0) {
        return if (offset <= 0) lit_true else lit_false;
    }
    const rhs0 = try rat.checked_neg(offset);
    var g: u128 = 0;
    for (canon) |t| g = rat.gcd_u128(g, try rat.abs_i128(t.coeff));
    assert(g >= 1);
    const gi: i128 = @intCast(g);
    const rhs = @divFloor(rhs0, gi);
    for (canon) |*t| t.coeff = @divExact(t.coeff, gi);
    if (canon.len == 1) {
        const svar = self.orig_vars.items[canon[0].var_id];
        if (canon[0].coeff > 0) {
            assert(canon[0].coeff == 1);
            return self.intern_upper_atom(svar, rhs);
        }
        assert(canon[0].coeff == -1);
        // -x <= rhs  <=>  x >= -rhs  <=>  ~(x <= -rhs - 1)
        const lb = try rat.checked_neg(rhs);
        const ub_neg = try rat.checked_sub(lb, 1);
        return neg(try self.intern_upper_atom(svar, ub_neg));
    }
    var flip = false;
    if (canon[0].coeff < 0) {
        flip = true;
        for (canon) |*t| t.coeff = try rat.checked_neg(t.coeff);
    }
    const svar = try self.intern_slack(canon);
    if (!flip) {
        return self.intern_upper_atom(svar, rhs);
    }
    const lb = try rat.checked_neg(rhs);
    const ub_neg = try rat.checked_sub(lb, 1);
    return neg(try self.intern_upper_atom(svar, ub_neg));
}

pub fn mk_le(
    self: *Solver,
    lhs: []const LinTerm,
    lhs_c: i128,
    rhs: []const LinTerm,
    rhs_c: i128,
) Error!Lit {
    assert(self.trail_lim.items.len == 0);
    var combined: std.ArrayList(LinTerm) = .empty;
    defer combined.deinit(self.gpa);
    try combined.ensureTotalCapacity(self.gpa, lhs.len + rhs.len);
    for (lhs) |t| combined.appendAssumeCapacity(t);
    for (rhs) |t| combined.appendAssumeCapacity(.{
        .var_id = t.var_id,
        .coeff = try rat.checked_neg(t.coeff),
    });
    const off = try rat.checked_sub(lhs_c, rhs_c);
    assert(combined.items.len == lhs.len + rhs.len);
    return self.mk_le_zero(combined.items, off);
}

pub fn mk_lt(
    self: *Solver,
    lhs: []const LinTerm,
    lhs_c: i128,
    rhs: []const LinTerm,
    rhs_c: i128,
) Error!Lit {
    assert(self.trail_lim.items.len == 0);
    const lhs_plus1 = try rat.checked_add(lhs_c, 1);
    assert(lhs_plus1 > lhs_c);
    return self.mk_le(lhs, lhs_plus1, rhs, rhs_c);
}

pub fn mk_ge(
    self: *Solver,
    lhs: []const LinTerm,
    lhs_c: i128,
    rhs: []const LinTerm,
    rhs_c: i128,
) Error!Lit {
    assert(self.trail_lim.items.len == 0);
    assert(lhs.len < (1 << 24));
    assert(rhs.len < (1 << 24));
    return self.mk_le(rhs, rhs_c, lhs, lhs_c);
}

pub fn mk_gt(
    self: *Solver,
    lhs: []const LinTerm,
    lhs_c: i128,
    rhs: []const LinTerm,
    rhs_c: i128,
) Error!Lit {
    assert(self.trail_lim.items.len == 0);
    assert(lhs.len < (1 << 24));
    assert(rhs.len < (1 << 24));
    return self.mk_lt(rhs, rhs_c, lhs, lhs_c);
}

pub fn mk_eq(
    self: *Solver,
    lhs: []const LinTerm,
    lhs_c: i128,
    rhs: []const LinTerm,
    rhs_c: i128,
) Error!Lit {
    assert(self.trail_lim.items.len == 0);
    const le = try self.mk_le(lhs, lhs_c, rhs, rhs_c);
    const ge = try self.mk_ge(lhs, lhs_c, rhs, rhs_c);
    assert(var_of(le) < self.vals.items.len);
    return self.mk_and(&.{ le, ge });
}

pub fn mk_ne(
    self: *Solver,
    lhs: []const LinTerm,
    lhs_c: i128,
    rhs: []const LinTerm,
    rhs_c: i128,
) Error!Lit {
    assert(self.trail_lim.items.len == 0);
    const eq = try self.mk_eq(lhs, lhs_c, rhs, rhs_c);
    assert(var_of(eq) < self.vals.items.len);
    return neg(eq);
}

/// Maps Boolean literal `lit` to an integer `0/1` indicator (`lit => x = 1`, `~lit => x = 0`).
pub fn mk_bool_indicator(self: *Solver, lit: Lit) Error!ArithVar {
    assert(self.trail_lim.items.len == 0);
    assert(var_of(lit) < self.vals.items.len);
    if (self.scope_acts.items.len == 0) {
        if (self.indicator_cache.get(lit)) |cached| return cached;
    }
    const v = try self.new_int();
    const t = [1]LinTerm{.{ .var_id = v, .coeff = 1 }};
    if (lit == lit_true) {
        try self.assert_lit(try self.mk_eq(&t, 0, &.{}, 1));
    } else if (lit == lit_false) {
        try self.assert_lit(try self.mk_eq(&t, 0, &.{}, 0));
    } else {
        try self.assert_lit(try self.mk_ge(&t, 0, &.{}, 0));
        try self.assert_lit(try self.mk_le(&t, 0, &.{}, 1));
        const is_one = try self.mk_ge(&t, 0, &.{}, 1);
        const is_zero = try self.mk_le(&t, 0, &.{}, 0);
        try self.add_clause(&.{ neg(lit), is_one });
        try self.add_clause(&.{ lit, is_zero });
    }
    if (self.scope_acts.items.len == 0) {
        try self.indicator_cache.put(self.gpa, lit, v);
    }
    return v;
}

// ---------------------------------------------------------------- finite-domain arrays & sets

pub fn finite_set_const(self: *Solver, bits: []const Lit) Error!FiniteSet {
    assert(self.trail_lim.items.len == 0);
    assert(bits.len <= 256);
    const start: u32 = @intCast(self.set_lits.items.len);
    try self.set_lits.appendSlice(self.gpa, bits);
    return .{ .start = start, .len = @intCast(bits.len) };
}

/// Returns an `ArithVar` constrained to equal the exact cardinality `|{i : set[i]}|`.
pub fn finite_set_card_var(self: *Solver, set: FiniteSet) Error!ArithVar {
    assert(self.trail_lim.items.len == 0);
    assert(@as(usize, set.start) + set.len <= self.set_lits.items.len);
    const card = try self.new_int();
    const ct = [1]LinTerm{.{ .var_id = card, .coeff = 1 }};
    try self.assert_lit(try self.mk_ge(&ct, 0, &.{}, 0));
    try self.assert_lit(try self.mk_le(&ct, 0, &.{}, set.len));
    var terms: std.ArrayList(LinTerm) = .empty;
    defer terms.deinit(self.gpa);
    try terms.ensureTotalCapacity(self.gpa, set.len);
    var const_ones: i128 = 0;
    for (0..set.len) |i| {
        const bit = self.set_lits.items[set.start + i];
        if (bit == lit_false) continue;
        if (bit == lit_true) {
            const_ones += 1;
            continue;
        }
        const ind = try self.mk_bool_indicator(bit);
        terms.appendAssumeCapacity(.{ .var_id = ind, .coeff = 1 });
    }
    try self.assert_lit(try self.mk_eq(&ct, 0, terms.items, const_ones));
    return card;
}

pub fn canonicalize_terms(self: *Solver, terms: []const LinTerm) Error!void {
    assert(terms.len < (1 << 24));
    self.term_scratch.clearRetainingCapacity();
    try self.term_scratch.ensureTotalCapacity(self.gpa, terms.len);
    for (terms) |t| {
        assert(t.var_id < self.orig_vars.items.len);
        if (t.coeff != 0) self.term_scratch.appendAssumeCapacity(t);
    }
    std.mem.sort(LinTerm, self.term_scratch.items, {}, struct {
        fn lt(_: void, a: LinTerm, b: LinTerm) bool {
            return a.var_id < b.var_id;
        }
    }.lt);
    var w: usize = 0;
    for (self.term_scratch.items) |t| {
        if (w > 0 and self.term_scratch.items[w - 1].var_id == t.var_id) {
            const sum = try rat.checked_add(self.term_scratch.items[w - 1].coeff, t.coeff);
            if (sum == 0) {
                w -= 1;
            } else {
                self.term_scratch.items[w - 1].coeff = sum;
            }
        } else {
            self.term_scratch.items[w] = t;
            w += 1;
        }
    }
    self.term_scratch.items.len = w;
}

pub fn intern_upper_atom(self: *Solver, svar: u32, bound: i128) Error!Lit {
    assert(svar < self.svars.items.len);
    const key: AtomKey = .{ .svar = svar, .bound = bound };
    if (self.atom_map.get(key)) |bv| {
        assert(bv < self.vals.items.len);
        return pos(bv);
    }
    const bv = try self.alloc_bool_var(.{ .svar = svar, .bound = bound });
    try self.atom_map.put(self.gpa, key, bv);
    try self.atoms_of_svar.items[svar].append(self.gpa, .{ .bound = bound, .bvar = bv });
    // Apply existing level-0 bounds immediately if this new atom is already implied.
    if (self.cur_level() == 0) {
        const sv = self.svars.items[svar];
        if (sv.ub) |ub| {
            if (ub.val <= bound) {
                if (!try self.enqueue_checked(pos(bv), no_clause)) self.unsat_level0 = true;
            }
        }
        if (sv.lb) |lb| {
            if (lb.val > bound) {
                if (!try self.enqueue_checked(neg(pos(bv)), no_clause)) {
                    self.unsat_level0 = true;
                }
            }
        }
    }
    return pos(bv);
}

fn hash_slack_terms(terms: []const LinTerm) u64 {
    assert(terms.len >= 2);
    var h: u64 = @as(u64, terms.len) *% 0x9E37_79B9_7F4A_7C15;
    for (terms) |t| {
        const c_lo: u64 = @truncate(@as(u128, @bitCast(t.coeff)));
        const c_hi: u64 = @truncate(@as(u128, @bitCast(t.coeff)) >> 64);
        h = (h ^ t.var_id) *% 0xBF58_476D_1CE4_E5B9;
        h = (h ^ c_lo) *% 0x94D0_49BB_1331_11EB;
        h = (h ^ c_hi) *% 0xBF58_476D_1CE4_E5B9;
    }
    assert(terms[0].coeff > 0);
    return h;
}

fn terms_eql(a: []const LinTerm, b: []const LinTerm) bool {
    assert(a.len < (1 << 24));
    assert(b.len < (1 << 24));
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x.var_id != y.var_id or x.coeff != y.coeff) return false;
    }
    return true;
}

pub fn intern_slack(self: *Solver, terms: []const LinTerm) Error!u32 {
    assert(terms.len >= 2);
    const h = hash_slack_terms(terms);
    if (self.slack_buckets.get(h)) |bucket| {
        for (bucket.items) |def_idx| {
            const def = self.slack_defs.items[def_idx];
            const slice = self.slack_terms.items[def.terms_start..][0..def.terms_len];
            if (terms_eql(slice, terms)) {
                return def.svar;
            }
        }
    }
    const svar = try self.alloc_svar(false);
    const start: u32 = @intCast(self.slack_terms.items.len);
    try self.slack_terms.appendSlice(self.gpa, terms);
    const def_idx: u32 = @intCast(self.slack_defs.items.len);
    self.svars.items[svar].slack_def_idx = def_idx;
    try self.slack_defs.append(self.gpa, .{
        .svar = svar,
        .terms_start = start,
        .terms_len = @intCast(terms.len),
    });
    const gop = try self.slack_buckets.getOrPut(self.gpa, h);
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    try gop.value_ptr.append(self.gpa, def_idx);
    try self.add_slack_row(svar, terms);
    assert(self.svars.items[svar].is_basic);
    return svar;
}

/// Adds basic row `svar = sum(c_k * orig[k])`, expanding any currently basic `orig[k]`
/// into current non-basic columns so the Simplex tableau invariant holds incrementally.
pub fn add_slack_row(self: *Solver, svar: u32, terms: []const LinTerm) Error!void {
    assert(svar < self.svars.items.len);
    assert(!self.svars.items[svar].is_basic);
    self.row_scratch.clearRetainingCapacity();
    var init_val = Rat.zero;
    for (terms) |t| {
        const ov = self.orig_vars.items[t.var_id];
        const c = Rat.from_int(t.coeff);
        const term_val = try Rat.mul(c, self.svars.items[ov].val);
        init_val = try Rat.add(init_val, term_val);
        if (self.svars.items[ov].is_basic) {
            const ridx = self.svars.items[ov].row_idx;
            for (self.rows.items[ridx].terms.items) |rt| {
                try self.row_scratch.append(self.gpa, .{
                    .col = rt.col,
                    .coeff = try Rat.mul(c, rt.coeff),
                });
            }
        } else {
            try self.row_scratch.append(self.gpa, .{ .col = ov, .coeff = c });
        }
    }
    try self.compress_row_scratch();
    const ridx: u32 = @intCast(self.rows.items.len);
    var row: Row = .{ .basic = svar };
    errdefer row.deinit(self.gpa);
    try row.terms.appendSlice(self.gpa, self.row_scratch.items);
    try self.rows.append(self.gpa, row);
    try self.row_in_dirty.append(self.gpa, false);
    try self.dirty_rows.ensureTotalCapacity(self.gpa, self.rows.items.len);
    for (self.rows.items[ridx].terms.items) |rt| {
        try self.col_rows.items[rt.col].append(self.gpa, ridx);
    }
    self.svars.items[svar].is_basic = true;
    self.svars.items[svar].row_idx = ridx;
    self.svars.items[svar].val = init_val;
    self.mark_row_dirty(ridx);
}

pub fn compress_row_scratch(self: *Solver) Error!void {
    const items = self.row_scratch.items;
    assert(items.len < (1 << 24));
    std.mem.sort(RowTerm, items, {}, struct {
        fn lt(_: void, a: RowTerm, b: RowTerm) bool {
            return a.col < b.col;
        }
    }.lt);
    var w: usize = 0;
    for (items) |t| {
        if (t.coeff.num == 0) continue;
        if (w > 0 and items[w - 1].col == t.col) {
            const sum = try Rat.add(items[w - 1].coeff, t.coeff);
            if (sum.num == 0) {
                w -= 1;
            } else {
                items[w - 1].coeff = sum;
            }
        } else {
            items[w] = t;
            w += 1;
        }
    }
    self.row_scratch.items.len = w;
    assert(w <= items.len);
}
