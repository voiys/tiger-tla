//! Pure-Zig, zero-dependency, iterative CDCL(T) SMT solver for `QF_LIA` + Booleans.
//!
//! Architecture:
//! - Boolean SAT core: 2-watched literals with blocker optimization, 1-UIP conflict analysis,
//!   EVSIDS activity heap with phase saving, Luby restarts, activation-literal `push`/`pop`
//!   scoping, and incremental assumption solving.
//! - Theory solver (`QF_LIA`): exact `i128` rational arithmetic (`Rat`) in a Dutertre-de Moura
//!   Simplex tableau with Bland's rule, GCD atom normalization, eager same-variable bound
//!   propagation, fixed-mod-1 Diophantine parity cuts, and bounded iterative integer
//!   branch-and-bound with exact conflict-clause extraction.
//!
//! Soundness invariant: any `i128` overflow or step/branch budget exhaustion returns `.unknown`
//! (never falsely `.unsat`). Every `.sat` model is verified against all clauses and active
//! linear integer atoms before returning. Zero runtime recursion and zero host/I/O imports
//! (100% wasm32-freestanding compatible).

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const mem_util = @import("mem_util.zig");
const smt_atoms = @import("smt_atoms.zig");
const smt_cdcl = @import("smt_cdcl.zig");
const smt_clauses = @import("smt_clauses.zig");
const smt_int = @import("smt_int.zig");
const smt_prop = @import("smt_prop.zig");
const smt_rat = @import("smt_rat.zig");
const smt_simplex = @import("smt_simplex.zig");
const smt_types = @import("smt_types.zig");

pub const BoolVar = smt_types.BoolVar;
pub const Lit = smt_types.Lit;
pub const ArithVar = smt_types.ArithVar;
pub const lit_true = smt_types.lit_true;
pub const lit_false = smt_types.lit_false;
pub const no_clause = smt_types.no_clause;
pub const SolveStatus = smt_types.SolveStatus;
pub const UnknownReason = smt_types.UnknownReason;
pub const ArithError = smt_types.ArithError;
pub const Error = smt_types.Error;
pub const LinTerm = smt_types.LinTerm;
pub const FiniteSet = smt_types.FiniteSet;
pub const Budget = smt_types.Budget;
pub const pos = smt_types.pos;
pub const neg = smt_types.neg;
pub const var_of = smt_types.var_of;
pub const is_neg = smt_types.is_neg;
pub const checked_add = smt_rat.checked_add;
pub const checked_sub = smt_rat.checked_sub;
pub const checked_mul = smt_rat.checked_mul;
pub const checked_neg = smt_rat.checked_neg;
pub const abs_i128 = smt_rat.abs_i128;
pub const gcd_u128 = smt_rat.gcd_u128;
pub const Rat = smt_rat.Rat;

const invalid_u32 = smt_types.invalid_u32;
const Tri = smt_types.Tri;
const Clause = smt_types.Clause;
const Watch = smt_types.Watch;
const BoundUndo = smt_types.BoundUndo;
const RowTerm = smt_types.RowTerm;
const Row = smt_types.Row;
const SVar = smt_types.SVar;
const AtomInfo = smt_types.AtomInfo;
const AtomRef = smt_types.AtomRef;
const AtomKey = smt_types.AtomKey;
const SlackDef = smt_types.SlackDef;
const BbFrame = smt_types.BbFrame;
pub const IntBounds = smt_types.IntBounds;

// ==================================================================== Solver

pub const Solver = struct {
    gpa: Allocator,
    budget: Budget = .{},
    overflowed: bool = false,
    last_unknown: UnknownReason = .none,
    unsat_level0: bool = false,

    // SAT core state
    vals: std.ArrayList(Tri) = .empty,
    levels: std.ArrayList(u32) = .empty,
    reasons: std.ArrayList(u32) = .empty,
    saved_phase: std.ArrayList(bool) = .empty,
    activity: std.ArrayList(f64) = .empty,
    var_inc: f64 = 1.0,
    heap: std.ArrayList(BoolVar) = .empty,
    heap_pos: std.ArrayList(u32) = .empty,

    clause_lits: std.ArrayList(Lit) = .empty,
    clauses: std.ArrayList(Clause) = .empty,
    watches: std.ArrayList(std.ArrayList(Watch)) = .empty,
    trail: std.ArrayList(Lit) = .empty,
    trail_lim: std.ArrayList(u32) = .empty,
    qhead: u32 = 0,

    // Analysis scratch
    seen: std.ArrayList(bool) = .empty,
    to_clear: std.ArrayList(BoolVar) = .empty,
    min_stack: std.ArrayList(BoolVar) = .empty,
    level_marks: std.ArrayList(u32) = .empty,
    level_mark_gen: u32 = 0,
    learnt_buf: std.ArrayList(Lit) = .empty,
    confl_buf: std.ArrayList(Lit) = .empty,
    clause_scratch: std.ArrayList(Lit) = .empty,
    reduce_scratch: std.ArrayList(u32) = .empty,
    num_learnts: u32 = 0,
    reduce_count: u32 = 0,
    next_reduce_conflicts: u32 = 2000,
    total_conflicts: u32 = 0,

    // Global-scope Tseitin hash-consing caches
    tseitin_and2: std.AutoHashMapUnmanaged(smt_types.TseitinBinKey, Lit) = .empty,
    tseitin_iff: std.AutoHashMapUnmanaged(smt_types.TseitinBinKey, Lit) = .empty,
    tseitin_ite: std.AutoHashMapUnmanaged(smt_types.TseitinIteKey, Lit) = .empty,
    tseitin_nary_lits: std.ArrayList(Lit) = .empty,
    tseitin_nary_defs: std.ArrayList(smt_types.TseitinNaryDef) = .empty,
    tseitin_nary_buckets: std.AutoHashMapUnmanaged(u64, std.ArrayList(u32)) = .empty,
    tseitin_scratch: std.ArrayList(Lit) = .empty,

    // Incremental activation scopes
    scope_acts: std.ArrayList(Lit) = .empty,
    eff_assumps: std.ArrayList(Lit) = .empty,

    // Theory / Simplex state
    orig_vars: std.ArrayList(u32) = .empty,
    svars: std.ArrayList(SVar) = .empty,
    rows: std.ArrayList(Row) = .empty,
    col_rows: std.ArrayList(std.ArrayList(u32)) = .empty,
    dirty_rows: std.ArrayList(u32) = .empty,
    row_in_dirty: std.ArrayList(bool) = .empty,
    bound_trail: std.ArrayList(BoundUndo) = .empty,
    atom_of_bvar: std.ArrayList(?AtomInfo) = .empty,
    atoms_of_svar: std.ArrayList(std.ArrayList(AtomRef)) = .empty,
    atom_map: std.AutoHashMapUnmanaged(AtomKey, BoolVar) = .empty,
    theory_dirty: bool = false,
    theory_bounds_since_check: u32 = 0,
    nonbasic_dirty: bool = false,

    // Slack deduplication & model verification definitions
    slack_terms: std.ArrayList(LinTerm) = .empty,
    slack_defs: std.ArrayList(SlackDef) = .empty,
    slack_buckets: std.AutoHashMapUnmanaged(u64, std.ArrayList(u32)) = .empty,

    // Scratch buffers for row ops & linear canonicalization
    term_scratch: std.ArrayList(LinTerm) = .empty,
    row_scratch: std.ArrayList(RowTerm) = .empty,
    affected_scratch: std.ArrayList(u32) = .empty,
    level0_bounds_cache: std.ArrayList(IntBounds) = .empty,
    level0_bounds_trail_len: usize = std.math.maxInt(usize),
    level0_bounds_slacks: usize = std.math.maxInt(usize),
    bb_stack: std.ArrayList(BbFrame) = .empty,
    bb_reasons: std.ArrayList(Lit) = .empty,
    pivots_used: u32 = 0,

    // Finite-domain set / indicator storage
    set_lits: std.ArrayList(Lit) = .empty,
    indicator_cache: std.AutoHashMapUnmanaged(Lit, ArithVar) = .empty,

    // Saved concrete model from last `.sat`
    has_model: bool = false,
    saved_bools: std.ArrayList(bool) = .empty,
    saved_ints: std.ArrayList(i128) = .empty,

    pub fn init(gpa: Allocator) Error!Solver {
        var s: Solver = .{ .gpa = gpa };
        errdefer s.deinit();
        // Reserve bool variable 0 pinned permanently to TRUE at level 0.
        const v0 = try s.alloc_bool_var(null);
        assert(v0 == 0);
        s.vals.items[0] = .t;
        s.levels.items[0] = 0;
        s.reasons.items[0] = no_clause;
        try s.trail.append(gpa, lit_true);
        s.qhead = 1;
        assert(s.vals.items.len == 1);
        return s;
    }

    pub fn deinit(self: *Solver) void {
        assert(self.vals.items.len == self.levels.items.len);
        assert(self.svars.items.len == self.col_rows.items.len);
        const gpa = self.gpa;
        for (self.watches.items) |*w| w.deinit(gpa);
        for (self.rows.items) |*r| r.deinit(gpa);
        for (self.col_rows.items) |*c| c.deinit(gpa);
        for (self.atoms_of_svar.items) |*a| a.deinit(gpa);
        var bit = self.slack_buckets.valueIterator();
        while (bit.next()) |list| list.deinit(gpa);
        var tit = self.tseitin_nary_buckets.valueIterator();
        while (tit.next()) |list| list.deinit(gpa);
        mem_util.deinit_fields(self, gpa);
    }

    // ---------------------------------------------------------------- variables & heap

    pub fn alloc_bool_var(self: *Solver, atom: ?AtomInfo) Error!BoolVar {
        assert(self.vals.items.len == self.atom_of_bvar.items.len);
        const v: BoolVar = @intCast(self.vals.items.len);
        assert(v < (1 << 30));
        const gpa = self.gpa;
        try self.vals.append(gpa, .undef);
        try self.levels.append(gpa, 0);
        try self.reasons.append(gpa, no_clause);
        try self.saved_phase.append(gpa, false);
        try self.activity.append(gpa, 0.0);
        try self.heap_pos.append(gpa, invalid_u32);
        try self.seen.append(gpa, false);
        try self.atom_of_bvar.append(gpa, atom);
        try self.watches.append(gpa, .empty);
        try self.watches.append(gpa, .empty);
        if (v > 0) try self.heap_insert(v);
        assert(self.watches.items.len == self.vals.items.len * 2);
        return v;
    }

    pub fn new_bool(self: *Solver) Error!Lit {
        assert(self.vals.items.len >= 1);
        const v = try self.alloc_bool_var(null);
        assert(v > 0);
        return pos(v);
    }

    pub fn new_int(self: *Solver) Error!ArithVar {
        assert(self.svars.items.len == self.col_rows.items.len);
        const svar = try self.alloc_svar(true);
        const idx: ArithVar = @intCast(self.orig_vars.items.len);
        self.svars.items[svar].slack_def_idx = idx;
        try self.orig_vars.append(self.gpa, svar);
        assert(self.orig_vars.items[idx] == svar);
        return idx;
    }

    pub fn alloc_svar(self: *Solver, is_orig: bool) Error!u32 {
        assert(self.svars.items.len == self.atoms_of_svar.items.len);
        const id: u32 = @intCast(self.svars.items.len);
        try self.svars.append(self.gpa, .{ .is_orig = is_orig, .is_basic = false });
        try self.col_rows.append(self.gpa, .empty);
        try self.atoms_of_svar.append(self.gpa, .empty);
        assert(self.svars.items.len == self.col_rows.items.len);
        return id;
    }

    // ---- from smt_clauses.zig
    pub const heap_less = smt_clauses.heap_less;
    pub const heap_sift_up = smt_clauses.heap_sift_up;
    pub const heap_sift_down = smt_clauses.heap_sift_down;
    pub const heap_insert = smt_clauses.heap_insert;
    pub const heap_pop = smt_clauses.heap_pop;
    pub const bump_var_activity = smt_clauses.bump_var_activity;
    pub const push = smt_clauses.push;
    pub const pop = smt_clauses.pop;
    pub const assert_lit = smt_clauses.assert_lit;
    pub const add_clause = smt_clauses.add_clause;
    pub const add_clause_raw = smt_clauses.add_clause_raw;
    pub const add_input_clause = smt_clauses.add_input_clause;
    pub const store_clause = smt_clauses.store_clause;
    pub const attach_clause = smt_clauses.attach_clause;
    pub const mk_and = smt_clauses.mk_and;
    pub const mk_or = smt_clauses.mk_or;
    pub const mk_imp = smt_clauses.mk_imp;
    pub const mk_iff = smt_clauses.mk_iff;
    pub const mk_ite_bool = smt_clauses.mk_ite_bool;
    // ---- from smt_atoms.zig
    pub const mk_le_zero = smt_atoms.mk_le_zero;
    pub const mk_le_zero_core = smt_atoms.mk_le_zero_core;
    pub const mk_le = smt_atoms.mk_le;
    pub const mk_lt = smt_atoms.mk_lt;
    pub const mk_ge = smt_atoms.mk_ge;
    pub const mk_gt = smt_atoms.mk_gt;
    pub const mk_eq = smt_atoms.mk_eq;
    pub const mk_ne = smt_atoms.mk_ne;
    pub const mk_bool_indicator = smt_atoms.mk_bool_indicator;
    pub const finite_set_const = smt_atoms.finite_set_const;
    pub const finite_set_card_var = smt_atoms.finite_set_card_var;
    pub const canonicalize_terms = smt_atoms.canonicalize_terms;
    pub const intern_upper_atom = smt_atoms.intern_upper_atom;
    pub const intern_slack = smt_atoms.intern_slack;
    pub const add_slack_row = smt_atoms.add_slack_row;
    pub const compress_row_scratch = smt_atoms.compress_row_scratch;
    // ---- from smt_prop.zig
    pub const lit_val = smt_prop.lit_val;
    pub const cur_level = smt_prop.cur_level;
    pub const new_decision_level = smt_prop.new_decision_level;
    pub const enqueue_checked = smt_prop.enqueue_checked;
    pub const cancel_until = smt_prop.cancel_until;
    pub const undo_bounds = smt_prop.undo_bounds;
    pub const undo_bounds_to = smt_prop.undo_bounds_to;
    pub const propagate = smt_prop.propagate;
    pub const propagate_lit_theory = smt_prop.propagate_lit_theory;
    pub const propagate_same_var_atoms = smt_prop.propagate_same_var_atoms;
    pub const record_pair_conflict = smt_prop.record_pair_conflict;
    pub const propagate_lit_watches = smt_prop.propagate_lit_watches;
    pub const relink_watch = smt_prop.relink_watch;
    // ---- from smt_simplex.zig
    pub const mark_row_dirty = smt_simplex.mark_row_dirty;
    pub const assert_svar_bound = smt_simplex.assert_svar_bound;
    pub const record_bound_conflict = smt_simplex.record_bound_conflict;
    pub const update_nonbasic = smt_simplex.update_nonbasic;
    pub const repair_nonbasic_bounds = smt_simplex.repair_nonbasic_bounds;
    pub const check_rational = smt_simplex.check_rational;
    pub const pick_violated_basic = smt_simplex.pick_violated_basic;
    pub const pick_entering_col = smt_simplex.pick_entering_col;
    pub const explain_row_conflict = smt_simplex.explain_row_conflict;
    pub const pivot = smt_simplex.pivot;
    pub const substitute_col_out = smt_simplex.substitute_col_out;
    pub const lin_expr_level0_bounds = smt_simplex.lin_expr_level0_bounds;
    // ---- from smt_int.zig
    pub const check_fixed_mod1 = smt_int.check_fixed_mod1;
    pub const pick_fractional_orig = smt_int.pick_fractional_orig;
    pub const patch_int_vars = smt_int.patch_int_vars;
    pub const try_patch_col = smt_int.try_patch_col;
    pub const delta_keeps_bounds = smt_int.delta_keeps_bounds;
    pub const apply_col_delta = smt_int.apply_col_delta;
    pub const align_nonbasics_for_gmi = smt_int.align_nonbasics_for_gmi;
    pub const find_unaligned_col = smt_int.find_unaligned_col;
    pub const try_gomory_cut = smt_int.try_gomory_cut;
    pub const build_gmi_row_cut = smt_int.build_gmi_row_cut;
    pub const scale_gmi_terms = smt_int.scale_gmi_terms;
    pub const append_svar_to_orig = smt_int.append_svar_to_orig;
    pub const emit_gmi_cut_clause = smt_int.emit_gmi_cut_clause;
    pub const has_unbounded_frac_orig = smt_int.has_unbounded_frac_orig;
    pub const check_integer = smt_int.check_integer;
    pub const run_bb_loop = smt_int.run_bb_loop;
    pub const step_bb_node = smt_int.step_bb_node;
    // ---- from smt_cdcl.zig
    pub const analyze_conflict = smt_cdcl.analyze_conflict;
    pub const analyze_add_lit = smt_cdcl.analyze_add_lit;
    pub const resolve_reason = smt_cdcl.resolve_reason;
    pub const finish_learnt = smt_cdcl.finish_learnt;
    pub const move_max_level_second = smt_cdcl.move_max_level_second;
    pub const compute_lbd = smt_cdcl.compute_lbd;
    pub const solve = smt_cdcl.solve;
    pub const cdcl_loop = smt_cdcl.cdcl_loop;
    pub const handle_conflict = smt_cdcl.handle_conflict;
    pub const decide_next_assumption = smt_cdcl.decide_next_assumption;
    pub const pick_and_decide_var = smt_cdcl.pick_and_decide_var;
    pub const save_and_verify_model = smt_cdcl.save_and_verify_model;
    pub const eval_slack_int = smt_cdcl.eval_slack_int;
    pub const verify_saved_model = smt_cdcl.verify_saved_model;
    pub const saved_lit_val = smt_cdcl.saved_lit_val;
    pub const model_bool = smt_cdcl.model_bool;
    pub const model_int = smt_cdcl.model_int;
};

// ==================================================================== unit tests

const testing = std.testing;

test "smt: Rat exact arithmetic and overflow detection" {
    const half = try Rat.make(2, 4);
    try testing.expectEqual(@as(i128, 1), half.num);
    try testing.expectEqual(@as(i128, 2), half.den);
    const third = try Rat.make(-1, -3);
    const sum = try Rat.add(half, third);
    try testing.expectEqual(@as(i128, 5), sum.num);
    try testing.expectEqual(@as(i128, 6), sum.den);
    const neg_half = try Rat.make(-3, 2);
    try testing.expectEqual(@as(i128, -2), neg_half.floor_int());
    try testing.expectEqual(@as(i128, -1), try neg_half.ceil_int());
    try testing.expectError(error.ArithmeticOverflow, checked_neg(std.math.minInt(i128)));
    try testing.expectError(error.ArithmeticOverflow, checked_mul(std.math.maxInt(i128), 2));
}

test "smt: pure SAT 1-UIP, pigeonhole PHP-3 UNSAT, push/pop and assumptions" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    // PHP(4 pigeons, 3 holes) is UNSAT.
    var p: [4][3]Lit = undefined;
    for (0..4) |i| {
        for (0..3) |j| p[i][j] = try s.new_bool();
    }
    try s.push();
    for (0..4) |i| try s.add_clause(&.{ p[i][0], p[i][1], p[i][2] });
    for (0..3) |j| {
        for (0..4) |a| {
            for (a + 1..4) |b| {
                try s.add_clause(&.{ neg(p[a][j]), neg(p[b][j]) });
            }
        }
    }
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{}));
    try s.pop();

    // After popping the 4-pigeon constraint, 3 pigeons in 3 holes is SAT!
    for (0..3) |i| try s.add_clause(&.{ p[i][0], p[i][1], p[i][2] });
    for (0..3) |j| {
        for (0..3) |a| {
            for (a + 1..3) |b| {
                try s.add_clause(&.{ neg(p[a][j]), neg(p[b][j]) });
            }
        }
    }
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{p[0][2]}));
    try testing.expect(s.model_bool(p[0][2]));
    try testing.expect(!s.model_bool(p[1][2]));
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ p[0][0], p[1][0] }));
}

test "smt: QF_LIA huge 1..10^9 domain SAT and UNSAT" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    const x = try s.new_int();
    const y = try s.new_int();
    const bil: i128 = 1_000_000_000;
    try s.assert_lit(try s.mk_ge(&.{.{ .var_id = x, .coeff = 1 }}, 0, &.{}, 1));
    try s.assert_lit(try s.mk_le(&.{.{ .var_id = x, .coeff = 1 }}, 0, &.{}, bil));
    try s.assert_lit(try s.mk_ge(&.{.{ .var_id = y, .coeff = 1 }}, 0, &.{}, 1));
    try s.assert_lit(try s.mk_le(&.{.{ .var_id = y, .coeff = 1 }}, 0, &.{}, bil));

    const sum_eq = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = y, .coeff = 1 } },
        0,
        &.{},
        1_500_000_000,
    );
    const diff_eq = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = y, .coeff = -1 } },
        0,
        &.{},
        500_000_000,
    );
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{ sum_eq, diff_eq }));
    try testing.expectEqual(@as(i128, 1_000_000_000), s.model_int(x));
    try testing.expectEqual(@as(i128, 500_000_000), s.model_int(y));

    const impossible = try s.mk_gt(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = y, .coeff = 1 } },
        0,
        &.{},
        2 * bil,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{impossible}));
}

test "smt: QF_LIA integer-only UNSAT (2*x = 1, parity, B&B) and incremental slacks" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    const x = try s.new_int();
    const y = try s.new_int();
    const z = try s.new_int();

    // Single-variable GCD catches 2*x = 1 directly.
    const two_x_1 = try s.mk_eq(&.{.{ .var_id = x, .coeff = 2 }}, 0, &.{}, 1);
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{two_x_1}));

    // Coupled integer-only UNSAT: x + y = 1 /\ x - y = 0 (each eq has gcd = 1!).
    const sum1 = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = y, .coeff = 1 } },
        0,
        &.{},
        1,
    );
    const eqxy = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = y, .coeff = -1 } },
        0,
        &.{},
        0,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ sum1, eqxy }));

    // Unbounded parity contradiction: x - 2*y = 0 /\ x - 2*z = 1.
    const even = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = y, .coeff = -2 } },
        0,
        &.{},
        0,
    );
    const odd = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = z, .coeff = -2 } },
        0,
        &.{},
        1,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ even, odd }));

    // Incremental addition of a new variable & slack AFTER previous pivots still solves SAT!
    const w = try s.new_int();
    const sum_ok = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = w, .coeff = 1 } },
        0,
        &.{},
        10,
    );
    const w_ge = try s.mk_ge(&.{.{ .var_id = w, .coeff = 1 }}, 0, &.{}, 7);
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{ even, sum_ok, w_ge }));
    try testing.expectEqual(s.model_int(x), 2 * s.model_int(y));
    try testing.expectEqual(@as(i128, 10), s.model_int(x) + s.model_int(w));
    try testing.expect(s.model_int(w) >= 7);
}

test "smt: disjunctive LIA, B&B split, and budget/overflow soundness returns unknown" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    const x = try s.new_int();
    const y = try s.new_int();
    // (x <= 5 \/ x >= 10) /\ 6 <= x <= 9 is UNSAT.
    const le5 = try s.mk_le(&.{.{ .var_id = x, .coeff = 1 }}, 0, &.{}, 5);
    const ge10 = try s.mk_ge(&.{.{ .var_id = x, .coeff = 1 }}, 0, &.{}, 10);
    const ge6 = try s.mk_ge(&.{.{ .var_id = x, .coeff = 1 }}, 0, &.{}, 6);
    const le9 = try s.mk_le(&.{.{ .var_id = x, .coeff = 1 }}, 0, &.{}, 9);
    const disj = try s.mk_or(&.{ le5, ge10 });
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ disj, ge6, le9 }));

    // Non-GCD fractional diamond: 2x + 3y = 2 /\ x = y -> 5x = 2 (UNSAT over Z).
    const c1 = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 2 }, .{ .var_id = y, .coeff = 3 } },
        0,
        &.{},
        2,
    );
    const c2 = try s.mk_eq(
        &.{ .{ .var_id = x, .coeff = 1 }, .{ .var_id = y, .coeff = -1 } },
        0,
        &.{},
        0,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ c1, c2 }));

    // Zero pivot budget must return .unknown, NEVER falsely .unsat!
    var s2 = try Solver.init(gpa);
    defer s2.deinit();
    s2.budget.max_pivots = 0;
    const a = try s2.new_int();
    const b = try s2.new_int();
    const eq1 = try s2.mk_eq(
        &.{ .{ .var_id = a, .coeff = 1 }, .{ .var_id = b, .coeff = 1 } },
        0,
        &.{},
        5,
    );
    const eq2 = try s2.mk_eq(
        &.{ .{ .var_id = a, .coeff = 1 }, .{ .var_id = b, .coeff = 1 } },
        0,
        &.{},
        6,
    );
    const st = try s2.solve(&.{ eq1, eq2 });
    try testing.expect(st == .unsat or st == .unknown); // same slack caught at bound check!

    // With different slacks, 0 pivots cannot prove UNSAT and MUST return .unknown.
    var s3 = try Solver.init(gpa);
    defer s3.deinit();
    s3.budget.max_pivots = 0;
    const u = try s3.new_int();
    const v = try s3.new_int();
    const u_ge = try s3.mk_ge(&.{.{ .var_id = u, .coeff = 1 }}, 0, &.{}, 5);
    const v_ge = try s3.mk_ge(&.{.{ .var_id = v, .coeff = 1 }}, 0, &.{}, 5);
    const sum_le = try s3.mk_le(
        &.{ .{ .var_id = u, .coeff = 1 }, .{ .var_id = v, .coeff = 1 } },
        0,
        &.{},
        8,
    );
    try testing.expectEqual(SolveStatus.unknown, try s3.solve(&.{ u_ge, v_ge, sum_le }));

    // Sticky overflow MUST return .unknown, NEVER .unsat.
    s3.overflowed = true;
    try testing.expectEqual(SolveStatus.unknown, try s3.solve(&.{}));
}

test "smt: incremental unrolled transition chain reuses clauses across k = 0..12" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    // x_0 = 0, step: x_{k+1} = x_k + d_k with d_k \in 1..3; reach x_k >= 25!
    var xs: [13]ArithVar = undefined;
    xs[0] = try s.new_int();
    try s.assert_lit(try s.mk_eq(&.{.{ .var_id = xs[0], .coeff = 1 }}, 0, &.{}, 0));
    var found_k: ?usize = null;
    for (0..13) |k| {
        if (k > 0) {
            xs[k] = try s.new_int();
            const d = try s.new_int();
            try s.assert_lit(try s.mk_ge(&.{.{ .var_id = d, .coeff = 1 }}, 0, &.{}, 1));
            try s.assert_lit(try s.mk_le(&.{.{ .var_id = d, .coeff = 1 }}, 0, &.{}, 3));
            try s.assert_lit(try s.mk_eq(
                &.{.{ .var_id = xs[k], .coeff = 1 }},
                0,
                &.{ .{ .var_id = xs[k - 1], .coeff = 1 }, .{ .var_id = d, .coeff = 1 } },
                0,
            ));
        }
        const goal = try s.mk_ge(&.{.{ .var_id = xs[k], .coeff = 1 }}, 0, &.{}, 25);
        const st = try s.solve(&.{goal});
        if (st == .sat) {
            found_k = k;
            try testing.expect(s.model_int(xs[k]) >= 25);
            break;
        }
        try testing.expectEqual(SolveStatus.unsat, st);
        try s.assert_lit(neg(goal));
    }
    // ceil(25 / 3) = 9 steps!
    try testing.expectEqual(@as(?usize, 9), found_k);
}

test "smt: GMI cut solves unbounded modulo-difference UNSAT without B&B divergence" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();
    // Unbounded x, q1, q2 with x + 1 = 5*q1 + r1, x + 1 = 5*q2 + r2,
    // 0 <= r1 <= 4, 0 <= r2 <= 4, r1 >= r2 + 1 => r1 - r2 in 1..4 != 0 (mod 5) => UNSAT!
    const x = try s.new_int();
    const q1 = try s.new_int();
    const r1 = try s.new_int();
    const q2 = try s.new_int();
    const r2 = try s.new_int();
    try s.assert_lit(try s.mk_ge(&.{.{ .var_id = r1, .coeff = 1 }}, 0, &.{}, 0));
    try s.assert_lit(try s.mk_le(&.{.{ .var_id = r1, .coeff = 1 }}, 0, &.{}, 4));
    try s.assert_lit(try s.mk_ge(&.{.{ .var_id = r2, .coeff = 1 }}, 0, &.{}, 0));
    try s.assert_lit(try s.mk_le(&.{.{ .var_id = r2, .coeff = 1 }}, 0, &.{}, 4));
    try s.assert_lit(try s.mk_eq(
        &.{.{ .var_id = x, .coeff = 1 }},
        1,
        &.{ .{ .var_id = q1, .coeff = 5 }, .{ .var_id = r1, .coeff = 1 } },
        0,
    ));
    try s.assert_lit(try s.mk_eq(
        &.{.{ .var_id = x, .coeff = 1 }},
        1,
        &.{ .{ .var_id = q2, .coeff = 5 }, .{ .var_id = r2, .coeff = 1 } },
        0,
    ));
    const diff = try s.mk_ge(
        &.{.{ .var_id = r1, .coeff = 1 }},
        0,
        &.{.{ .var_id = r2, .coeff = 1 }},
        1,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{diff}));
    // And without `r1 >= r2 + 1`, it MUST still be SAT incrementally (cut preserved soundness!).
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{}));
    try testing.expectEqual(s.model_int(r1), s.model_int(r2));
}

test "smt: FiniteSet const cardinality and scoped vs global bool indicators" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    const bits = [_]Lit{ lit_true, lit_false, lit_true, lit_true };
    const set = try s.finite_set_const(&bits);
    const card = try s.finite_set_card_var(set);
    const ne3 = try s.mk_ne(&.{.{ .var_id = card, .coeff = 1 }}, 0, &.{}, 3);
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ne3}));
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{}));
    try testing.expectEqual(@as(i128, 3), s.model_int(card));

    // Scoped indicator push/pop must not corrupt subsequent solves.
    const flag = try s.new_bool();
    try s.push();
    const ind_scoped = try s.mk_bool_indicator(flag);
    try s.assert_lit(flag);
    try testing.expectEqual(
        SolveStatus.unsat,
        try s.solve(&.{try s.mk_eq(&.{.{ .var_id = ind_scoped, .coeff = 1 }}, 0, &.{}, 0)}),
    );
    try s.pop();
    const ind_global = try s.mk_bool_indicator(flag);
    try testing.expectEqual(
        SolveStatus.sat,
        try s.solve(&.{
            neg(flag),
            try s.mk_eq(&.{.{ .var_id = ind_global, .coeff = 1 }}, 0, &.{}, 0),
        }),
    );
    try testing.expectEqual(@as(i128, 0), s.model_int(ind_global));
}
