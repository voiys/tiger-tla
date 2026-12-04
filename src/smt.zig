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

pub const BoolVar = u32;
pub const Lit = u32;
pub const ArithVar = u32;

pub const lit_true: Lit = 0;
pub const lit_false: Lit = 1;
pub const no_clause: u32 = std.math.maxInt(u32);
const binary_reason_bit: u32 = 1 << 31;
const invalid_u32: u32 = std.math.maxInt(u32);

pub const SolveStatus = enum(u8) { sat, unsat, unknown };
pub const UnknownReason = enum(u8) {
    none,
    overflow,
    conflicts,
    pivots,
    bb_nodes,
    bb_depth,
    verify_failed,
};
pub const ArithError = error{ArithmeticOverflow};
pub const Error = error{ OutOfMemory, ArithmeticOverflow };

pub const LinTerm = struct {
    var_id: ArithVar,
    coeff: i128,
};

/// Flat handle to a fixed-domain integer array `0..len-1 -> Int` owned by `Solver`.
pub const FiniteArray = struct {
    start: u32,
    len: u32,
};

/// Flat handle to a characteristic bitvector set over finite domain `0..len-1` owned by `Solver`.
pub const FiniteSet = struct {
    start: u32,
    len: u32,
};

pub const Budget = struct {
    max_conflicts: u32 = 100_000,
    max_pivots: u32 = 50_000,
    max_bb_nodes: u32 = 2048,
    max_bb_depth: u32 = 48,
    max_gmi_cuts: u32 = 32,
};

comptime {
    assert(lit_true == 0 and lit_false == 1);
    assert(binary_reason_bit == 0x8000_0000);
    assert(no_clause == 0xFFFF_FFFF);
}

pub inline fn pos(v: BoolVar) Lit {
    assert(v < (1 << 30));
    return v << 1;
}

pub inline fn neg(l: Lit) Lit {
    assert(l < (1 << 31));
    return l ^ 1;
}

pub inline fn var_of(l: Lit) BoolVar {
    assert(l < (1 << 31));
    return l >> 1;
}

pub inline fn is_neg(l: Lit) bool {
    assert(l < (1 << 31));
    return (l & 1) != 0;
}

// ==================================================================== checked i128 & Rat

pub fn checked_add(a: i128, b: i128) ArithError!i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    const res = @addWithOverflow(a, b);
    if (res[1] != 0) return error.ArithmeticOverflow;
    assert(res[1] == 0);
    return res[0];
}

pub fn checked_sub(a: i128, b: i128) ArithError!i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    const res = @subWithOverflow(a, b);
    if (res[1] != 0) return error.ArithmeticOverflow;
    assert(res[1] == 0);
    return res[0];
}

pub fn checked_mul(a: i128, b: i128) ArithError!i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    const res = @mulWithOverflow(a, b);
    if (res[1] != 0) return error.ArithmeticOverflow;
    assert(res[1] == 0);
    return res[0];
}

pub fn checked_neg(a: i128) ArithError!i128 {
    comptime assert(std.math.minInt(i128) < 0);
    if (a == std.math.minInt(i128)) return error.ArithmeticOverflow;
    assert(a != std.math.minInt(i128));
    return -a;
}

pub fn abs_i128(a: i128) ArithError!u128 {
    comptime assert(std.math.minInt(i128) < 0);
    if (a == std.math.minInt(i128)) return error.ArithmeticOverflow;
    const out: u128 = if (a < 0) @intCast(-a) else @intCast(a);
    assert(out <= @as(u128, @intCast(std.math.maxInt(i128))));
    return out;
}

pub fn gcd_u128(a_in: u128, b_in: u128) u128 {
    var a = a_in;
    var b = b_in;
    var steps: u32 = 0;
    while (b != 0) : (steps += 1) {
        assert(steps < 256);
        const r = a % b;
        a = b;
        b = r;
    }
    assert(b == 0);
    return a;
}

pub const Rat = struct {
    num: i128,
    den: i128,

    pub const zero: Rat = .{ .num = 0, .den = 1 };
    pub const one: Rat = .{ .num = 1, .den = 1 };

    pub fn from_int(v: i128) Rat {
        const r: Rat = .{ .num = v, .den = 1 };
        assert(r.den == 1);
        assert(r.num == v);
        return r;
    }

    pub fn make(num_in: i128, den_in: i128) ArithError!Rat {
        assert(den_in != 0);
        if (num_in == 0) return zero;
        var num = num_in;
        var den = den_in;
        if (den < 0) {
            num = try checked_neg(num);
            den = try checked_neg(den);
        }
        const g = gcd_u128(try abs_i128(num), @intCast(den));
        assert(g >= 1);
        const gi: i128 = @intCast(g);
        const out: Rat = .{ .num = @divExact(num, gi), .den = @divExact(den, gi) };
        assert(out.den > 0);
        return out;
    }

    pub fn neg(a: Rat) ArithError!Rat {
        assert(a.den > 0);
        const r: Rat = .{ .num = try checked_neg(a.num), .den = a.den };
        assert(r.den == a.den);
        return r;
    }

    pub fn add(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0 and b.den > 0);
        if (a.num == 0) return b;
        if (b.num == 0) return a;
        if (a.den == 1 and b.den == 1) return from_int(try checked_add(a.num, b.num));
        const g: i128 = @intCast(gcd_u128(@intCast(a.den), @intCast(b.den)));
        const ad = @divExact(a.den, g);
        const bd = @divExact(b.den, g);
        const t1 = try checked_mul(a.num, bd);
        const t2 = try checked_mul(b.num, ad);
        const n = try checked_add(t1, t2);
        const d = try checked_mul(ad, b.den);
        assert(d > 0);
        return make(n, d);
    }

    pub fn sub(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0 and b.den > 0);
        if (b.num == 0) return a;
        return add(a, try b.neg());
    }

    pub fn mul(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0 and b.den > 0);
        if (a.num == 0 or b.num == 0) return zero;
        if (a.den == 1 and b.den == 1) return from_int(try checked_mul(a.num, b.num));
        const g1: i128 = @intCast(gcd_u128(try abs_i128(a.num), @intCast(b.den)));
        const g2: i128 = @intCast(gcd_u128(try abs_i128(b.num), @intCast(a.den)));
        const n = try checked_mul(@divExact(a.num, g1), @divExact(b.num, g2));
        const d = try checked_mul(@divExact(a.den, g2), @divExact(b.den, g1));
        assert(d > 0);
        return .{ .num = n, .den = d };
    }

    pub fn div(a: Rat, b: Rat) ArithError!Rat {
        assert(a.den > 0 and b.den > 0);
        assert(b.num != 0);
        var inv_num = b.den;
        var inv_den = b.num;
        if (inv_den < 0) {
            inv_num = try checked_neg(inv_num);
            inv_den = try checked_neg(inv_den);
        }
        return mul(a, .{ .num = inv_num, .den = inv_den });
    }

    pub fn cmp(a: Rat, b: Rat) ArithError!std.math.Order {
        assert(a.den > 0 and b.den > 0);
        if (a.num == b.num and a.den == b.den) return .eq;
        if (a.num <= 0 and b.num > 0) return .lt;
        if (a.num >= 0 and b.num < 0) return .gt;
        if (a.den == b.den) return std.math.order(a.num, b.num);
        const g: i128 = @intCast(gcd_u128(@intCast(a.den), @intCast(b.den)));
        const lhs = try checked_mul(a.num, @divExact(b.den, g));
        const rhs = try checked_mul(b.num, @divExact(a.den, g));
        return std.math.order(lhs, rhs);
    }

    pub fn cmp_int(a: Rat, v: i128) ArithError!std.math.Order {
        assert(a.den > 0);
        if (a.den == 1) return std.math.order(a.num, v);
        const rhs = try checked_mul(v, a.den);
        assert(a.den > 1);
        return std.math.order(a.num, rhs);
    }

    pub inline fn is_int(a: Rat) bool {
        assert(a.den > 0);
        return a.den == 1;
    }

    pub fn floor_int(a: Rat) i128 {
        assert(a.den > 0);
        const f = @divFloor(a.num, a.den);
        assert(a.den == 1 or f * a.den < a.num);
        return f;
    }

    pub fn ceil_int(a: Rat) ArithError!i128 {
        assert(a.den > 0);
        if (a.den == 1) return a.num;
        return checked_add(@divFloor(a.num, a.den), 1);
    }

    pub fn frac(a: Rat) Rat {
        assert(a.den > 0);
        const rem = @mod(a.num, a.den);
        assert(rem >= 0 and rem < a.den);
        return .{ .num = rem, .den = a.den };
    }
};

fn lcm_i128(a: i128, b: i128) ArithError!i128 {
    assert(a > 0 and b > 0);
    const g: i128 = @intCast(gcd_u128(@intCast(a), @intCast(b)));
    assert(g >= 1);
    return checked_mul(@divExact(a, g), b);
}

// ==================================================================== internal types

const Tri = enum(u8) { undef, t, f };

const Clause = struct {
    start: u32,
    len: u32,
    lbd: u16,
    learned: bool,
    active: bool,
};

const Watch = struct {
    clause: u32,
    blocker: Lit,
};

const Bound = struct {
    val: i128,
    reason: Lit,
    is_branch: bool = false,
};

const BoundUndo = struct {
    svar: u32,
    is_upper: bool,
    prev: ?Bound,
    level: u32,
};

const RowTerm = struct {
    col: u32,
    coeff: Rat,
};

const Row = struct {
    basic: u32,
    terms: std.ArrayList(RowTerm) = .empty,

    fn deinit(self: *Row, gpa: Allocator) void {
        assert(self.basic < invalid_u32);
        assert(self.terms.items.len <= self.terms.capacity);
        self.terms.deinit(gpa);
    }
};

const SVar = struct {
    is_orig: bool,
    is_basic: bool,
    row_idx: u32 = invalid_u32,
    slack_def_idx: u32 = invalid_u32,
    val: Rat = Rat.zero,
    lb: ?Bound = null,
    ub: ?Bound = null,
};

const AtomInfo = struct {
    svar: u32,
    bound: i128,
};

const AtomRef = struct {
    bound: i128,
    bvar: BoolVar,
};

const AtomKey = struct {
    svar: u32,
    bound: i128,
};

const SlackDef = struct {
    svar: u32,
    terms_start: u32,
    terms_len: u32,
};

const BbPhase = enum(u8) { try_left, try_right, cleanup };

const BbFrame = struct {
    svar: u32,
    floor_val: i128,
    undo_mark: u32,
    phase: BbPhase,
};

const SimplexStatus = enum(u8) { feasible, unsat, cut, unknown };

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
    learnt_buf: std.ArrayList(Lit) = .empty,
    confl_buf: std.ArrayList(Lit) = .empty,
    clause_scratch: std.ArrayList(Lit) = .empty,

    // Incremental activation scopes
    scope_acts: std.ArrayList(Lit) = .empty,
    eff_assumps: std.ArrayList(Lit) = .empty,

    // Theory / Simplex state
    orig_vars: std.ArrayList(u32) = .empty,
    svars: std.ArrayList(SVar) = .empty,
    rows: std.ArrayList(Row) = .empty,
    col_rows: std.ArrayList(std.ArrayList(u32)) = .empty,
    bound_trail: std.ArrayList(BoundUndo) = .empty,
    atom_of_bvar: std.ArrayList(?AtomInfo) = .empty,
    atoms_of_svar: std.ArrayList(std.ArrayList(AtomRef)) = .empty,
    atom_map: std.AutoHashMapUnmanaged(AtomKey, BoolVar) = .empty,

    // Slack deduplication & model verification definitions
    slack_terms: std.ArrayList(LinTerm) = .empty,
    slack_defs: std.ArrayList(SlackDef) = .empty,
    slack_buckets: std.AutoHashMapUnmanaged(u64, std.ArrayList(u32)) = .empty,

    // Scratch buffers for row ops & linear canonicalization
    term_scratch: std.ArrayList(LinTerm) = .empty,
    row_scratch: std.ArrayList(RowTerm) = .empty,
    bb_stack: std.ArrayList(BbFrame) = .empty,
    bb_reasons: std.ArrayList(Lit) = .empty,
    pivots_used: u32 = 0,

    // Finite-domain array / set / indicator storage
    array_slots: std.ArrayList(ArithVar) = .empty,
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
        self.watches.deinit(gpa);
        for (self.rows.items) |*r| r.deinit(gpa);
        self.rows.deinit(gpa);
        for (self.col_rows.items) |*c| c.deinit(gpa);
        self.col_rows.deinit(gpa);
        for (self.atoms_of_svar.items) |*a| a.deinit(gpa);
        self.atoms_of_svar.deinit(gpa);
        var bit = self.slack_buckets.valueIterator();
        while (bit.next()) |list| list.deinit(gpa);
        self.slack_buckets.deinit(gpa);
        self.atom_map.deinit(gpa);
        self.indicator_cache.deinit(gpa);
        inline for (.{
            &self.vals,         &self.levels,       &self.reasons,     &self.saved_phase,
            &self.activity,     &self.heap,         &self.heap_pos,    &self.clause_lits,
            &self.clauses,      &self.trail,        &self.trail_lim,   &self.seen,
            &self.to_clear,     &self.learnt_buf,   &self.confl_buf,   &self.clause_scratch,
            &self.scope_acts,   &self.eff_assumps,  &self.orig_vars,   &self.svars,
            &self.bound_trail,  &self.atom_of_bvar, &self.slack_terms, &self.slack_defs,
            &self.term_scratch, &self.row_scratch,  &self.bb_stack,    &self.bb_reasons,
            &self.array_slots,  &self.set_lits,     &self.saved_bools, &self.saved_ints,
        }) |list| list.deinit(gpa);
    }

    // ---------------------------------------------------------------- variables & heap

    fn alloc_bool_var(self: *Solver, atom: ?AtomInfo) Error!BoolVar {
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

    fn alloc_svar(self: *Solver, is_orig: bool) Error!u32 {
        assert(self.svars.items.len == self.atoms_of_svar.items.len);
        const id: u32 = @intCast(self.svars.items.len);
        try self.svars.append(self.gpa, .{ .is_orig = is_orig, .is_basic = false });
        try self.col_rows.append(self.gpa, .empty);
        try self.atoms_of_svar.append(self.gpa, .empty);
        assert(self.svars.items.len == self.col_rows.items.len);
        return id;
    }

    fn heap_less(self: *const Solver, a: BoolVar, b: BoolVar) bool {
        assert(a < self.activity.items.len and b < self.activity.items.len);
        const aa = self.activity.items[a];
        const ab = self.activity.items[b];
        if (aa != ab) return aa > ab;
        return a < b;
    }

    fn heap_sift_up(self: *Solver, pos_in: u32) void {
        assert(pos_in < self.heap.items.len);
        var idx = pos_in;
        const v = self.heap.items[idx];
        var guard: u32 = 0;
        while (idx > 0) : (guard += 1) {
            assert(guard < 64);
            const parent = (idx - 1) >> 1;
            const pv = self.heap.items[parent];
            if (!self.heap_less(v, pv)) break;
            self.heap.items[idx] = pv;
            self.heap_pos.items[pv] = idx;
            idx = parent;
        }
        self.heap.items[idx] = v;
        self.heap_pos.items[v] = idx;
    }

    fn heap_sift_down(self: *Solver, pos_in: u32) void {
        assert(pos_in < self.heap.items.len);
        const n: u32 = @intCast(self.heap.items.len);
        var idx = pos_in;
        const v = self.heap.items[idx];
        var guard: u32 = 0;
        while (true) : (guard += 1) {
            assert(guard < 64);
            const left = (idx << 1) + 1;
            if (left >= n) break;
            const right = left + 1;
            const pick_right = right < n and
                self.heap_less(self.heap.items[right], self.heap.items[left]);
            const best = if (pick_right) right else left;
            if (!self.heap_less(self.heap.items[best], v)) break;
            const bv = self.heap.items[best];
            self.heap.items[idx] = bv;
            self.heap_pos.items[bv] = idx;
            idx = best;
        }
        self.heap.items[idx] = v;
        self.heap_pos.items[v] = idx;
    }

    fn heap_insert(self: *Solver, v: BoolVar) Error!void {
        assert(v < self.heap_pos.items.len);
        if (self.heap_pos.items[v] != invalid_u32) return;
        const idx: u32 = @intCast(self.heap.items.len);
        try self.heap.append(self.gpa, v);
        self.heap_pos.items[v] = idx;
        self.heap_sift_up(idx);
        assert(self.heap_pos.items[v] < self.heap.items.len);
    }

    fn heap_pop(self: *Solver) ?BoolVar {
        assert(self.heap.items.len <= self.vals.items.len);
        if (self.heap.items.len == 0) return null;
        const top = self.heap.items[0];
        self.heap_pos.items[top] = invalid_u32;
        const last = self.heap.pop().?;
        if (self.heap.items.len > 0) {
            self.heap.items[0] = last;
            self.heap_pos.items[last] = 0;
            self.heap_sift_down(0);
        }
        assert(self.heap_pos.items[top] == invalid_u32);
        return top;
    }

    fn bump_var_activity(self: *Solver, v: BoolVar) void {
        assert(v < self.activity.items.len);
        if (v == 0) return;
        self.activity.items[v] += self.var_inc;
        if (self.activity.items[v] > 1e100) {
            for (self.activity.items) |*a| a.* *= 1e-100;
            self.var_inc *= 1e-100;
        }
        const hp = self.heap_pos.items[v];
        if (hp != invalid_u32) self.heap_sift_up(hp);
        assert(self.var_inc > 0.0);
    }

    // ---------------------------------------------------------------- clauses & Tseitin

    pub fn push(self: *Solver) Error!void {
        assert(self.trail_lim.items.len == 0);
        const act = try self.new_bool();
        try self.scope_acts.append(self.gpa, act);
        assert(self.scope_acts.items.len >= 1);
    }

    pub fn pop(self: *Solver) Error!void {
        assert(self.scope_acts.items.len > 0);
        assert(self.trail_lim.items.len == 0);
        const act = self.scope_acts.pop().?;
        try self.add_clause_raw(&.{neg(act)}, false, 0);
    }

    pub fn assert_lit(self: *Solver, lit: Lit) Error!void {
        assert(var_of(lit) < self.vals.items.len);
        assert(self.trail_lim.items.len == 0);
        return self.add_clause(&.{lit});
    }

    pub fn add_clause(self: *Solver, lits: []const Lit) Error!void {
        assert(self.trail_lim.items.len == 0);
        assert(lits.len < (1 << 24));
        if (self.scope_acts.items.len == 0) {
            return self.add_clause_raw(lits, false, 0);
        }
        self.clause_scratch.clearRetainingCapacity();
        try self.clause_scratch.ensureTotalCapacity(self.gpa, lits.len + 1);
        self.clause_scratch.appendSliceAssumeCapacity(lits);
        const act = self.scope_acts.items[self.scope_acts.items.len - 1];
        self.clause_scratch.appendAssumeCapacity(neg(act));
        return self.add_clause_raw(self.clause_scratch.items, false, 0);
    }

    fn add_clause_raw(self: *Solver, lits: []const Lit, learned: bool, lbd: u16) Error!void {
        assert(learned or self.trail_lim.items.len == 0);
        assert(lits.len < (1 << 24));
        if (self.unsat_level0 and !learned) return;
        if (!learned) {
            return self.add_input_clause(lits);
        }
        assert(lits.len >= 2);
        const cid = try self.store_clause(lits, true, lbd);
        try self.attach_clause(cid);
    }

    fn add_input_clause(self: *Solver, raw: []const Lit) Error!void {
        assert(self.trail_lim.items.len == 0);
        var buf: std.ArrayList(Lit) = .empty;
        defer buf.deinit(self.gpa);
        try buf.ensureTotalCapacity(self.gpa, raw.len);
        for (raw) |l| {
            assert(var_of(l) < self.vals.items.len);
            const v = self.lit_val(l);
            if (v == .t) return;
            if (v == .f) continue;
            buf.appendAssumeCapacity(l);
        }
        std.mem.sort(Lit, buf.items, {}, std.sort.asc(Lit));
        var w: usize = 0;
        for (buf.items) |l| {
            if (w > 0 and buf.items[w - 1] == l) continue;
            if (w > 0 and buf.items[w - 1] == neg(l)) return;
            buf.items[w] = l;
            w += 1;
        }
        buf.items.len = w;
        if (w == 0) {
            self.unsat_level0 = true;
            return;
        }
        if (w == 1) {
            if (!try self.enqueue_checked(buf.items[0], no_clause)) {
                self.unsat_level0 = true;
            }
            return;
        }
        const cid = try self.store_clause(buf.items, false, 0);
        try self.attach_clause(cid);
    }

    fn store_clause(self: *Solver, lits: []const Lit, learned: bool, lbd: u16) Error!u32 {
        assert(lits.len >= 2);
        assert(self.clauses.items.len < no_clause);
        const start: u32 = @intCast(self.clause_lits.items.len);
        try self.clause_lits.appendSlice(self.gpa, lits);
        const cid: u32 = @intCast(self.clauses.items.len);
        try self.clauses.append(self.gpa, .{
            .start = start,
            .len = @intCast(lits.len),
            .lbd = lbd,
            .learned = learned,
            .active = true,
        });
        return cid;
    }

    fn attach_clause(self: *Solver, cid: u32) Error!void {
        assert(cid < self.clauses.items.len);
        const cl = self.clauses.items[cid];
        assert(cl.len >= 2);
        const l0 = self.clause_lits.items[cl.start];
        const l1 = self.clause_lits.items[cl.start + 1];
        try self.watches.items[neg(l0)].append(self.gpa, .{ .clause = cid, .blocker = l1 });
        try self.watches.items[neg(l1)].append(self.gpa, .{ .clause = cid, .blocker = l0 });
    }

    pub fn mk_and(self: *Solver, lits: []const Lit) Error!Lit {
        assert(lits.len < (1 << 24));
        if (lits.len == 0) return lit_true;
        var non_true: u32 = 0;
        var single: Lit = lit_true;
        for (lits) |l| {
            if (l == lit_false) return lit_false;
            if (l != lit_true) {
                single = l;
                non_true += 1;
            }
        }
        if (non_true == 0) return lit_true;
        if (non_true == 1) return single;
        const out = try self.new_bool();
        var big: std.ArrayList(Lit) = .empty;
        defer big.deinit(self.gpa);
        try big.ensureTotalCapacity(self.gpa, non_true + 1);
        big.appendAssumeCapacity(out);
        for (lits) |l| {
            if (l == lit_true) continue;
            try self.add_clause(&.{ neg(out), l });
            big.appendAssumeCapacity(neg(l));
        }
        try self.add_clause(big.items);
        assert(out != lit_true);
        return out;
    }

    pub fn mk_or(self: *Solver, lits: []const Lit) Error!Lit {
        assert(lits.len < (1 << 24));
        if (lits.len == 0) return lit_false;
        var non_false: u32 = 0;
        var single: Lit = lit_false;
        for (lits) |l| {
            if (l == lit_true) return lit_true;
            if (l != lit_false) {
                single = l;
                non_false += 1;
            }
        }
        if (non_false == 0) return lit_false;
        if (non_false == 1) return single;
        const out = try self.new_bool();
        var big: std.ArrayList(Lit) = .empty;
        defer big.deinit(self.gpa);
        try big.ensureTotalCapacity(self.gpa, non_false + 1);
        big.appendAssumeCapacity(neg(out));
        for (lits) |l| {
            if (l == lit_false) continue;
            try self.add_clause(&.{ out, neg(l) });
            big.appendAssumeCapacity(l);
        }
        try self.add_clause(big.items);
        assert(out != lit_false);
        return out;
    }

    pub fn mk_imp(self: *Solver, a: Lit, b: Lit) Error!Lit {
        assert(var_of(a) < self.vals.items.len);
        assert(var_of(b) < self.vals.items.len);
        return self.mk_or(&.{ neg(a), b });
    }

    pub fn mk_iff(self: *Solver, a: Lit, b: Lit) Error!Lit {
        assert(var_of(a) < self.vals.items.len);
        assert(var_of(b) < self.vals.items.len);
        if (a == b) return lit_true;
        if (a == neg(b)) return lit_false;
        if (a == lit_true) return b;
        if (a == lit_false) return neg(b);
        if (b == lit_true) return a;
        if (b == lit_false) return neg(a);
        const out = try self.new_bool();
        try self.add_clause(&.{ neg(out), neg(a), b });
        try self.add_clause(&.{ neg(out), a, neg(b) });
        try self.add_clause(&.{ out, a, b });
        try self.add_clause(&.{ out, neg(a), neg(b) });
        return out;
    }

    pub fn mk_ite_bool(self: *Solver, cond: Lit, t: Lit, e: Lit) Error!Lit {
        assert(var_of(cond) < self.vals.items.len);
        assert(var_of(t) < self.vals.items.len and var_of(e) < self.vals.items.len);
        if (cond == lit_true) return t;
        if (cond == lit_false) return e;
        if (t == e) return t;
        const out = try self.new_bool();
        try self.add_clause(&.{ neg(cond), neg(t), out });
        try self.add_clause(&.{ neg(cond), t, neg(out) });
        try self.add_clause(&.{ cond, neg(e), out });
        try self.add_clause(&.{ cond, e, neg(out) });
        return out;
    }

    // ---------------------------------------------------------------- linear arithmetic atoms

    /// Encodes `sum(terms) + offset <= 0` as a canonicalized, interned boolean literal.
    pub fn mk_le_zero(self: *Solver, terms: []const LinTerm, offset: i128) Error!Lit {
        assert(self.trail_lim.items.len == 0);
        assert(terms.len < (1 << 24));
        return self.mk_le_zero_core(terms, offset);
    }

    fn mk_le_zero_core(self: *Solver, terms: []const LinTerm, offset: i128) Error!Lit {
        assert(terms.len < (1 << 24));
        try self.canonicalize_terms(terms);
        const canon = self.term_scratch.items;
        if (canon.len == 0) {
            return if (offset <= 0) lit_true else lit_false;
        }
        const rhs0 = try checked_neg(offset);
        var g: u128 = 0;
        for (canon) |t| g = gcd_u128(g, try abs_i128(t.coeff));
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
            const lb = try checked_neg(rhs);
            const ub_neg = try checked_sub(lb, 1);
            return neg(try self.intern_upper_atom(svar, ub_neg));
        }
        var flip = false;
        if (canon[0].coeff < 0) {
            flip = true;
            for (canon) |*t| t.coeff = try checked_neg(t.coeff);
        }
        const svar = try self.intern_slack(canon);
        if (!flip) {
            return self.intern_upper_atom(svar, rhs);
        }
        const lb = try checked_neg(rhs);
        const ub_neg = try checked_sub(lb, 1);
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
            .coeff = try checked_neg(t.coeff),
        });
        const off = try checked_sub(lhs_c, rhs_c);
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
        const lhs_plus1 = try checked_add(lhs_c, 1);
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
        assert(lhs.len < (1 << 24) and rhs.len < (1 << 24));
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
        assert(lhs.len < (1 << 24) and rhs.len < (1 << 24));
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

    pub fn mk_xor(self: *Solver, a: Lit, b: Lit) Error!Lit {
        assert(var_of(a) < self.vals.items.len);
        assert(var_of(b) < self.vals.items.len);
        return neg(try self.mk_iff(a, b));
    }

    /// Allocates an uninterpreted finite-domain integer variable constrained to `0 <= v < size`.
    pub fn new_finite(self: *Solver, domain_size: u32) Error!ArithVar {
        assert(self.trail_lim.items.len == 0);
        assert(domain_size >= 1);
        const v = try self.new_int();
        const term = [1]LinTerm{.{ .var_id = v, .coeff = 1 }};
        try self.assert_lit(try self.mk_ge(&term, 0, &.{}, 0));
        try self.assert_lit(try self.mk_le(&term, 0, &.{}, @as(i128, domain_size) - 1));
        return v;
    }

    /// Encodes pairwise distinctness `vars[i] != vars[j]` for all `0 <= i < j < vars.len`.
    pub fn mk_distinct(self: *Solver, vars: []const ArithVar) Error!Lit {
        assert(self.trail_lim.items.len == 0);
        assert(vars.len <= 256);
        if (vars.len <= 1) return lit_true;
        var parts: std.ArrayList(Lit) = .empty;
        defer parts.deinit(self.gpa);
        var i: usize = 0;
        while (i < vars.len) : (i += 1) {
            var j: usize = i + 1;
            while (j < vars.len) : (j += 1) {
                if (vars[i] == vars[j]) return lit_false;
                const ti = [1]LinTerm{.{ .var_id = vars[i], .coeff = 1 }};
                const tj = [1]LinTerm{.{ .var_id = vars[j], .coeff = 1 }};
                try parts.append(self.gpa, try self.mk_ne(&ti, 0, &tj, 0));
            }
        }
        return self.mk_and(parts.items);
    }

    /// Allocates an int variable equal to `t` when `cond` holds, and `e` when `cond` is false.
    pub fn mk_ite_int(
        self: *Solver,
        cond: Lit,
        t_terms: []const LinTerm,
        t_c: i128,
        e_terms: []const LinTerm,
        e_c: i128,
    ) Error!ArithVar {
        assert(self.trail_lim.items.len == 0);
        assert(var_of(cond) < self.vals.items.len);
        const out = try self.new_int();
        const ot = [1]LinTerm{.{ .var_id = out, .coeff = 1 }};
        if (cond == lit_true) {
            try self.assert_lit(try self.mk_eq(&ot, 0, t_terms, t_c));
            return out;
        }
        if (cond == lit_false) {
            try self.assert_lit(try self.mk_eq(&ot, 0, e_terms, e_c));
            return out;
        }
        const eq_t = try self.mk_eq(&ot, 0, t_terms, t_c);
        const eq_e = try self.mk_eq(&ot, 0, e_terms, e_c);
        try self.add_clause(&.{ neg(cond), eq_t });
        try self.add_clause(&.{ cond, eq_e });
        return out;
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

    pub fn new_int_array(self: *Solver, dom_len: u32) Error!FiniteArray {
        assert(self.trail_lim.items.len == 0);
        assert(dom_len <= 256);
        const start: u32 = @intCast(self.array_slots.items.len);
        try self.array_slots.ensureUnusedCapacity(self.gpa, dom_len);
        for (0..dom_len) |_| {
            self.array_slots.appendAssumeCapacity(try self.new_int());
        }
        return .{ .start = start, .len = dom_len };
    }

    pub fn array_slot(self: *const Solver, arr: FiniteArray, idx: u32) ArithVar {
        assert(idx < arr.len);
        assert(@as(usize, arr.start) + arr.len <= self.array_slots.items.len);
        return self.array_slots.items[arr.start + idx];
    }

    /// Selects `arr[key]` for symbolic or constant linear `key` in `0..arr.len - 1`.
    pub fn array_select(
        self: *Solver,
        arr: FiniteArray,
        key_terms: []const LinTerm,
        key_c: i128,
    ) Error!ArithVar {
        assert(self.trail_lim.items.len == 0);
        assert(@as(usize, arr.start) + arr.len <= self.array_slots.items.len);
        if (key_terms.len == 0 and key_c >= 0 and key_c < arr.len) {
            return self.array_slots.items[arr.start + @as(u32, @intCast(key_c))];
        }
        const out = try self.new_int();
        const ot = [1]LinTerm{.{ .var_id = out, .coeff = 1 }};
        for (0..arr.len) |i| {
            const slot = self.array_slots.items[arr.start + i];
            const cond = try self.mk_eq(key_terms, key_c, &.{}, @intCast(i));
            const st = [1]LinTerm{.{ .var_id = slot, .coeff = 1 }};
            const eq_i = try self.mk_eq(&ot, 0, &st, 0);
            try self.add_clause(&.{ neg(cond), eq_i });
        }
        return out;
    }

    /// Functional update `store(arr, key, val)` returning a new `FiniteArray`.
    pub fn array_store(
        self: *Solver,
        arr: FiniteArray,
        key_terms: []const LinTerm,
        key_c: i128,
        val_terms: []const LinTerm,
        val_c: i128,
    ) Error!FiniteArray {
        assert(self.trail_lim.items.len == 0);
        assert(@as(usize, arr.start) + arr.len <= self.array_slots.items.len);
        const start: u32 = @intCast(self.array_slots.items.len);
        try self.array_slots.ensureUnusedCapacity(self.gpa, arr.len);
        if (key_terms.len == 0) {
            for (0..arr.len) |i| {
                if (key_c == @as(i128, @intCast(i))) {
                    const nv = try self.mk_ite_int(lit_true, val_terms, val_c, &.{}, 0);
                    self.array_slots.appendAssumeCapacity(nv);
                } else {
                    self.array_slots.appendAssumeCapacity(self.array_slots.items[arr.start + i]);
                }
            }
            return .{ .start = start, .len = arr.len };
        }
        for (0..arr.len) |i| {
            const old = self.array_slots.items[arr.start + i];
            const cond = try self.mk_eq(key_terms, key_c, &.{}, @intCast(i));
            const ot = [1]LinTerm{.{ .var_id = old, .coeff = 1 }};
            const nv = try self.mk_ite_int(cond, val_terms, val_c, &ot, 0);
            self.array_slots.appendAssumeCapacity(nv);
        }
        return .{ .start = start, .len = arr.len };
    }

    pub fn array_eq(self: *Solver, a: FiniteArray, b: FiniteArray) Error!Lit {
        assert(self.trail_lim.items.len == 0);
        assert(@as(usize, a.start) + a.len <= self.array_slots.items.len);
        if (a.len != b.len) return lit_false;
        var conj: std.ArrayList(Lit) = .empty;
        defer conj.deinit(self.gpa);
        try conj.ensureTotalCapacity(self.gpa, a.len);
        for (0..a.len) |i| {
            const va = self.array_slots.items[a.start + i];
            const vb = self.array_slots.items[b.start + i];
            if (va == vb) continue;
            const ta = [1]LinTerm{.{ .var_id = va, .coeff = 1 }};
            const tb = [1]LinTerm{.{ .var_id = vb, .coeff = 1 }};
            conj.appendAssumeCapacity(try self.mk_eq(&ta, 0, &tb, 0));
        }
        return self.mk_and(conj.items);
    }

    pub fn new_finite_set(self: *Solver, dom_len: u32) Error!FiniteSet {
        assert(self.trail_lim.items.len == 0);
        assert(dom_len <= 256);
        const start: u32 = @intCast(self.set_lits.items.len);
        try self.set_lits.ensureUnusedCapacity(self.gpa, dom_len);
        for (0..dom_len) |_| {
            self.set_lits.appendAssumeCapacity(try self.new_bool());
        }
        return .{ .start = start, .len = dom_len };
    }

    pub fn finite_set_const(self: *Solver, bits: []const Lit) Error!FiniteSet {
        assert(self.trail_lim.items.len == 0);
        assert(bits.len <= 256);
        const start: u32 = @intCast(self.set_lits.items.len);
        try self.set_lits.appendSlice(self.gpa, bits);
        return .{ .start = start, .len = @intCast(bits.len) };
    }

    pub fn finite_set_bit(self: *const Solver, set: FiniteSet, idx: u32) Lit {
        assert(idx < set.len);
        assert(@as(usize, set.start) + set.len <= self.set_lits.items.len);
        return self.set_lits.items[set.start + idx];
    }

    pub fn finite_set_member(
        self: *Solver,
        set: FiniteSet,
        key_terms: []const LinTerm,
        key_c: i128,
    ) Error!Lit {
        assert(self.trail_lim.items.len == 0);
        assert(@as(usize, set.start) + set.len <= self.set_lits.items.len);
        if (key_terms.len == 0) {
            if (key_c < 0 or key_c >= set.len) return lit_false;
            return self.set_lits.items[set.start + @as(u32, @intCast(key_c))];
        }
        var disj: std.ArrayList(Lit) = .empty;
        defer disj.deinit(self.gpa);
        try disj.ensureTotalCapacity(self.gpa, set.len);
        for (0..set.len) |i| {
            const bit = self.set_lits.items[set.start + i];
            if (bit == lit_false) continue;
            const eq_i = try self.mk_eq(key_terms, key_c, &.{}, @intCast(i));
            disj.appendAssumeCapacity(try self.mk_and(&.{ eq_i, bit }));
        }
        return self.mk_or(disj.items);
    }

    pub fn finite_set_subset(self: *Solver, a: FiniteSet, b: FiniteSet) Error!Lit {
        assert(self.trail_lim.items.len == 0);
        assert(a.len == b.len);
        var conj: std.ArrayList(Lit) = .empty;
        defer conj.deinit(self.gpa);
        try conj.ensureTotalCapacity(self.gpa, a.len);
        for (0..a.len) |i| {
            const ba = self.set_lits.items[a.start + i];
            const bb = self.set_lits.items[b.start + i];
            conj.appendAssumeCapacity(try self.mk_imp(ba, bb));
        }
        return self.mk_and(conj.items);
    }

    pub fn finite_set_eq(self: *Solver, a: FiniteSet, b: FiniteSet) Error!Lit {
        assert(self.trail_lim.items.len == 0);
        assert(a.len == b.len);
        var conj: std.ArrayList(Lit) = .empty;
        defer conj.deinit(self.gpa);
        try conj.ensureTotalCapacity(self.gpa, a.len);
        for (0..a.len) |i| {
            const ba = self.set_lits.items[a.start + i];
            const bb = self.set_lits.items[b.start + i];
            conj.appendAssumeCapacity(try self.mk_iff(ba, bb));
        }
        return self.mk_and(conj.items);
    }

    pub fn finite_set_union(self: *Solver, a: FiniteSet, b: FiniteSet) Error!FiniteSet {
        assert(self.trail_lim.items.len == 0);
        assert(a.len == b.len);
        const start: u32 = @intCast(self.set_lits.items.len);
        try self.set_lits.ensureUnusedCapacity(self.gpa, a.len);
        for (0..a.len) |i| {
            const ba = self.set_lits.items[a.start + i];
            const bb = self.set_lits.items[b.start + i];
            self.set_lits.appendAssumeCapacity(try self.mk_or(&.{ ba, bb }));
        }
        return .{ .start = start, .len = a.len };
    }

    pub fn finite_set_inter(self: *Solver, a: FiniteSet, b: FiniteSet) Error!FiniteSet {
        assert(self.trail_lim.items.len == 0);
        assert(a.len == b.len);
        const start: u32 = @intCast(self.set_lits.items.len);
        try self.set_lits.ensureUnusedCapacity(self.gpa, a.len);
        for (0..a.len) |i| {
            const ba = self.set_lits.items[a.start + i];
            const bb = self.set_lits.items[b.start + i];
            self.set_lits.appendAssumeCapacity(try self.mk_and(&.{ ba, bb }));
        }
        return .{ .start = start, .len = a.len };
    }

    pub fn finite_set_diff(self: *Solver, a: FiniteSet, b: FiniteSet) Error!FiniteSet {
        assert(self.trail_lim.items.len == 0);
        assert(a.len == b.len);
        const start: u32 = @intCast(self.set_lits.items.len);
        try self.set_lits.ensureUnusedCapacity(self.gpa, a.len);
        for (0..a.len) |i| {
            const ba = self.set_lits.items[a.start + i];
            const bb = self.set_lits.items[b.start + i];
            self.set_lits.appendAssumeCapacity(try self.mk_and(&.{ ba, neg(bb) }));
        }
        return .{ .start = start, .len = a.len };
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

    fn canonicalize_terms(self: *Solver, terms: []const LinTerm) Error!void {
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
                const sum = try checked_add(self.term_scratch.items[w - 1].coeff, t.coeff);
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

    fn intern_upper_atom(self: *Solver, svar: u32, bound: i128) Error!Lit {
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
        assert(a.len < (1 << 24) and b.len < (1 << 24));
        if (a.len != b.len) return false;
        for (a, b) |x, y| {
            if (x.var_id != y.var_id or x.coeff != y.coeff) return false;
        }
        return true;
    }

    fn intern_slack(self: *Solver, terms: []const LinTerm) Error!u32 {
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
    fn add_slack_row(self: *Solver, svar: u32, terms: []const LinTerm) Error!void {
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
        for (self.rows.items[ridx].terms.items) |rt| {
            try self.col_rows.items[rt.col].append(self.gpa, ridx);
        }
        self.svars.items[svar].is_basic = true;
        self.svars.items[svar].row_idx = ridx;
        self.svars.items[svar].val = init_val;
    }

    fn compress_row_scratch(self: *Solver) Error!void {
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

    // ---------------------------------------------------------------- SAT assignment & propagation

    inline fn lit_val(self: *const Solver, l: Lit) Tri {
        const v = self.vals.items[var_of(l)];
        if (v == .undef) return .undef;
        const positive = (v == .t);
        return if (positive != is_neg(l)) .t else .f;
    }

    inline fn cur_level(self: *const Solver) u32 {
        assert(self.trail_lim.items.len <= self.vals.items.len + 4096);
        return @intCast(self.trail_lim.items.len);
    }

    fn new_decision_level(self: *Solver) Error!void {
        assert(self.trail.items.len <= self.vals.items.len);
        const mark: u32 = @intCast(self.trail.items.len);
        try self.trail_lim.append(self.gpa, mark);
        assert(self.trail_lim.items.len > 0);
    }

    fn enqueue_checked(self: *Solver, lit: Lit, reason: u32) Error!bool {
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

    fn cancel_until(self: *Solver, target_level: u32) Error!void {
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

    fn undo_bounds(self: *Solver, target_level: u32) void {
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

    fn undo_bounds_to(self: *Solver, mark: u32) void {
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
    fn propagate(self: *Solver) Error!bool {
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

    fn propagate_lit_theory(self: *Solver, p: Lit) Error!bool {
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

    fn propagate_same_var_atoms(self: *Solver, svar: u32, reason_lit: Lit) Error!bool {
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

    fn record_pair_conflict(self: *Solver, a: Lit, b: Lit) Error!void {
        assert(self.lit_val(a) == .t and self.lit_val(b) == .t);
        self.confl_buf.clearRetainingCapacity();
        if (a != lit_true) try self.confl_buf.append(self.gpa, neg(a));
        if (b != lit_true and b != a) try self.confl_buf.append(self.gpa, neg(b));
        assert(self.confl_buf.items.len <= 2);
    }

    fn propagate_lit_watches(self: *Solver, p: Lit) Error!bool {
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

    fn relink_watch(self: *Solver, cid: u32, lits: []Lit) Error!bool {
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

    // ---------------------------------------------------------------- Simplex & Integer B&B

    /// Asserts `svar <= val` (if `is_upper`) or `svar >= val` (else). Returns true on immediate
    /// `lb > ub` contradiction (recording explanation in `self.confl_buf`).
    fn assert_svar_bound(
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

    fn record_bound_conflict(self: *Solver, lb: Bound, ub: Bound) Error!void {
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

    fn update_nonbasic(self: *Solver, col: u32, new_val: Rat) void {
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

    fn find_row_coeff(terms: []const RowTerm, col: u32) ?Rat {
        assert(terms.len < (1 << 24));
        var lo: usize = 0;
        var hi: usize = terms.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const mc = terms[mid].col;
            if (mc == col) return terms[mid].coeff;
            if (mc < col) lo = mid + 1 else hi = mid;
        }
        assert(lo == hi);
        return null;
    }

    fn repair_nonbasic_bounds(self: *Solver) bool {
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

    fn check_rational(self: *Solver) Error!SimplexStatus {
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
    fn pick_violated_basic(self: *Solver) ArithError!?ViolatedBasic {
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
    fn pick_entering_col(self: *const Solver, ridx: u32, need_inc: bool) ArithError!?u32 {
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

    fn explain_row_conflict(self: *Solver, ridx: u32, need_inc: bool) Error!void {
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

    fn dedup_lits(buf: *std.ArrayList(Lit)) void {
        assert(buf.items.len < (1 << 24));
        if (buf.items.len <= 1) return;
        std.mem.sort(Lit, buf.items, {}, std.sort.asc(Lit));
        var w: usize = 0;
        for (buf.items) |l| {
            if (w > 0 and buf.items[w - 1] == l) continue;
            buf.items[w] = l;
            w += 1;
        }
        buf.items.len = w;
        assert(w >= 1);
    }

    fn col_remove_row(list: *std.ArrayList(u32), ridx: u32) void {
        assert(list.items.len <= list.capacity);
        for (list.items, 0..) |r, idx| {
            if (r == ridx) {
                _ = list.swapRemove(idx);
                return;
            }
        }
        assert(false);
    }

    fn pivot(self: *Solver, ridx: u32, enter_col: u32, target_basic_val: Rat) Error!void {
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

    fn substitute_col_out(self: *Solver, pivot_ridx: u32, enter_col: u32) Error!void {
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

    /// Exact Diophantine parity check: if a row `b = sum a_j x_j` has all fractional-coeff
    /// columns fixed (`lb == ub`), and `sum_{a_j not int} a_j * val(x_j)` is non-integral,
    /// then NO integer solution exists! Handles unbounded parity (`x = 2y /\ x = 2z + 1`).
    fn check_fixed_mod1(self: *Solver) Error!bool {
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

    fn pick_fractional_orig(self: *const Solver) ?u32 {
        assert(self.orig_vars.items.len <= self.svars.items.len);
        var best: ?u32 = null;
        var best_span: u128 = std.math.maxInt(u128);
        for (self.orig_vars.items) |svar| {
            const sv = self.svars.items[svar];
            if (sv.val.is_int()) continue;
            var span: u128 = std.math.maxInt(u128) - 1;
            if (sv.lb != null and sv.ub != null and sv.ub.?.val >= sv.lb.?.val) {
                const diff = checked_sub(sv.ub.?.val, sv.lb.?.val) catch std.math.maxInt(i128);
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
    fn patch_int_vars(self: *Solver) void {
        assert(self.svars.items.len == self.col_rows.items.len);
        for (self.svars.items, 0..) |sv, col_usize| {
            if (sv.is_basic or !sv.val.is_int()) continue;
            if (sv.lb != null and sv.ub != null and sv.lb.?.val == sv.ub.?.val) continue;
            self.try_patch_col(@intCast(col_usize));
        }
    }

    fn try_patch_col(self: *Solver, col: u32) void {
        assert(col < self.svars.items.len and !self.svars.items[col].is_basic);
        for (self.col_rows.items[col].items) |ridx| {
            const row = &self.rows.items[ridx];
            const bval = self.svars.items[row.basic].val;
            if (bval.is_int()) continue;
            const coeff = find_row_coeff(row.terms.items, col) orelse continue;
            if (coeff.den <= 1 or coeff.den > 16) continue;
            var step: i128 = 1;
            while (step <= coeff.den) : (step += 1) {
                for ([_]i128{ step, -step }) |delta| {
                    const add = Rat.mul(coeff, Rat.from_int(delta)) catch continue;
                    const cand = Rat.add(bval, add) catch continue;
                    if (!cand.is_int()) continue;
                    if (self.delta_keeps_bounds(col, delta)) {
                        self.apply_col_delta(col, delta);
                        return;
                    }
                }
            }
        }
    }

    fn delta_keeps_bounds(self: *const Solver, col: u32, delta: i128) bool {
        assert(col < self.svars.items.len and delta != 0);
        const csv = self.svars.items[col];
        const nv = checked_add(csv.val.num, delta) catch return false;
        if (csv.lb) |lb| if (nv < lb.val) return false;
        if (csv.ub) |ub| if (nv > ub.val) return false;
        for (self.col_rows.items[col].items) |ridx| {
            const row = &self.rows.items[ridx];
            const coeff = find_row_coeff(row.terms.items, col) orelse continue;
            const d = Rat.mul(coeff, Rat.from_int(delta)) catch return false;
            const bsv = self.svars.items[row.basic];
            const nb = Rat.add(bsv.val, d) catch return false;
            if (bsv.lb) |lb| if ((nb.cmp_int(lb.val) catch return false) == .lt) return false;
            if (bsv.ub) |ub| if ((nb.cmp_int(ub.val) catch return false) == .gt) return false;
        }
        return true;
    }

    fn apply_col_delta(self: *Solver, col: u32, delta: i128) void {
        assert(col < self.svars.items.len and !self.svars.items[col].is_basic);
        const csv = &self.svars.items[col];
        assert(csv.val.is_int());
        csv.val = Rat.from_int(checked_add(csv.val.num, delta) catch unreachable);
        for (self.col_rows.items[col].items) |ridx| {
            const row = &self.rows.items[ridx];
            const coeff = find_row_coeff(row.terms.items, col) orelse continue;
            const d = Rat.mul(coeff, Rat.from_int(delta)) catch unreachable;
            self.svars.items[row.basic].val = Rat.add(
                self.svars.items[row.basic].val,
                d,
            ) catch unreachable;
        }
    }

    /// Aligns non-basic columns in fractional rows onto bounds (or pivots free columns basic)
    /// so every fractional-coeff non-basic column satisfies the GMI cut precondition.
    fn align_nonbasics_for_gmi(self: *Solver) Error!SimplexStatus {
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

    fn find_unaligned_col(self: *const Solver) ?UnalignedCol {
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
    fn try_gomory_cut(self: *Solver, cuts_used: *u32) Error!?SimplexStatus {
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
            if (cur_terms.items.len > 6) continue;
            const is_unb = bsv.is_orig and (bsv.lb == null or bsv.ub == null);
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

    fn build_gmi_row_cut(
        self: *Solver,
        ridx: u32,
        cut_terms: *std.ArrayList(LinTerm),
        reasons: *std.ArrayList(Lit),
    ) Error!?BuiltCut {
        assert(ridx < self.rows.items.len);
        const row = &self.rows.items[ridx];
        const f0 = self.svars.items[row.basic].val.frac();
        assert(f0.num > 0 and f0.num < f0.den);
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
            const c = if (at_lb) (rt.coeff.neg() catch return null) else rt.coeff;
            const r = c.frac();
            const cmp_r = r.cmp(f0) catch return null;
            const h = (if (cmp_r != .gt)
                Rat.div(r, f0)
            else
                Rat.div(.{ .num = r.den - r.num, .den = r.den }, one_m_f0)) catch return null;
            lcm = lcm_i128(lcm, h.den) catch return null;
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

    fn scale_gmi_terms(
        self: *const Solver,
        gterms: []const GmiTerm,
        lcm: i128,
        cut_terms: *std.ArrayList(LinTerm),
    ) Error!?i128 {
        assert(lcm >= 1 and cut_terms.items.len == 0);
        const max_cut_coeff: i128 = 1000;
        if (lcm > max_cut_coeff) return null;
        var offset: i128 = lcm;
        for (gterms) |gt| {
            const scale = checked_mul(gt.h.num, @divExact(lcm, gt.h.den)) catch return null;
            if (scale > max_cut_coeff or scale < -max_cut_coeff) return null;
            const prod = checked_mul(scale, gt.bound_val) catch return null;
            if (gt.at_lb) {
                offset = checked_add(offset, prod) catch return null;
                const neg_s = checked_neg(scale) catch return null;
                if (!try self.append_svar_to_orig(gt.col, neg_s, cut_terms)) return null;
            } else {
                offset = checked_sub(offset, prod) catch return null;
                if (!try self.append_svar_to_orig(gt.col, scale, cut_terms)) return null;
            }
        }
        for (cut_terms.items) |t| {
            if (t.coeff > max_cut_coeff or t.coeff < -max_cut_coeff) return null;
        }
        return offset;
    }

    fn append_svar_to_orig(
        self: *const Solver,
        svar: u32,
        mult: i128,
        out: *std.ArrayList(LinTerm),
    ) Error!bool {
        assert(svar < self.svars.items.len and mult != 0);
        const sv = self.svars.items[svar];
        if (sv.is_orig) {
            try out.append(self.gpa, .{ .var_id = sv.slack_def_idx, .coeff = mult });
            return true;
        }
        const def = self.slack_defs.items[sv.slack_def_idx];
        assert(def.svar == svar);
        const slice = self.slack_terms.items[def.terms_start..][0..def.terms_len];
        for (slice) |t| {
            const c = checked_mul(t.coeff, mult) catch return false;
            try out.append(self.gpa, .{ .var_id = t.var_id, .coeff = c });
        }
        return true;
    }

    fn emit_gmi_cut_clause(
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
            const lbd = self.compute_lbd(lemma.items);
            const cid = try self.store_clause(lemma.items, true, lbd);
            try self.attach_clause(cid);
            const ok = try self.enqueue_checked(cut_lit, cid);
            assert(ok);
        }
        cuts_used.* += 1;
        return .cut;
    }

    fn has_unbounded_frac_orig(self: *const Solver) bool {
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
    fn check_integer(self: *Solver, gmi_cuts_used: *u32) Error!SimplexStatus {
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

    fn run_bb_loop(self: *Solver) Error!SimplexStatus {
        assert(self.bb_stack.items.len == 0);
        const first = self.pick_fractional_orig().?;
        const mark0: u32 = @intCast(self.bound_trail.items.len);
        const f0 = self.svars.items[first].val.floor_int();
        try self.bb_stack.append(self.gpa, .{
            .svar = first,
            .floor_val = f0,
            .undo_mark = mark0,
            .phase = .try_left,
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

    fn step_bb_node(self: *Solver) Error!SimplexStatus {
        assert(self.bb_stack.items.len > 0);
        const top = &self.bb_stack.items[self.bb_stack.items.len - 1];
        if (top.phase == .cleanup) {
            self.undo_bounds_to(top.undo_mark);
            _ = self.bb_stack.pop();
            return .unsat;
        }
        const svar = top.svar;
        const is_upper = top.phase == .try_left;
        const bound_val = if (is_upper) top.floor_val else checked_add(top.floor_val, 1) catch {
            self.overflowed = true;
            return .unknown;
        };
        if (is_upper) {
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
        const fl = self.svars.items[next_frac].val.floor_int();
        try self.bb_stack.append(self.gpa, .{
            .svar = next_frac,
            .floor_val = fl,
            .undo_mark = mk,
            .phase = .try_left,
        });
        return .unsat;
    }

    // ---------------------------------------------------------------- 1-UIP conflict analysis

    fn analyze_conflict(self: *Solver) Error!struct { bt_level: u32, unsat: bool } {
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
        for (self.to_clear.items) |v| self.seen.items[v] = false;
        self.var_inc /= 0.95;
        return .{ .bt_level = self.finish_learnt(), .unsat = false };
    }

    fn analyze_add_lit(self: *Solver, l: Lit, cur_dl: u32, path_c: *u32) Error!void {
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

    fn resolve_reason(self: *Solver, pv: BoolVar, cur_dl: u32, path_c: *u32) Error!void {
        const r = self.reasons.items[pv];
        assert(r != no_clause);
        if ((r & binary_reason_bit) != 0) {
            const rlit = r & ~binary_reason_bit;
            try self.analyze_add_lit(neg(rlit), cur_dl, path_c);
            return;
        }
        const cl = self.clauses.items[r];
        const lits = self.clause_lits.items[cl.start..][0..cl.len];
        for (lits) |l| {
            if (var_of(l) == pv) continue;
            try self.analyze_add_lit(l, cur_dl, path_c);
        }
    }

    fn finish_learnt(self: *Solver) u32 {
        assert(self.learnt_buf.items.len >= 1);
        return self.move_max_level_second(self.learnt_buf.items);
    }

    fn move_max_level_second(self: *const Solver, lits: []Lit) u32 {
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

    fn compute_lbd(self: *const Solver, lits: []const Lit) u16 {
        assert(lits.len >= 1);
        var count: u16 = 0;
        var i: usize = 0;
        while (i < lits.len) : (i += 1) {
            const lv = self.levels.items[var_of(lits[i])];
            var dup = false;
            var j: usize = 0;
            while (j < i) : (j += 1) {
                if (self.levels.items[var_of(lits[j])] == lv) {
                    dup = true;
                    break;
                }
            }
            if (!dup and count < std.math.maxInt(u16)) count += 1;
        }
        assert(count >= 1);
        return count;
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

    fn cdcl_loop(self: *Solver) Error!SolveStatus {
        assert(self.cur_level() == 0);
        var conflicts: u32 = 0;
        var gmi_cuts: u32 = 0;
        var restart_idx: u32 = 1;
        var restart_limit: u32 = 100;
        var conflicts_since_restart: u32 = 0;
        const assumps = self.eff_assumps.items;

        while (true) {
            if (self.overflowed) {
                self.last_unknown = .overflow;
                return .unknown;
            }
            if (try self.propagate()) {
                conflicts += 1;
                conflicts_since_restart += 1;
                if (conflicts > self.budget.max_conflicts) {
                    self.last_unknown = .conflicts;
                    return .unknown;
                }
                if (!try self.handle_conflict()) return .unsat;
                continue;
            }
            if (conflicts_since_restart >= restart_limit) {
                conflicts_since_restart = 0;
                restart_idx += 1;
                restart_limit = 100 * luby(restart_idx);
                const keep = @min(self.cur_level(), @as(u32, @intCast(assumps.len)));
                try self.cancel_until(keep);
            }
            if (try self.decide_next_assumption(assumps)) |st| return st;
            if (self.qhead < self.trail.items.len) continue;
            if (try self.pick_and_decide_var()) continue;
            // All Boolean variables assigned: run exact QF_LIA Simplex + GMI cuts + Integer B&B!
            const tst = try self.check_integer(&gmi_cuts);
            switch (tst) {
                .feasible => return .sat,
                .cut => continue,
                .unknown => return .unknown,
                .unsat => {
                    conflicts += 1;
                    conflicts_since_restart += 1;
                    if (conflicts > self.budget.max_conflicts) {
                        self.last_unknown = .conflicts;
                        return .unknown;
                    }
                    if (!try self.handle_conflict()) return .unsat;
                },
            }
        }
    }

    fn handle_conflict(self: *Solver) Error!bool {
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
        const lbd = self.compute_lbd(self.learnt_buf.items);
        const cid = try self.store_clause(self.learnt_buf.items, true, lbd);
        try self.attach_clause(cid);
        const ok = try self.enqueue_checked(self.learnt_buf.items[0], cid);
        assert(ok);
        return true;
    }

    fn decide_next_assumption(self: *Solver, assumps: []const Lit) Error!?SolveStatus {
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

    fn pick_and_decide_var(self: *Solver) Error!bool {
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

    fn save_and_verify_model(self: *Solver) Error!bool {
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

    fn eval_slack_int(self: *const Solver, svar: u32) ArithError!i128 {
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

    fn verify_saved_model(self: *const Solver) bool {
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
            const val = self.eval_slack_int(atom.svar) catch return false;
            const expected = val <= atom.bound;
            if (self.saved_bools.items[bv] != expected) return false;
        }
        return true;
    }

    inline fn saved_lit_val(self: *const Solver, l: Lit) bool {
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

    pub fn model_array_int(self: *const Solver, arr: FiniteArray, idx: u32) i128 {
        assert(self.has_model);
        assert(idx < arr.len);
        return self.model_int(self.array_slot(arr, idx));
    }

    pub fn model_set_bit(self: *const Solver, set: FiniteSet, idx: u32) bool {
        assert(self.has_model);
        assert(idx < set.len);
        return self.model_bool(self.finite_set_bit(set, idx));
    }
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

test "smt: FiniteArray read-over-write axioms, symbolic keys, and array equality" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    const a = try s.new_int_array(4);
    const k = try s.new_finite(4);
    const j = try s.new_finite(4);
    const v = try s.new_int();
    // Unbounded integer value stored at symbolic key k!
    try s.assert_lit(try s.mk_ge(&.{.{ .var_id = v, .coeff = 1 }}, 0, &.{}, 1_000_000_000));
    const a2 = try s.array_store(
        a,
        &.{.{ .var_id = k, .coeff = 1 }},
        0,
        &.{.{ .var_id = v, .coeff = 1 }},
        0,
    );
    // Read-over-write same index: select(store(a, k, v), k) == v must be valid (negation UNSAT).
    const read_k = try s.array_select(a2, &.{.{ .var_id = k, .coeff = 1 }}, 0);
    const bad_same = try s.mk_ne(
        &.{.{ .var_id = read_k, .coeff = 1 }},
        0,
        &.{.{ .var_id = v, .coeff = 1 }},
        0,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{bad_same}));

    // Read-over-write different index: j != k => select(store(a, k, v), j) == select(a, j).
    const read_j_new = try s.array_select(a2, &.{.{ .var_id = j, .coeff = 1 }}, 0);
    const read_j_old = try s.array_select(a, &.{.{ .var_id = j, .coeff = 1 }}, 0);
    const j_ne_k = try s.mk_ne(
        &.{.{ .var_id = j, .coeff = 1 }},
        0,
        &.{.{ .var_id = k, .coeff = 1 }},
        0,
    );
    const bad_diff = try s.mk_ne(
        &.{.{ .var_id = read_j_new, .coeff = 1 }},
        0,
        &.{.{ .var_id = read_j_old, .coeff = 1 }},
        0,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ j_ne_k, bad_diff }));

    // Storing back the existing value yields array equality!
    const old_k = try s.array_select(a, &.{.{ .var_id = k, .coeff = 1 }}, 0);
    const a_same = try s.array_store(
        a,
        &.{.{ .var_id = k, .coeff = 1 }},
        0,
        &.{.{ .var_id = old_k, .coeff = 1 }},
        0,
    );
    const eq_same = try s.array_eq(a, a_same);
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{neg(eq_same)}));
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{eq_same}));
    try testing.expect(s.model_array_int(a2, @intCast(s.model_int(k))) >= 1_000_000_000);
}

test "smt: FiniteSet union/inter/diff/subset, symbolic membership, and exact cardinality" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    const a = try s.new_finite_set(5);
    const b = try s.new_finite_set(5);
    const u = try s.finite_set_union(a, b);
    const inter = try s.finite_set_inter(a, b);
    const ca = try s.finite_set_card_var(a);
    const cb = try s.finite_set_card_var(b);
    const cu = try s.finite_set_card_var(u);
    const ci = try s.finite_set_card_var(inter);

    // Inclusion-exclusion identity: |A u B| + |A n B| == |A| + |B| must hold unconditionally!
    const bad_ie = try s.mk_ne(
        &.{ .{ .var_id = cu, .coeff = 1 }, .{ .var_id = ci, .coeff = 1 } },
        0,
        &.{ .{ .var_id = ca, .coeff = 1 }, .{ .var_id = cb, .coeff = 1 } },
        0,
    );
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{bad_ie}));

    // |A| >= 3 /\ |B| >= 3 over universe of size 5 => A n B must be non-empty!
    const a_ge3 = try s.mk_ge(&.{.{ .var_id = ca, .coeff = 1 }}, 0, &.{}, 3);
    const b_ge3 = try s.mk_ge(&.{.{ .var_id = cb, .coeff = 1 }}, 0, &.{}, 3);
    const i_eq0 = try s.mk_eq(&.{.{ .var_id = ci, .coeff = 1 }}, 0, &.{}, 0);
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ a_ge3, b_ge3, i_eq0 }));

    // Symbolic membership & set difference: x \in (A \ B) => x \in A /\ ~(x \in B).
    const diff = try s.finite_set_diff(a, b);
    const x = try s.new_finite(5);
    const in_diff = try s.finite_set_member(diff, &.{.{ .var_id = x, .coeff = 1 }}, 0);
    const in_b = try s.finite_set_member(b, &.{.{ .var_id = x, .coeff = 1 }}, 0);
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{ in_diff, in_b }));

    // SAT witness: |A| = 3, |B| = 2, A n B = {} => |A u B| = 5.
    const b_eq2 = try s.mk_eq(&.{.{ .var_id = cb, .coeff = 1 }}, 0, &.{}, 2);
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{ a_ge3, b_eq2, i_eq0 }));
    try testing.expectEqual(@as(i128, 5), s.model_int(cu));
    var bits_u: u32 = 0;
    for (0..5) |idx| {
        if (s.model_set_bit(u, @intCast(idx))) bits_u += 1;
    }
    try testing.expectEqual(@as(u32, 5), bits_u);
}

test "smt: uninterpreted finite sort new_finite + mk_distinct pigeonhole & push/pop indicators" {
    const gpa = testing.allocator;
    var s = try Solver.init(gpa);
    defer s.deinit();

    // 4 distinct elements in a 3-element uninterpreted finite domain -> UNSAT!
    const c0 = try s.new_finite(3);
    const c1 = try s.new_finite(3);
    const c2 = try s.new_finite(3);
    const c3 = try s.new_finite(3);
    const d3 = try s.mk_distinct(&.{ c0, c1, c2 });
    const d4 = try s.mk_distinct(&.{ c0, c1, c2, c3 });
    try testing.expectEqual(SolveStatus.unsat, try s.solve(&.{d4}));
    try testing.expectEqual(SolveStatus.sat, try s.solve(&.{d3}));
    try testing.expect(s.model_int(c0) != s.model_int(c1));
    try testing.expect(s.model_int(c1) != s.model_int(c2));
    try testing.expect(s.model_int(c0) != s.model_int(c2));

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
