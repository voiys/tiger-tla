//! Shared types, literal helpers, and tableau utilities for the CDCL(T) solver (`smt.zig`).

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const rat = @import("smt_rat.zig");

const Rat = rat.Rat;

pub const BoolVar = u32;
pub const Lit = u32;
pub const ArithVar = u32;

pub const lit_true: Lit = 0;
pub const lit_false: Lit = 1;
pub const no_clause: u32 = std.math.maxInt(u32);
pub const binary_reason_bit: u32 = 1 << 31;
pub const invalid_u32: u32 = std.math.maxInt(u32);

pub const SolveStatus = enum(u8) { sat, unsat, unknown };
pub const UnknownReason = enum(u8) {
    none,
    overflow,
    conflicts,
    pivots,
    bb_nodes,
    bb_depth,
    verify_failed,
    deadline,
};
pub const ArithError = rat.ArithError;
pub const Error = error{ OutOfMemory, ArithmeticOverflow };

pub const LinTerm = struct {
    var_id: ArithVar,
    coeff: i128,
};

/// Flat handle to a characteristic bitvector set over finite domain `0..len-1` owned by `Solver`.
pub const FiniteSet = struct {
    start: u32,
    len: u32,
};

pub const Budget = struct {
    clock: ?*const std.Io = null,
    deadline_ns: i96 = 0,
    max_conflicts: u32 = 100_000,
    max_pivots: u32 = 50_000,
    max_bb_nodes: u32 = 2048,
    max_bb_depth: u32 = 48,
    max_gmi_cuts: u32 = 256,
};

comptime {
    assert(lit_true == 0);
    assert(lit_false == 1);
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

pub const Tri = enum(u8) { undef, t, f };

pub const Clause = struct {
    start: u32,
    len: u32,
    lbd: u16,
    learned: bool,
    active: bool,
};

pub const Watch = struct {
    clause: u32,
    blocker: Lit,
};

pub const Bound = struct {
    val: i128,
    reason: Lit,
    is_branch: bool = false,
};

pub const BoundUndo = struct {
    svar: u32,
    is_upper: bool,
    prev: ?Bound,
    level: u32,
};

pub const RowTerm = struct {
    col: u32,
    coeff: Rat,
};

pub const Row = struct {
    basic: u32,
    terms: std.ArrayList(RowTerm) = .empty,

    pub fn deinit(self: *Row, gpa: Allocator) void {
        assert(self.basic < invalid_u32);
        assert(self.terms.items.len <= self.terms.capacity);
        self.terms.deinit(gpa);
    }
};

pub const SVar = struct {
    is_orig: bool,
    is_basic: bool,
    row_idx: u32 = invalid_u32,
    slack_def_idx: u32 = invalid_u32,
    val: Rat = Rat.zero,
    lb: ?Bound = null,
    ub: ?Bound = null,
};

pub const AtomInfo = struct {
    svar: u32,
    bound: i128,
};

pub const AtomRef = struct {
    bound: i128,
    bvar: BoolVar,
};

pub const AtomKey = struct {
    svar: u32,
    bound: i128,
};

pub const TseitinBinKey = struct {
    a: Lit,
    b: Lit,
};

pub const TseitinIteKey = struct {
    cond: Lit,
    t: Lit,
    e: Lit,
};

pub const TseitinNaryDef = struct {
    start: u32,
    len: u32,
    out: Lit,
};

pub const IntBounds = struct {
    lo: ?i128 = null,
    hi: ?i128 = null,
};

pub const SlackDef = struct {
    svar: u32,
    terms_start: u32,
    terms_len: u32,
};

pub const BbPhase = enum(u8) { try_left, try_right, cleanup };

pub const BbFrame = struct {
    svar: u32,
    floor_val: i128,
    undo_mark: u32,
    phase: BbPhase,
    first_upper: bool = true,
};

pub const SimplexStatus = enum(u8) { feasible, unsat, cut, unknown };

pub fn find_row_coeff(terms: []const RowTerm, col: u32) ?Rat {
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

pub fn dedup_lits(buf: *std.ArrayList(Lit)) void {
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

pub fn col_remove_row(list: *std.ArrayList(u32), ridx: u32) void {
    assert(list.items.len <= list.capacity);
    const idx = std.mem.findScalar(u32, list.items, ridx);
    assert(idx != null);
    _ = list.swapRemove(idx.?);
}
