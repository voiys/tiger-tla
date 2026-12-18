//! Deterministic differential fuzzer for tiger-tla, in the style of TigerBeetle's VOPR.
//!
//! One case seed drives one PRNG that generates a bounded TLA+ module and its configuration from
//! one of four families: small finite-domain specs, wide specs whose packed layout needs up to 511
//! bits (past the 127 bits fasttlc packs), fairness/liveness specs, and adversarial specs with a
//! known verdict (reachable invariant violations, certain deadlocks, CONSTRAINT traps and
//! out-of-domain EXCEPT no-ops).
//!
//! Every case runs with `tier_mode = .compare_tiers` at 1 and 4 workers (general vs the native
//! packed JIT tier, `aot.try_run_jit`, must agree; a JIT decline falls back to general) and with
//! `.auto` at 1 worker (packed JIT; temporal uses general), each under a leak-checking allocator.
//! With `--tlc`, sampled cases also run on Java TLC and must match its exit code, counts, depth.
//!
//! Case `i` of a run with `--seed S` uses the case seed `S + i`, so `--seed <case seed> --iters 1`
//! replays one case. Nothing here recurses: generation and checking are straight-line loops.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const pipeline = tiger_tla.pipeline;

const Allocator = std.mem.Allocator;
const Random = std.Random;
const Writer = std.Io.Writer;
const CheckStatus = types.CheckStatus;

const tla_capacity: usize = 96 * 1024;
const cfg_capacity: usize = 1024;
/// The bitpack tier packs at most 64 variables; the wide family stays a few below.
const vars_max: u32 = 60;
/// The bitpack layout must stay below 512 bits.
const packed_bits_max: u32 = 511;
/// The first width fasttlc cannot pack.
const wide_bits_min: u32 = 128;
/// Upper bounds on the estimated state space, so each case finishes in milliseconds.
const states_small_max: u64 = 2000;
const states_live_max: u64 = 300;
const message_capacity: usize = 240;
const tlc_output_max: usize = 64 << 20;
const tlc_timeout_s: i64 = 600;
const module_name = "FuzzSpec";
const status_count = @typeInfo(CheckStatus).@"enum".field_names.len;

comptime {
    assert(vars_max < 64);
    assert(packed_bits_max < 512);
    assert(wide_bits_min > 127);
    assert(states_live_max < states_small_max);
    assert(tla_capacity > @as(usize, vars_max) * vars_max * 8);
}

// ==================================================================== spec model

pub const Family = enum(u8) {
    small,
    wide,
    liveness,
    negative,
};

const family_count = @typeInfo(Family).@"enum".field_names.len;

const Kind = enum(u8) {
    boolean,
    integer,
    enumeration,
    subset,
    function,
    sequence,
};

/// How a variable's own action changes it. `saturate` actions are monotone and stop, `cycle`
/// actions may run forever, `except_noop` updates a function at keys outside its domain, and
/// `budget` marks the wide family's step counter `v0` (which has no action of its own).
const Mode = enum(u8) {
    cycle,
    saturate,
    except_noop,
    budget,
};

/// One state variable. Every kind has `lo < hi`: integers range over `lo..hi`, enumerations over
/// `"e0".."e<hi>"`, functions map `1..len` into `lo..hi`, sequences hold at most `len` elements of
/// `lo..hi`, and subsets are subsets of `1..len` (booleans and subsets keep `lo = 0, hi = 1`).
const Var = struct {
    kind: Kind,
    mode: Mode = .cycle,
    lo: i32 = 0,
    hi: i32 = 1,
    len: u8 = 0,

    fn values(v: Var) u64 {
        assert(v.lo < v.hi);
        assert(@as(i64, v.hi) - v.lo < 1 << 16);
        return @intCast(@as(i64, v.hi) - v.lo + 1);
    }

    /// The bits the bitpack layout gives the variable once TypeOK pins its domain.
    fn bits(v: Var) u32 {
        assert(v.lo < v.hi);
        assert(v.kind == .boolean or v.kind == .integer or v.kind == .enumeration or v.len >= 1);
        const code = bit_width(v.values() - 1);
        return switch (v.kind) {
            .boolean, .integer, .enumeration => code,
            .subset => v.len,
            .function => code * v.len,
            .sequence => code * v.len + bit_width(v.len),
        };
    }

    /// An upper bound on the values the variable can take (saturating).
    fn states(v: Var) u64 {
        assert(v.lo < v.hi);
        assert(v.len <= 64);
        const n = v.values();
        return switch (v.kind) {
            .boolean, .integer, .enumeration => n,
            .subset => power(2, v.len),
            .function => power(n, v.len),
            .sequence => sequences(n, v.len),
        };
    }

    /// An upper bound on the successors the variable's action has from one state.
    fn branching(v: Var) u64 {
        assert(v.lo < v.hi);
        assert(v.mode != .budget);
        const n = v.values();
        return switch (v.kind) {
            .boolean => 1,
            .integer => 2,
            .enumeration => n - 1,
            .subset => @as(u64, 1) << @intCast(@min(v.len, 6)),
            .function => v.len,
            .sequence => n + 1,
        };
    }
};

fn bit_width(max_code: u64) u32 {
    const width: u32 = 64 - @as(u32, @clz(max_code));
    assert((width == 0) == (max_code == 0));
    assert(width == 0 or (max_code >> @intCast(width - 1)) == 1);
    return width;
}

fn power(base: u64, exponent: u32) u64 {
    assert(base >= 1);
    assert(exponent <= 64);
    var result: u64 = 1;
    for (0..exponent) |_| result *|= base;
    return result;
}

/// The number of sequences of length `0..len` over `n` values (saturating).
fn sequences(n: u64, len: u32) u64 {
    assert(n >= 1);
    assert(len <= 64);
    var total: u64 = 0;
    var term: u64 = 1;
    for (0..len + 1) |_| {
        total +|= term;
        term *|= n;
    }
    return total;
}

const InvShape = enum(u8) { none, random, reach, domain };
const ConsShape = enum(u8) { none, random, trap };
const Deadlock = enum(u8) { default, on, off };
const Twist = enum(u8) { deadlock, no_deadlock, reach, trap, except_noop };

/// Everything about a case that is decided before any text is written.
const Plan = struct {
    family: Family,
    vars: [vars_max]Var = undefined,
    count: u32 = 0,
    /// When positive, `v0` is a step counter: every action needs `v0 < budget` and bumps it.
    budget: i32 = 0,
    halt: bool = false,
    live: bool = false,
    inv: InvShape = .none,
    cons: ConsShape = .none,
    /// The variable `.reach`, `.trap` and `.domain` talk about.
    target: u32 = 0,
    deadlock: Deadlock = .default,
    expect: ?CheckStatus = null,

    fn push(plan: *Plan, v: Var) void {
        assert(plan.count < vars_max);
        assert(v.lo < v.hi);
        plan.vars[plan.count] = v;
        plan.count += 1;
    }

    fn slice(plan: *const Plan) []const Var {
        assert(plan.count <= vars_max);
        assert(plan.budget == 0 or plan.vars[0].mode == .budget);
        return plan.vars[0..plan.count];
    }

    fn bits(plan: *const Plan) u32 {
        var total: u32 = 0;
        for (plan.slice()) |v| total += v.bits();
        assert(total >= plan.count);
        assert(plan.count > 0 or total == 0);
        return total;
    }

    fn states(plan: *const Plan) u64 {
        var total: u64 = 1;
        for (plan.slice()) |v| total *|= v.states();
        assert(total >= 1);
        assert(plan.count > 0 or total == 1);
        return total;
    }

    /// The first variable with an action of its own (the budget counter has none).
    fn first_action(plan: *const Plan) u32 {
        const first: u32 = if (plan.budget > 0) 1 else 0;
        assert(first < plan.count);
        assert(first == 0 or plan.vars[0].mode == .budget);
        return first;
    }
};

// ==================================================================== planning

fn small_var(rng: Random) Var {
    const kind = rng.enumValue(Kind);
    const lo = rng.intRangeAtMost(i32, -2, 1);
    const len = rng.intRangeAtMost(u8, 1, 3);
    const v: Var = switch (kind) {
        .boolean => .{ .kind = .boolean },
        .integer => .{ .kind = .integer, .lo = lo, .hi = lo + rng.intRangeAtMost(i32, 1, 5) },
        .enumeration => .{ .kind = .enumeration, .hi = rng.intRangeAtMost(i32, 1, 3) },
        .subset => .{ .kind = .subset, .len = len },
        .function => .{
            .kind = .function,
            .lo = @min(lo, 0),
            .hi = rng.intRangeAtMost(i32, 1, 2),
            .len = len,
        },
        .sequence => .{ .kind = .sequence, .hi = rng.intRangeAtMost(i32, 1, 2), .len = len },
    };
    assert(v.kind == kind);
    assert(v.states() <= 1 << 12);
    return v;
}

/// Adds up to `wanted` random small variables while the state bound stays within `states_max`.
fn plan_vars(rng: Random, plan: *Plan, wanted: u32, states_max: u64) void {
    assert(wanted >= 1 and wanted <= 8);
    assert(states_max >= 2);
    var attempts: u32 = 0;
    while (plan.count < wanted and attempts < 64) : (attempts += 1) {
        var v = small_var(rng);
        v.mode = if (rng.uintLessThan(u8, 4) == 0) .saturate else .cycle;
        if (plan.states() *| v.states() > states_max) continue;
        plan.push(v);
    }
    if (plan.count == 0) plan.push(.{ .kind = .boolean });
    assert(plan.count >= 1);
    assert(plan.states() <= states_max);
}

fn plan_small(rng: Random, plan: *Plan) void {
    assert(plan.count == 0);
    plan_vars(rng, plan, rng.intRangeAtMost(u32, 1, 6), states_small_max);
    plan.halt = rng.uintLessThan(u8, 3) == 0;
    plan.inv = if (rng.boolean()) .random else .none;
    plan.cons = if (rng.uintLessThan(u8, 4) == 0) .random else .none;
    plan.deadlock = rng.enumValue(Deadlock);
    assert(!plan.live);
    assert(plan.bits() < wide_bits_min);
}

fn plan_liveness(rng: Random, plan: *Plan) void {
    assert(plan.count == 0);
    plan_vars(rng, plan, rng.intRangeAtMost(u32, 1, 3), states_live_max);
    plan.live = true;
    plan.halt = rng.uintLessThan(u8, 3) == 0;
    plan.deadlock = if (rng.uintLessThan(u8, 4) == 0) .default else .off;
    plan.inv = if (rng.uintLessThan(u8, 4) == 0) .random else .none;
    assert(plan.budget == 0);
    assert(plan.states() <= states_live_max);
}

/// Adversarial specs: most have a verdict `derive_expect` knows before any engine runs.
fn plan_negative(rng: Random, plan: *Plan) void {
    assert(plan.count == 0);
    const twist = rng.enumValue(Twist);
    plan_vars(rng, plan, rng.intRangeAtMost(u32, 1, 4), states_small_max / 32);
    switch (twist) {
        .deadlock, .no_deadlock => {
            for (plan.vars[0..plan.count]) |*v| v.mode = .saturate;
            const on: Deadlock = if (rng.boolean()) .default else .on;
            plan.deadlock = if (twist == .deadlock) on else .off;
        },
        .reach, .trap => {
            const lo = rng.intRangeAtMost(i32, -3, 1);
            const hi = lo + rng.intRangeAtMost(i32, 2, 6);
            plan.target = plan.count;
            plan.push(.{ .kind = .integer, .mode = .saturate, .lo = lo, .hi = hi });
            plan.inv = .reach;
            plan.cons = if (twist == .trap) .trap else .none;
            plan.deadlock = rng.enumValue(Deadlock);
        },
        .except_noop => {
            const len = rng.intRangeAtMost(u8, 1, 3);
            plan.target = plan.count;
            plan.push(.{ .kind = .function, .mode = .except_noop, .hi = 2, .len = len });
            plan.inv = .domain;
            plan.deadlock = rng.enumValue(Deadlock);
        },
    }
    assert(plan.count >= 1);
    assert(plan.states() <= states_small_max);
}

/// Wide specs: a step budget `v0`, one wide function and many scalars, sized to a bit band.
fn plan_wide(rng: Random, plan: *Plan) void {
    assert(plan.count == 0);
    const target: u32 = switch (rng.uintLessThan(u8, 4)) {
        0 => rng.intRangeAtMost(u32, 96, 127),
        1 => rng.intRangeAtMost(u32, 128, 255),
        2 => rng.intRangeAtMost(u32, 256, 383),
        else => rng.intRangeAtMost(u32, 384, packed_bits_max),
    };
    plan.push(.{ .kind = .integer, .mode = .budget, .hi = 3 });
    const code_bits = rng.intRangeAtMost(u5, 1, 3);
    const keys_room: u32 = (target - plan.bits()) / code_bits;
    const keys: u8 = @intCast(@min(rng.intRangeAtMost(u32, 8, 40), keys_room));
    const mode: Mode = if (rng.boolean()) .cycle else .saturate;
    const hi: i32 = (@as(i32, 1) << code_bits) - 1;
    plan.push(.{ .kind = .function, .mode = mode, .hi = hi, .len = keys });
    plan_wide_scalars(rng, plan, target);
    plan.budget = wide_budget(plan);
    plan.halt = rng.boolean();
    plan.deadlock = rng.enumValue(Deadlock);
    plan.inv = if (rng.uintLessThan(u8, 4) == 0) .random else .none;
    assert(plan.bits() <= target);
    assert(plan.budget >= 1 and plan.budget <= plan.vars[0].hi);
}

fn plan_wide_scalars(rng: Random, plan: *Plan, target: u32) void {
    assert(target <= packed_bits_max);
    assert(plan.bits() <= target);
    var used = plan.bits();
    var attempts: u32 = 0;
    while (used < target and plan.count < vars_max and attempts < 512) : (attempts += 1) {
        const slots = vars_max - plan.count;
        const need = std.math.divCeil(u32, target - used, slots) catch unreachable;
        const v = wide_scalar(rng, target - used, need);
        if (used + v.bits() > target) continue;
        plan.push(v);
        used += v.bits();
    }
    assert(used == plan.bits());
    assert(used <= target);
}

/// A scalar of at most `room` bits; at least `need` bits when the variable slots run short.
fn wide_scalar(rng: Random, room: u32, need: u32) Var {
    assert(room >= 1);
    assert(need >= 1);
    const width: u5 = @intCast(@min(room, 8));
    const mode: Mode = if (rng.boolean()) .cycle else .saturate;
    if (need > 1) {
        const w = rng.intRangeAtMost(u5, @intCast(@min(need, width)), width);
        return .{ .kind = .integer, .mode = mode, .hi = (@as(i32, 1) << w) - 1 };
    }
    const w = rng.intRangeAtMost(u5, 1, width);
    const lo: i32 = if (rng.boolean()) -(@as(i32, 1) << (w - 1)) else 0;
    const count = @min(@as(i32, 1) << w, 6);
    const v: Var = switch (rng.uintLessThan(u8, 4)) {
        0 => .{ .kind = .boolean, .mode = mode },
        1 => .{ .kind = .integer, .mode = mode, .lo = lo, .hi = lo + (@as(i32, 1) << w) - 1 },
        2 => .{ .kind = .enumeration, .mode = mode, .hi = @max(count - 1, 1) },
        else => .{ .kind = .subset, .mode = mode, .len = @min(w, 4) },
    };
    assert(v.lo < v.hi);
    assert(v.bits() <= width);
    return v;
}

/// The largest budget (1..3) whose estimated state count stays within `states_small_max`.
fn wide_budget(plan: *const Plan) i32 {
    assert(plan.count >= 2);
    var choices: u64 = 0;
    for (plan.slice()[1..]) |v| choices += v.branching();
    assert(choices >= 1);
    var budget: i32 = 3;
    while (budget > 1 and budget_states(choices, @intCast(budget)) > states_small_max) {
        budget -= 1;
    }
    assert(budget >= 1 and budget <= 3);
    return budget;
}

/// Roughly the multisets of at most `steps` choices among `choices`: sum of c^s / s!.
fn budget_states(choices: u64, steps: u32) u64 {
    assert(choices >= 1);
    assert(steps >= 1 and steps <= 3);
    var total: u64 = 1;
    var term: u64 = 1;
    var s: u64 = 1;
    while (s <= steps) : (s += 1) {
        term = (term *| choices) / s;
        total +|= term;
    }
    return total;
}

fn all_saturate(plan: *const Plan) bool {
    assert(plan.count >= 1);
    assert(plan.count <= vars_max);
    for (plan.slice()) |v| {
        if (v.mode != .saturate and v.mode != .budget) return false;
    }
    return true;
}

/// The verdict a case must reach, when the generator knows it.
fn derive_expect(plan: *const Plan) ?CheckStatus {
    assert(plan.count >= 1);
    assert(plan.inv != .reach or plan.vars[plan.target].mode == .saturate);
    // The target counts up by one from `lo` until `hi`, which `Inv` forbids; a deadlock needs
    // the target at `hi`, so the violating state is generated first. A `.trap` CONSTRAINT
    // rejects that state, but TLC checks invariants before the constraint.
    if (plan.inv == .reach) return .invariant;
    if (plan.live or plan.inv == .random) return null;
    // TypeOK and `.domain` hold on every reachable state.
    if (plan.deadlock == .off or plan.halt) return .ok;
    if (plan.cons != .none) return null;
    // Saturating actions all stop, and budgeted actions stop once `v0` reaches the budget.
    if (plan.budget > 0 or all_saturate(plan)) return .deadlock;
    return null;
}

// ==================================================================== generation

pub const Buffers = struct {
    tla: [tla_capacity]u8,
    cfg: [cfg_capacity]u8,
};

pub const Case = struct {
    seed: u64,
    family: Family,
    /// The packed layout the bitpack tier infers from TypeOK.
    bits: u32,
    vars: u32,
    expect: ?CheckStatus,
    tla: []const u8,
    cfg: []const u8,
};

fn pick_family(rng: Random) Family {
    const roll = rng.uintLessThan(u8, 20);
    const family: Family = if (roll < 7) .small else if (roll < 13) .wide else if (roll < 17)
        .liveness
    else
        .negative;
    assert((family == .small) == (roll < 7));
    assert((family == .negative) == (roll >= 17));
    return family;
}

/// Generates the case for `seed`; `family_opt` overrides the family the seed would pick.
pub fn generate(bufs: *Buffers, seed: u64, family_opt: ?Family) Writer.Error!Case {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const picked = pick_family(rng);
    var plan: Plan = .{ .family = family_opt orelse picked };
    switch (plan.family) {
        .small => plan_small(rng, &plan),
        .wide => plan_wide(rng, &plan),
        .liveness => plan_liveness(rng, &plan),
        .negative => plan_negative(rng, &plan),
    }
    plan.expect = derive_expect(&plan);
    var tla: Writer = .fixed(&bufs.tla);
    try write_module(&tla, rng, &plan);
    var cfg: Writer = .fixed(&bufs.cfg);
    try write_cfg(&cfg, &plan);
    assert(tla.end > 0 and cfg.end > 0);
    assert(plan.bits() <= packed_bits_max);
    return .{
        .seed = seed,
        .family = plan.family,
        .bits = plan.bits(),
        .vars = plan.count,
        .expect = plan.expect,
        .tla = tla.buffered(),
        .cfg = cfg.buffered(),
    };
}

/// An integer as TLA+ needs it inside an expression: negatives in parentheses.
const Int = struct {
    x: i64,

    pub fn format(self: Int, w: *Writer) Writer.Error!void {
        assert(self.x >= std.math.minInt(i32));
        assert(self.x <= std.math.maxInt(i32));
        if (self.x < 0) return w.print("({d})", .{self.x});
        return w.print("{d}", .{self.x});
    }
};

fn int(x: i64) Int {
    assert(x >= std.math.minInt(i32));
    assert(x <= std.math.maxInt(i32));
    return .{ .x = x };
}

fn write_module(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.count <= vars_max);
    try w.print("---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets\n\n", .{
        module_name,
    });
    try write_var_list(w, plan, "VARIABLES ", "\n");
    try write_var_list(w, plan, "vars == <<", ">>\n\n");
    try write_typeok(w, plan);
    try write_init(w, rng, plan);
    try write_actions(w, rng, plan);
    try write_next(w, plan);
    if (plan.live) try write_spec(w, rng, plan);
    try write_inv(w, rng, plan);
    try write_cons(w, rng, plan);
    if (plan.live) try write_prop(w, rng, plan);
    try w.writeAll("====\n");
}

fn write_var_list(w: *Writer, plan: *const Plan, head: []const u8, tail: []const u8) !void {
    assert(plan.count >= 1);
    assert(head.len > 0 and tail.len > 0);
    try w.writeAll(head);
    for (0..plan.count) |i| {
        if (i > 0) try w.writeAll(if (i % 16 == 0) ",\n    " else ", ");
        try w.print("v{d}", .{i});
    }
    try w.writeAll(tail);
}

fn write_enum_set(w: *Writer, v: Var) Writer.Error!void {
    assert(v.kind == .enumeration);
    assert(v.lo == 0 and v.hi >= 1);
    try w.writeAll("{");
    var e: i32 = 0;
    while (e <= v.hi) : (e += 1) {
        if (e > 0) try w.writeAll(", ");
        try w.print("\"e{d}\"", .{e});
    }
    try w.writeAll("}");
}

fn write_domain(w: *Writer, v: Var, i: usize) Writer.Error!void {
    assert(v.lo < v.hi);
    assert(i < vars_max);
    const lo = int(v.lo);
    const hi = int(v.hi);
    switch (v.kind) {
        .boolean => try w.print("v{d} \\in BOOLEAN", .{i}),
        .integer => try w.print("v{d} \\in {f}..{f}", .{ i, lo, hi }),
        .enumeration => {
            try w.print("v{d} \\in ", .{i});
            try write_enum_set(w, v);
        },
        .subset => try w.print("v{d} \\subseteq 1..{d}", .{ i, v.len }),
        .function => try w.print("v{d} \\in [1..{d} -> {f}..{f}]", .{ i, v.len, lo, hi }),
        .sequence => try w.print("v{d} \\in Seq({f}..{f}) /\\ Len(v{d}) <= {d}", .{
            i, lo, hi, i, v.len,
        }),
    }
}

fn write_typeok(w: *Writer, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.bits() <= packed_bits_max);
    try w.writeAll("TypeOK ==\n");
    for (plan.slice(), 0..) |v, i| {
        try w.writeAll("    /\\ ");
        try write_domain(w, v, i);
        try w.writeAll("\n");
    }
    try w.writeAll("\n");
}

/// `spread` allows several initial values; wide specs keep one initial state, since a few dozen
/// two-valued variables would otherwise multiply into billions of initial states.
fn write_init_value(w: *Writer, rng: Random, v: Var, i: usize, spread: bool) Writer.Error!void {
    assert(v.lo < v.hi);
    assert(i < vars_max);
    const cycle = v.mode == .cycle;
    const many = cycle and spread;
    switch (v.kind) {
        .boolean => if (many and rng.boolean()) {
            try w.print("v{d} \\in BOOLEAN", .{i});
        } else {
            try w.print("v{d} = FALSE", .{i});
        },
        .integer => if (many and rng.boolean()) {
            try w.print("v{d} \\in {f}..{f}", .{ i, int(v.lo), int(v.lo + 1) });
        } else if (cycle) {
            try w.print("v{d} = {f}", .{ i, int(rng.intRangeAtMost(i32, v.lo, v.hi)) });
        } else {
            try w.print("v{d} = {f}", .{ i, int(v.lo) });
        },
        .enumeration => try w.print("v{d} = \"e0\"", .{i}),
        .subset => try w.print("v{d} = {{}}", .{i}),
        .function => try w.print("v{d} = [k \\in 1..{d} |-> {f}]", .{ i, v.len, int(v.lo) }),
        .sequence => try w.print("v{d} = <<>>", .{i}),
    }
}

fn write_init(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.budget == 0 or plan.vars[0].mode == .budget);
    try w.writeAll("Init ==\n");
    for (plan.slice(), 0..) |v, i| {
        try w.writeAll("    /\\ ");
        try write_init_value(w, rng, v, i, plan.budget == 0);
        try w.writeAll("\n");
    }
    try w.writeAll("\n");
}

fn write_actions(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.budget >= 0);
    var i = plan.first_action();
    while (i < plan.count) : (i += 1) {
        try w.print("A{d} ==\n", .{i});
        if (plan.budget > 0) try w.print("    /\\ v0 < {d} /\\ v0' = v0 + 1\n", .{plan.budget});
        try w.writeAll("    /\\ ");
        try write_step(w, rng, plan.vars[i], i, plan.budget > 0);
        try w.writeAll("\n");
        try write_unchanged(w, plan, i);
        try w.writeAll("\n");
    }
}

fn write_unchanged(w: *Writer, plan: *const Plan, skip: u32) Writer.Error!void {
    assert(skip < plan.count);
    assert(plan.budget == 0 or skip > 0);
    const first = plan.first_action();
    if (plan.count - first <= 1) return;
    try w.writeAll("    /\\ UNCHANGED <<");
    var written: u32 = 0;
    var i = first;
    while (i < plan.count) : (i += 1) {
        if (i == skip) continue;
        if (written > 0) try w.writeAll(if (written % 16 == 0) ",\n        " else ", ");
        try w.print("v{d}", .{i});
        written += 1;
    }
    try w.writeAll(">>\n");
}

fn write_next(w: *Writer, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.first_action() < plan.count);
    if (plan.halt) try w.writeAll("Halt == UNCHANGED vars\n\n");
    try w.writeAll("Next ==\n");
    var i = plan.first_action();
    while (i < plan.count) : (i += 1) try w.print("    \\/ A{d}\n", .{i});
    if (plan.halt) try w.writeAll("    \\/ Halt\n");
    try w.writeAll("\n");
}

fn write_spec(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.live);
    assert(plan.budget == 0);
    try w.writeAll("Spec ==\n    /\\ Init\n    /\\ [][Next]_vars\n");
    var i = plan.first_action();
    while (i < plan.count) : (i += 1) {
        switch (rng.uintLessThan(u8, 5)) {
            0, 1 => try w.print("    /\\ WF_vars(A{d})\n", .{i}),
            2 => try w.print("    /\\ SF_vars(A{d})\n", .{i}),
            else => {},
        }
    }
    if (rng.uintLessThan(u8, 4) == 0) try w.writeAll("    /\\ WF_vars(Next)\n");
    try w.writeAll("\n");
}

fn write_inv(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.target < plan.count);
    assert(plan.inv != .domain or plan.vars[plan.target].kind == .function);
    const t = plan.vars[plan.target];
    switch (plan.inv) {
        .none => return,
        .random => {
            try w.writeAll("Inv == ");
            try write_pred(w, rng, plan, false);
        },
        .reach => try w.print("Inv == v{d} < {f}", .{ plan.target, int(t.hi) }),
        .domain => try w.print("Inv == DOMAIN v{d} = 1..{d}", .{ plan.target, t.len }),
    }
    try w.writeAll("\n\n");
}

fn write_cons(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.target < plan.count);
    assert(plan.cons != .trap or plan.inv == .reach);
    switch (plan.cons) {
        .none => return,
        .random => {
            try w.writeAll("Cons == ");
            try write_pred(w, rng, plan, false);
        },
        .trap => try w.print("Cons == v{d} < {f}", .{
            plan.target,
            int(plan.vars[plan.target].hi),
        }),
    }
    try w.writeAll("\n\n");
}

fn write_prop(w: *Writer, rng: Random, plan: *const Plan) Writer.Error!void {
    assert(plan.live);
    assert(plan.count >= 1);
    try w.writeAll("Prop == ");
    switch (rng.uintLessThan(u8, 5)) {
        0 => try w.writeAll("<>"),
        1 => try w.writeAll("[]<>"),
        2 => {
            try write_pred(w, rng, plan, true);
            try w.writeAll(" ~> ");
        },
        3 => try w.writeAll("<>[]"),
        else => {
            try w.writeAll("[](");
            try write_pred(w, rng, plan, true);
            try w.writeAll(" => <>");
            try write_pred(w, rng, plan, true);
            return w.writeAll(")\n\n");
        },
    }
    try write_pred(w, rng, plan, true);
    try w.writeAll("\n\n");
}

// ==================================================================== actions and predicates

/// `packable` keeps to forms the bitpack tier compiles (the wide family must reach it); otherwise
/// some steps use forms only the general tier runs (`\E k \in DOMAIN f`, `\o`, inline `\/`).
fn write_step(w: *Writer, rng: Random, v: Var, i: u32, packable: bool) Writer.Error!void {
    assert(v.lo < v.hi);
    assert(v.mode != .budget);
    // Both random draws happen on every path, so the stream does not depend on `packable`.
    const general_only = rng.uintLessThan(u8, 4) == 0 and !packable;
    switch (v.kind) {
        .boolean => try step_boolean(w, rng, v, i),
        .integer => try step_integer(w, rng, v, i),
        .enumeration => try step_enum(w, rng, v, i),
        .subset => try step_subset(w, rng, v, i),
        .function => try step_function(w, rng, v, i, general_only),
        .sequence => try step_sequence(w, rng, v, i, general_only),
    }
}

fn step_boolean(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .boolean);
    assert(v.lo == 0 and v.hi == 1);
    if (v.mode == .saturate) return w.print("~v{d} /\\ v{d}' = TRUE", .{ i, i });
    if (rng.boolean()) return w.print("v{d}' = ~v{d}", .{ i, i });
    return w.print("v{d}' = IF v{d} THEN FALSE ELSE TRUE", .{ i, i });
}

fn step_integer(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .integer);
    assert(v.lo < v.hi);
    const lo = int(v.lo);
    const hi = int(v.hi);
    if (v.mode == .saturate) return w.print("v{d} < {f} /\\ v{d}' = v{d} + 1", .{ i, hi, i, i });
    switch (rng.uintLessThan(u8, 3)) {
        0 => try w.print("v{d}' = IF v{d} = {f} THEN {f} ELSE v{d} + 1", .{ i, i, hi, lo, i }),
        1 => try w.print("LET n == v{d} + {d} IN n <= {f} /\\ v{d}' = n", .{
            i, rng.intRangeAtMost(u8, 1, 2), hi, i,
        }),
        else => try w.print("\\E d \\in {{-1, 1}} : v{d} + d \\in {f}..{f} /\\ v{d}' = v{d} + d", .{
            i, lo, hi, i, i,
        }),
    }
}

fn step_enum(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .enumeration);
    assert(v.lo == 0 and v.hi >= 1);
    if (v.mode == .saturate) return w.print("v{d} = \"e0\" /\\ v{d}' = \"e1\"", .{ i, i });
    if (rng.boolean()) {
        try w.writeAll("\\E e \\in ");
        try write_enum_set(w, v);
        return w.print(" : e /= v{d} /\\ v{d}' = e", .{ i, i });
    }
    return w.print("v{d}' = IF v{d} = \"e{d}\" THEN \"e0\" ELSE \"e{d}\"", .{ i, i, v.hi, v.hi });
}

fn step_subset(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .subset);
    assert(v.len >= 1);
    if (v.mode == .saturate) return w.print(
        "\\E k \\in 1..{d} : k \\notin v{d} /\\ v{d}' = v{d} \\cup {{k}}",
        .{ v.len, i, i, i },
    );
    if (rng.boolean()) return w.print(
        "\\E k \\in 1..{d} : v{d}' = IF k \\in v{d} THEN v{d} \\ {{k}} ELSE v{d} \\cup {{k}}",
        .{ v.len, i, i, i, i },
    );
    return w.print(
        "\\E s \\in SUBSET (1..{d}) : s /= v{d} /\\ Cardinality(s) <= 1 + Cardinality(v{d})" ++
            " /\\ v{d}' = s",
        .{ v.len, i, i, i },
    );
}

fn step_function(w: *Writer, rng: Random, v: Var, i: u32, general: bool) Writer.Error!void {
    assert(v.kind == .function);
    assert(v.len >= 1);
    const lo = int(v.lo);
    const hi = int(v.hi);
    switch (v.mode) {
        .saturate => if (general) {
            try w.print(
                "\\E k \\in DOMAIN v{d} : v{d}[k] < {f} /\\ v{d}' = [v{d} EXCEPT ![k] = @ + 1]",
                .{ i, i, hi, i, i },
            );
        } else {
            try w.print(
                "\\E k \\in 1..{d} : v{d}[k] < {f} /\\ v{d}' = [v{d} EXCEPT ![k] = @ + 1]",
                .{ v.len, i, hi, i, i },
            );
        },
        .except_noop => if (rng.boolean()) {
            try w.print("v{d}' = [v{d} EXCEPT ![{d}] = @ + 1]", .{ i, i, v.len + 2 });
        } else {
            try w.print(
                "v{d}' = [v{d} EXCEPT ![0] = {f}, ![1] = IF @ = {f} THEN {f} ELSE @ + 1]",
                .{ i, i, hi, hi, lo },
            );
        },
        else => try w.print(
            "\\E k \\in 1..{d} : v{d}' = [v{d} EXCEPT ![k] = IF @ = {f} THEN {f} ELSE @ + 1]",
            .{ v.len, i, i, hi, lo },
        ),
    }
}

fn step_sequence(w: *Writer, rng: Random, v: Var, i: u32, general: bool) Writer.Error!void {
    assert(v.kind == .sequence);
    assert(v.len >= 1);
    const lo = int(v.lo);
    const hi = int(v.hi);
    if (v.mode == .saturate) return w.print("Len(v{d}) < {d} /\\ v{d}' = Append(v{d}, {f})", .{
        i, v.len, i, i, lo,
    });
    if (!general) return w.print(
        "Len(v{d}) < {d} /\\ \\E x \\in {f}..{f} : v{d}' = Append(v{d}, x)",
        .{ i, v.len, lo, hi, i, i },
    );
    if (rng.boolean()) return w.print(
        "(Len(v{d}) < {d} /\\ \\E x \\in {f}..{f} : v{d}' = Append(v{d}, x))" ++
            " \\/ (Len(v{d}) > 0 /\\ v{d}' = Tail(v{d}))",
        .{ i, v.len, lo, hi, i, i, i, i, i },
    );
    return w.print(
        "(Len(v{d}) > 0 /\\ v{d}' = [v{d} EXCEPT ![Len(v{d})] = IF @ = {f} THEN {f} ELSE @ + 1])" ++
            " \\/ (Len(v{d}) < {d} /\\ v{d}' = v{d} \\o <<{f}>>)",
        .{ i, i, i, i, hi, lo, i, v.len, i, i, lo },
    );
}

/// A random parenthesized state predicate over one or two variables. Without `bare` it is never
/// a lone atom, so invariants and constraints usually hold on the initial states.
fn write_pred(w: *Writer, rng: Random, plan: *const Plan, bare: bool) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.count <= vars_max);
    const a = rng.uintLessThan(u32, plan.count);
    const b = rng.uintLessThan(u32, plan.count);
    const shape = rng.uintLessThan(u8, 5);
    if (shape == 0 and bare) return write_atom(w, rng, plan, a);
    if (shape == 0) return write_pred_implies(w, rng, plan, a, b);
    const parts = [4][3][]const u8{
        .{ "~(", " /\\ ", ")" },
        .{ "(", " => ", ")" },
        .{ "(IF ", " THEN ", " ELSE " },
        .{ "(LET p == ", " IN p \\/ ", ")" },
    };
    const part = parts[shape - 1];
    try w.writeAll(part[0]);
    try write_atom(w, rng, plan, a);
    try w.writeAll(part[1]);
    try write_atom(w, rng, plan, b);
    try w.writeAll(part[2]);
    if (shape == 3) {
        try w.writeAll("~");
        try write_atom(w, rng, plan, a);
        try w.writeAll(")");
    }
}

/// `(a => b)` with `b` over the same variable, so it often has bite but rarely fails at once.
fn write_pred_implies(w: *Writer, rng: Random, plan: *const Plan, a: u32, b: u32) !void {
    assert(a < plan.count);
    assert(b < plan.count);
    try w.writeAll("(");
    try write_atom(w, rng, plan, b);
    try w.writeAll(" => ");
    try write_atom(w, rng, plan, a);
    try w.writeAll(")");
}

fn write_atom(w: *Writer, rng: Random, plan: *const Plan, i: u32) Writer.Error!void {
    assert(i < plan.count);
    const v = plan.vars[i];
    assert(v.lo < v.hi);
    try w.writeAll("(");
    switch (v.kind) {
        .boolean => try w.print("{s}v{d}", .{ if (rng.boolean()) "~" else "", i }),
        .integer => {
            const ops = [_][]const u8{ "=", "/=", "<=", ">=" };
            const op = ops[rng.uintLessThan(usize, ops.len)];
            const c = int(rng.intRangeAtMost(i32, v.lo, v.hi));
            try w.print("v{d} {s} {f}", .{ i, op, c });
        },
        .enumeration => try w.print("v{d} = \"e{d}\"", .{ i, rng.intRangeAtMost(i32, 0, v.hi) }),
        .subset => if (rng.boolean()) {
            try w.print("{d} \\in v{d}", .{ rng.intRangeAtMost(u8, 1, v.len), i });
        } else {
            try w.print("Cardinality(v{d}) >= {d}", .{ i, rng.intRangeAtMost(u8, 0, v.len) });
        },
        .function => try atom_function(w, rng, v, i),
        .sequence => if (rng.boolean()) {
            try w.print("Len(v{d}) = {d}", .{ i, rng.intRangeAtMost(u8, 0, v.len) });
        } else {
            const c = int(rng.intRangeAtMost(i32, v.lo, v.hi));
            try w.print("Len(v{d}) > 0 /\\ Head(v{d}) = {f}", .{ i, i, c });
        },
    }
    try w.writeAll(")");
}

fn atom_function(w: *Writer, rng: Random, v: Var, i: u32) Writer.Error!void {
    assert(v.kind == .function);
    assert(v.len >= 1);
    const c = int(rng.intRangeAtMost(i32, v.lo, v.hi));
    switch (rng.uintLessThan(u8, 3)) {
        0 => try w.print("v{d}[{d}] = {f}", .{ i, rng.intRangeAtMost(u8, 1, v.len), c }),
        1 => try w.print("\\A k \\in 1..{d} : v{d}[k] <= {f}", .{ v.len, i, c }),
        else => try w.print("\\E k \\in DOMAIN v{d} : v{d}[k] = {f}", .{ i, i, c }),
    }
}

fn write_cfg(w: *Writer, plan: *const Plan) Writer.Error!void {
    assert(plan.count >= 1);
    assert(plan.cons != .trap or plan.inv == .reach);
    try w.writeAll(if (plan.live) "SPECIFICATION Spec\n" else "INIT Init\nNEXT Next\n");
    try w.writeAll("INVARIANT TypeOK\n");
    if (plan.inv != .none) try w.writeAll("INVARIANT Inv\n");
    if (plan.cons != .none) try w.writeAll("CONSTRAINT Cons\n");
    if (plan.live) try w.writeAll("PROPERTY Prop\n");
    switch (plan.deadlock) {
        .default => {},
        .on => try w.writeAll("CHECK_DEADLOCK TRUE\n"),
        .off => try w.writeAll("CHECK_DEADLOCK FALSE\n"),
    }
}

// ==================================================================== oracles

/// What one engine run reported, copied out so the result can be freed at once.
pub const Observed = struct {
    status: CheckStatus = .ok,
    exit_code: u8 = 0,
    generated: u64 = 0,
    distinct: u64 = 0,
    depth: u32 = 0,
    used_bitpack: bool = false,
    tier_mismatch: bool = false,
    message: [message_capacity]u8 = undefined,
    message_len: usize = 0,

    fn text(o: *const Observed) []const u8 {
        assert(o.message_len <= message_capacity);
        assert(o.status != .ok or o.distinct <= o.generated);
        return o.message[0..o.message_len];
    }
};

fn same_counts(a: *const Observed, b: *const Observed) bool {
    assert(a.status == b.status);
    assert(a.distinct <= a.generated or a.status != .ok);
    return a.generated == b.generated and a.distinct == b.distinct and a.depth == b.depth;
}

fn observe(
    gpa: Allocator,
    io: std.Io,
    case: *const Case,
    workers: u32,
    tier: types.TierMode,
) Observed {
    assert(workers >= 1);
    assert(case.tla.len > 0 and case.cfg.len > 0);
    const opts: types.CheckOptions = .{ .workers = workers, .tier_mode = tier };
    var out = pipeline.check_buffers_outcome(gpa, io, case.tla, case.cfg, opts);
    defer out.result.deinit(gpa);
    const r = &out.result;
    var o: Observed = .{
        .status = r.status,
        .exit_code = r.exit_code(),
        .generated = r.generated,
        .distinct = r.distinct,
        .depth = r.depth,
        .used_bitpack = r.used_bitpack,
        .tier_mismatch = out.tier_mismatch,
    };
    if (r.message) |m| {
        o.message_len = @min(m.len, message_capacity);
        @memcpy(o.message[0..o.message_len], m[0..o.message_len]);
    }
    return o;
}

/// Where Java TLC lives and where its sampled cases are written.
pub const Tlc = struct {
    path: []const u8,
    work_dir: []const u8,
};

pub const TlcObserved = struct {
    exit_code: u8,
    /// TLC prints no counts when an initial state violates an invariant.
    initial_violation: bool = false,
    generated: ?u64 = null,
    distinct: ?u64 = null,
    depth: ?u32 = null,
};

pub const Verdict = struct {
    /// Why the case failed, or null when every oracle agreed.
    failure: ?[]const u8 = null,
    compare_w1: Observed,
    compare_w4: Observed,
    auto_w1: Observed,
    tlc: ?TlcObserved = null,
};

/// Checks one case against every oracle; errors are infrastructure failures (Java TLC).
pub fn check_case(gpa: Allocator, io: std.Io, case: *const Case, tlc: ?*const Tlc) !Verdict {
    assert(case.tla.len > 0);
    assert(case.bits <= packed_bits_max);
    var v: Verdict = .{
        .compare_w1 = observe(gpa, io, case, 1, .compare_tiers),
        .compare_w4 = observe(gpa, io, case, 4, .compare_tiers),
        .auto_w1 = observe(gpa, io, case, 1, .auto),
    };
    v.failure = engine_failure(case, &v);
    if (v.failure != null) return v;
    if (tlc) |t| {
        v.tlc = try run_tlc(gpa, io, t, case);
        v.failure = tlc_failure(&v);
        // A failing case keeps its directory for replay; `print_failure` names it.
        if (v.failure == null) try delete_case_dir(io, t, case);
    }
    return v;
}

fn engine_failure(case: *const Case, v: *const Verdict) ?[]const u8 {
    const a = &v.compare_w1;
    const b = &v.compare_w4;
    const c = &v.auto_w1;
    assert(case.tla.len > 0);
    assert(a.message_len <= message_capacity);
    if (a.tier_mismatch or b.tier_mismatch) return "the packed JIT and general tiers disagree";
    switch (a.status) {
        .ok, .invariant, .deadlock, .property => {},
        else => return "the engine failed on a valid generated spec",
    }
    if (a.status != b.status) return "workers=1 and workers=4 disagree on the verdict";
    if (a.status == .ok and !same_counts(a, b)) return "workers=1 and workers=4 disagree on counts";
    if (a.status != c.status) return "compare and auto tiers disagree on the verdict";
    if (!same_counts(a, c)) return "compare and auto tiers disagree on counts";
    if (case.expect) |e| {
        if (a.status != e) return "the verdict differs from the generator's known verdict";
    }
    return null;
}

fn tlc_failure(v: *const Verdict) ?[]const u8 {
    const t = v.tlc.?;
    const a = &v.compare_w1;
    assert(v.failure == null);
    assert(a.message_len <= message_capacity);
    if (t.exit_code != a.exit_code) return "the exit code differs from Java TLC";
    if (t.initial_violation) {
        if (a.status != .invariant or a.depth != 1) return "Java TLC failed an initial state";
        return null;
    }
    if (t.generated == null or t.distinct == null) return "Java TLC printed no state counts";
    if (t.depth == null) return "Java TLC printed no search depth";
    if (t.generated.? != a.generated) return "generated states differ from Java TLC";
    if (t.distinct.? != a.distinct) return "distinct states differ from Java TLC";
    if (t.depth.? != a.depth) return "the search depth differs from Java TLC";
    return null;
}

fn run_tlc(gpa: Allocator, io: std.Io, tlc: *const Tlc, case: *const Case) !TlcObserved {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    return run_tlc_raw(gpa, io, tlc, case.seed, case.tla, case.cfg);
}

fn run_tlc_raw(
    gpa: Allocator,
    io: std.Io,
    tlc: *const Tlc,
    seed: u64,
    tla: []const u8,
    cfg: []const u8,
) !TlcObserved {
    assert(std.fs.path.isAbsolute(tlc.path));
    assert(std.fs.path.isAbsolute(tlc.work_dir));
    assert(tla.len > 0 and cfg.len > 0);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&path_buf, "{s}/case-{d}", .{ tlc.work_dir, seed });
    const cwd = std.Io.Dir.cwd();
    try tiger_tla.mem_util.ensure_dir_path(io, dir_path);
    {
        var dir = try cwd.openDir(io, dir_path, .{});
        defer dir.close(io);
        try dir.writeFile(io, .{ .sub_path = module_name ++ ".tla", .data = tla });
        try dir.writeFile(io, .{ .sub_path = module_name ++ ".cfg", .data = cfg });
    }
    const argv = [_][]const u8{
        tlc.path,  "-workers",            "1",                   "-cleanup", "-noGenerateSpecTE",
        "-config", module_name ++ ".cfg", module_name ++ ".tla",
    };
    const run = try std.process.run(gpa, io, .{
        .argv = &argv,
        .cwd = .{ .path = dir_path },
        .stdout_limit = .limited(tlc_output_max),
        .stderr_limit = .limited(tlc_output_max),
        .timeout = .{ .duration = .{
            .raw = .fromSeconds(tlc_timeout_s),
            .clock = .awake,
        } },
    });
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);
    const code: u8 = switch (run.term) {
        .exited => |c| c,
        else => return error.TlcTerminatedAbnormally,
    };
    var out: TlcObserved = .{ .exit_code = code };
    parse_tlc(run.stdout, &out);
    return out;
}

fn delete_case_dir(io: std.Io, tlc: *const Tlc, case: *const Case) !void {
    assert(case.tla.len > 0);
    assert(std.fs.path.isAbsolute(tlc.work_dir));
    try delete_case_dir_seed(io, tlc, case.seed);
}

fn delete_case_dir_seed(io: std.Io, tlc: *const Tlc, seed: u64) !void {
    assert(std.fs.path.isAbsolute(tlc.work_dir));
    assert(tlc.work_dir.len > 0);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&path_buf, "{s}/case-{d}", .{ tlc.work_dir, seed });
    try std.Io.Dir.cwd().deleteTree(io, dir_path);
}

const depth_prefix = "The depth of the complete state graph search is ";

/// Reads the final state counts and the depth from TLC's standard output.
fn parse_tlc(stdout: []const u8, out: *TlcObserved) void {
    assert(out.generated == null);
    assert(out.depth == null);
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len > 0 and std.ascii.isDigit(line[0])) parse_counts(line, out);
        if (std.mem.indexOf(u8, line, " is violated by the initial state") != null) {
            out.initial_violation = true;
        }
        if (std.mem.startsWith(u8, line, depth_prefix)) {
            const rest = std.mem.trimEnd(u8, line[depth_prefix.len..], ".");
            out.depth = std.fmt.parseUnsigned(u32, rest, 10) catch null;
        }
    }
}

/// `<generated> states generated, <distinct> distinct states found, ...`
fn parse_counts(line: []const u8, out: *TlcObserved) void {
    assert(line.len > 0);
    assert(std.ascii.isDigit(line[0]));
    const generated_tag = " states generated, ";
    const at = std.mem.indexOf(u8, line, generated_tag) orelse return;
    const rest = line[at + generated_tag.len ..];
    const end = std.mem.indexOf(u8, rest, " distinct states found") orelse return;
    out.generated = std.fmt.parseUnsigned(u64, line[0..at], 10) catch null;
    out.distinct = std.fmt.parseUnsigned(u64, rest[0..end], 10) catch null;
}

// ==================================================================== reporting

pub const Stats = struct {
    cases: u32 = 0,
    families: [family_count]u32 = @splat(0),
    statuses: [status_count]u32 = @splat(0),
    bitpack: u32 = 0,
    wide: u32 = 0,
    /// Bitpack-accepted cases with layouts in 128..255, 256..383 and 384..511 bits.
    wide_packed: [3]u32 = @splat(0),
    widest_packed: u32 = 0,
    expected: u32 = 0,
    live_ok: u32 = 0,
    tlc: u32 = 0,
    distinct: u64 = 0,

    fn record(stats: *Stats, case: *const Case, v: *const Verdict) void {
        assert(v.failure == null);
        assert(case.bits <= packed_bits_max);
        const a = &v.compare_w1;
        stats.cases += 1;
        stats.families[@backingInt(case.family)] += 1;
        stats.statuses[@backingInt(a.status)] += 1;
        stats.distinct += a.distinct;
        if (case.expect != null) stats.expected += 1;
        if (v.tlc != null) stats.tlc += 1;
        if (case.family == .liveness and a.status == .ok) stats.live_ok += 1;
        if (case.bits >= wide_bits_min) stats.wide += 1;
        if (!a.used_bitpack) return;
        stats.bitpack += 1;
        if (case.bits < wide_bits_min) return;
        stats.wide_packed[(case.bits - wide_bits_min) / 128] += 1;
        stats.widest_packed = @max(stats.widest_packed, case.bits);
    }

    fn wide_packed_total(stats: *const Stats) u32 {
        const total = stats.wide_packed[0] + stats.wide_packed[1] + stats.wide_packed[2];
        assert(total <= stats.bitpack);
        assert(total <= stats.wide);
        return total;
    }
};

fn print_observed(w: *Writer, label: []const u8, o: *const Observed) Writer.Error!void {
    assert(label.len > 0);
    assert(o.message_len <= message_capacity);
    try w.print("  {s}: {s} (exit {d}), {d} generated, {d} distinct, depth {d}, bitpack {}", .{
        label,      o.status.label(), o.exit_code,    o.generated,
        o.distinct, o.depth,          o.used_bitpack,
    });
    if (o.tier_mismatch) try w.writeAll(", TIER MISMATCH");
    try w.writeAll("\n");
    if (o.message_len > 0) try w.print("    message: {s}\n", .{o.text()});
}

fn print_failure(w: *Writer, case: *const Case, v: *const Verdict, why: []const u8) !void {
    assert(why.len > 0);
    assert(case.tla.len > 0);
    try w.print("\nFUZZ FAILURE: {s}\n", .{why});
    try w.print("  case seed {d}, family {s}, {d} variables, {d} layout bits", .{
        case.seed, @tagName(case.family), case.vars, case.bits,
    });
    if (case.expect) |e| try w.print(", expected {s}", .{e.label()});
    try w.print("\n  replay: zig build fuzz -- --seed {d} --iters 1 --family {s}\n", .{
        case.seed, @tagName(case.family),
    });
    try print_observed(w, "compare w=1", &v.compare_w1);
    try print_observed(w, "compare w=4", &v.compare_w4);
    try print_observed(w, "auto    w=1", &v.auto_w1);
    if (v.tlc) |t| {
        try w.print("  java TLC: exit {d}, {?d} generated, {?d} distinct, depth {?d}\n", .{
            t.exit_code, t.generated, t.distinct, t.depth,
        });
        try w.writeAll("  java TLC input kept in the --work-dir case-<seed> directory\n");
    }
    try w.print("--- {s}.tla ---\n{s}--- {s}.cfg ---\n{s}---\n", .{
        module_name, case.tla, module_name, case.cfg,
    });
}

fn print_case(w: *Writer, case: *const Case, v: *const Verdict) Writer.Error!void {
    const a = &v.compare_w1;
    assert(v.failure == null);
    assert(case.vars >= 1);
    try w.print("case {d} {s} vars={d} bits={d}: {s} {d}/{d}/depth {d} bitpack={}{s}\n", .{
        case.seed,
        @tagName(case.family),
        case.vars,
        case.bits,
        a.status.label(),
        a.generated,
        a.distinct,
        a.depth,
        a.used_bitpack,
        if (v.tlc != null) " tlc=match" else "",
    });
}

fn print_summary(w: *Writer, config: *const Config, stats: *const Stats) Writer.Error!void {
    assert(stats.cases == config.iters);
    assert(stats.bitpack <= stats.cases);
    try w.print("fuzz: {d} cases from seed {d}: 0 mismatches, 0 leaks\n", .{
        stats.cases, config.seed,
    });
    try w.writeAll("  families:");
    for (stats.families, 0..) |n, f| {
        try w.print(" {s} {d}", .{ @tagName(@as(Family, @fromBackingInt(@intCast(f)))), n });
    }
    try w.writeAll("\n  verdicts:");
    for (stats.statuses, 0..) |n, s| {
        if (n > 0) {
            const st: CheckStatus = @fromBackingInt(@intCast(s));
            try w.print(" {s} {d}", .{ st.label(), n });
        }
    }
    try w.print("\n  bitpack accepted {d} cases; {d} of {d} >127-bit layouts packed ", .{
        stats.bitpack, stats.wide_packed_total(), stats.wide,
    });
    try w.print("(128-255: {d}, 256-383: {d}, 384-511: {d}), widest {d} bits\n", .{
        stats.wide_packed[0], stats.wide_packed[1], stats.wide_packed[2], stats.widest_packed,
    });
    try w.print("  known verdicts confirmed: {d}; passing liveness cases: {d}; distinct {d}\n", .{
        stats.expected, stats.live_ok, stats.distinct,
    });
    if (config.tlc_path) |p| try w.print("  java TLC ({s}): {d} cases matched exactly\n", .{
        p, stats.tlc,
    });
}

// ==================================================================== Mode B (--por) fuzzing

const por_actors_max: usize = 4;
const por_invs_max: usize = 3;

const PorActorMode = enum(u8) {
    saturate,
    cycle,
    bidir,
    nondet_stop,
    cycle_escape,
};

const PorShareMode = enum(u8) {
    none,
    guard_sh,
    write_sh,
};

const PorActor = struct {
    hi: u8 = 2,
    mode: PorActorMode = .saturate,
    share: PorShareMode = .none,
    guard_val: u8 = 0,
};

const PorModelPlan = struct {
    n_actors: u8 = 2,
    actors: [por_actors_max]PorActor = undefined,
    has_shared: bool = false,
    shared_hi: u8 = 2,
    shared_cycles: bool = false,
    has_pc: bool = false,
    pc_slots: u8 = 2,
    pc_hi: u8 = 2,
    pc_cycle_mask: u8 = 0,
    pc_dynamic: bool = false,
    pc_coupled: bool = false,
    has_halt: bool = false,
    cross_guard: bool = false,
    n_invs: u8 = 2,
    inv_kinds: [por_invs_max]u8 = .{ 0, 1, 2 },
};

const PorCase = struct {
    seed: u64,
    n_invs: u8,
    tla: []const u8,
};

fn plan_por_model(rng: Random) PorModelPlan {
    var p: PorModelPlan = .{};
    p.has_pc = rng.uintLessThan(u8, 3) == 0;
    p.has_shared = rng.boolean();
    p.shared_hi = rng.intRangeAtMost(u8, 1, 2);
    p.shared_cycles = rng.boolean();
    p.has_halt = rng.uintLessThan(u8, 5) == 0;
    p.n_actors = if (p.has_pc) rng.intRangeAtMost(u8, 1, 2) else rng.intRangeAtMost(u8, 2, 3);
    p.pc_slots = if (p.n_actors >= 2) 2 else rng.intRangeAtMost(u8, 2, 3);
    p.pc_hi = if (p.pc_slots >= 3) 1 else rng.intRangeAtMost(u8, 1, 2);
    p.pc_cycle_mask = rng.uintLessThan(u8, 8);
    p.pc_dynamic = p.has_pc and rng.uintLessThan(u8, 6) == 0;
    p.pc_coupled = p.has_pc and !p.pc_dynamic and rng.uintLessThan(u8, 5) == 0;
    p.cross_guard = p.n_actors >= 2 and rng.uintLessThan(u8, 4) == 0;
    for (0..p.n_actors) |i| {
        const hi: u8 = if (p.has_pc or p.has_shared) 2 else rng.intRangeAtMost(u8, 2, 3);
        const share: PorShareMode = if (!p.has_shared)
            .none
        else if (i == 0)
            (if (rng.uintLessThan(u8, 3) == 0) .guard_sh else .write_sh)
        else switch (rng.uintLessThan(u8, 5)) {
            0 => .write_sh,
            1 => .guard_sh,
            else => .none,
        };
        p.actors[i] = .{
            .hi = hi,
            .mode = rng.enumValue(PorActorMode),
            .share = share,
            .guard_val = rng.intRangeAtMost(u8, 0, p.shared_hi),
        };
    }
    p.n_invs = rng.intRangeAtMost(u8, 1, por_invs_max);
    for (0..p.n_invs) |k| p.inv_kinds[k] = rng.uintLessThan(u8, 6);
    assert(p.n_actors >= 1 and p.n_actors <= por_actors_max);
    assert(p.n_invs >= 1 and p.n_invs <= por_invs_max);
    return p;
}

fn write_por_vars_decl(w: *Writer, p: *const PorModelPlan) Writer.Error!void {
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    try w.writeAll("VARIABLES ");
    var first = true;
    for (0..p.n_actors) |i| {
        if (!first) try w.writeAll(", ");
        try w.print("a{d}", .{i});
        first = false;
    }
    if (p.has_shared) try w.writeAll(", sh");
    if (p.has_pc) try w.writeAll(", pc");
    try w.writeAll("\nvars == <<");
    first = true;
    for (0..p.n_actors) |i| {
        if (!first) try w.writeAll(", ");
        try w.print("a{d}", .{i});
        first = false;
    }
    if (p.has_shared) try w.writeAll(", sh");
    if (p.has_pc) try w.writeAll(", pc");
    try w.writeAll(">>\n\n");
}

fn write_por_unchanged(
    w: *Writer,
    p: *const PorModelPlan,
    skip_actor: ?usize,
    skip_sh: bool,
    skip_pc: bool,
) Writer.Error!void {
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    var count: u32 = 0;
    for (0..p.n_actors) |i| {
        if (skip_actor != null and skip_actor.? == i) continue;
        count += 1;
    }
    if (p.has_shared and !skip_sh) count += 1;
    if (p.has_pc and !skip_pc) count += 1;
    if (count == 0) return;
    try w.writeAll("    /\\ UNCHANGED <<");
    var written: u32 = 0;
    for (0..p.n_actors) |i| {
        if (skip_actor != null and skip_actor.? == i) continue;
        if (written > 0) try w.writeAll(", ");
        try w.print("a{d}", .{i});
        written += 1;
    }
    if (p.has_shared and !skip_sh) {
        if (written > 0) try w.writeAll(", ");
        try w.writeAll("sh");
        written += 1;
    }
    if (p.has_pc and !skip_pc) {
        if (written > 0) try w.writeAll(", ");
        try w.writeAll("pc");
    }
    try w.writeAll(">>\n");
}

fn write_por_actor_step(w: *Writer, i: usize, a: PorActor) Writer.Error!void {
    assert(i < por_actors_max);
    assert(a.hi >= 1);
    switch (a.mode) {
        .saturate => try w.print("a{d} < {d} /\\ a{d}' = a{d} + 1", .{ i, a.hi, i, i }),
        .cycle => try w.print("a{d}' = (a{d} + 1) % {d}", .{ i, i, a.hi + 1 }),
        .bidir => try w.print(
            "\\E d \\in {{-1, 1}} : a{d} + d \\in 0..{d} /\\ a{d}' = a{d} + d",
            .{ i, a.hi, i, i },
        ),
        .nondet_stop => try w.print("a{d} = 0 /\\ a{d}' \\in 1..{d}", .{ i, i, a.hi }),
        .cycle_escape => try w.print(
            "(a{d} < {d} /\\ a{d}' = (a{d} + 1) % {d}) \\/ (a{d} = {d} /\\ a{d}' = {d})",
            .{ i, a.hi, i, i, a.hi, i, a.hi - 1, i, a.hi },
        ),
    }
}

fn write_por_actions(w: *Writer, p: *const PorModelPlan) Writer.Error!u32 {
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    var act_count: u32 = 0;
    for (0..p.n_actors) |i| {
        const a = p.actors[i];
        try w.print("Act{d} ==\n", .{act_count});
        if (p.cross_guard and i == 1) try w.writeAll("    /\\ a0 >= 1\n");
        if (a.share == .guard_sh) try w.print("    /\\ sh = {d}\n", .{a.guard_val});
        try w.writeAll("    /\\ ");
        try write_por_actor_step(w, i, a);
        try w.writeAll("\n");
        if (a.share == .write_sh) {
            if (p.shared_cycles) {
                try w.print("    /\\ sh' = (sh + 1) % {d}\n", .{p.shared_hi + 1});
            } else {
                try w.print("    /\\ sh < {d} /\\ sh' = sh + 1\n", .{p.shared_hi});
            }
        }
        try write_por_unchanged(w, p, i, a.share == .write_sh, false);
        try w.writeAll("\n");
        act_count += 1;
    }
    if (p.has_pc) act_count += try write_por_pc_actions(w, p, act_count);
    if (p.has_halt) {
        if (p.has_pc) {
            try w.print(
                "Act{d} == (\\A k \\in 1..{d} : pc[k] = {d}) /\\ UNCHANGED vars\n\n",
                .{ act_count, p.pc_slots, p.pc_hi },
            );
        } else if (p.n_actors >= 2) {
            try w.print(
                "Act{d} == a0 = {d} /\\ a1 = {d} /\\ UNCHANGED vars\n\n",
                .{ act_count, p.actors[0].hi, p.actors[1].hi },
            );
        } else {
            try w.print("Act{d} == UNCHANGED vars\n\n", .{act_count});
        }
        act_count += 1;
    }
    return act_count;
}

fn write_por_pc_actions(w: *Writer, p: *const PorModelPlan, base: u32) Writer.Error!u32 {
    assert(p.has_pc);
    assert(p.pc_slots >= 2 and p.pc_slots <= 3);
    var added: u32 = 0;
    var s: u8 = 1;
    while (s <= p.pc_slots) : (s += 1) {
        try w.print("Act{d} ==\n", .{base + added});
        const cyc = ((p.pc_cycle_mask >> @intCast(s - 1)) & 1) != 0;
        if (cyc) {
            try w.print(
                "    /\\ pc' = [pc EXCEPT ![{d}] = IF @ = {d} THEN 0 ELSE @ + 1]\n",
                .{ s, p.pc_hi },
            );
        } else {
            try w.print(
                "    /\\ pc[{d}] < {d} /\\ pc' = [pc EXCEPT ![{d}] = @ + 1]\n",
                .{ s, p.pc_hi, s },
            );
        }
        try write_por_unchanged(w, p, null, false, true);
        try w.writeAll("\n");
        added += 1;
    }
    if (p.pc_coupled) {
        try w.print(
            "Act{d} ==\n    /\\ pc[1] = 1 /\\ pc[2] < {d}\n" ++
                "    /\\ pc' = [pc EXCEPT ![1] = 0, ![2] = @ + 1]\n",
            .{ base + added, p.pc_hi },
        );
        try write_por_unchanged(w, p, null, false, true);
        try w.writeAll("\n");
        added += 1;
    } else if (p.pc_dynamic) {
        if (p.has_shared) {
            try w.print(
                "Act{d} ==\n    /\\ LET k == (sh % {d}) + 1 IN pc[k] = 0 /\\ " ++
                    "pc' = [pc EXCEPT ![k] = 1]\n",
                .{ base + added, p.pc_slots },
            );
        } else {
            try w.print(
                "Act{d} ==\n    /\\ \\E k \\in 1..{d} : pc[k] = 0 /\\ " ++
                    "pc' = [pc EXCEPT ![k] = 1]\n",
                .{ base + added, p.pc_slots },
            );
        }
        try write_por_unchanged(w, p, null, false, true);
        try w.writeAll("\n");
        added += 1;
    }
    return added;
}

fn write_por_invariants(w: *Writer, rng: Random, p: *const PorModelPlan) Writer.Error!void {
    assert(p.n_invs >= 1 and p.n_invs <= por_invs_max);
    assert(p.n_actors >= 1);
    for (0..p.n_invs) |k| {
        const idx = rng.uintLessThan(u8, p.n_actors);
        const lim = rng.intRangeAtMost(u8, 1, p.actors[idx].hi);
        try w.print("Inv{d} == ", .{k});
        switch (p.inv_kinds[k]) {
            0 => try w.print("a{d} < {d}", .{ idx, lim }),
            1 => try w.print("a{d} <= {d}", .{ idx, p.actors[idx].hi }),
            2 => if (p.has_shared)
                try w.print("sh < {d}", .{rng.intRangeAtMost(u8, 1, p.shared_hi)})
            else
                try w.print("a{d} /= {d}", .{ idx, lim }),
            3 => if (p.has_pc)
                try w.print("pc[{d}] < {d}", .{
                    rng.intRangeAtMost(u8, 1, p.pc_slots),
                    rng.intRangeAtMost(u8, 1, p.pc_hi),
                })
            else if (p.n_actors >= 2)
                try w.print("~(a0 = {d} /\\ a1 = {d})", .{ p.actors[0].hi, p.actors[1].hi })
            else
                try w.print("a0 < {d}", .{p.actors[0].hi}),
            4 => if (p.has_shared)
                try w.print("~(a0 = {d} /\\ sh = {d})", .{ p.actors[0].hi, p.shared_hi })
            else
                try w.print("a0 <= {d}", .{p.actors[0].hi}),
            else => {
                for (0..p.n_actors) |j| {
                    if (j > 0) try w.writeAll(" /\\ ");
                    try w.print("a{d} >= 0", .{j});
                }
            },
        }
        try w.writeAll("\n");
    }
}

fn generate_por_case(bufs: *Buffers, seed: u64) Writer.Error!PorCase {
    assert(bufs.tla.len == tla_capacity);
    var prng = std.Random.DefaultPrng.init(seed ^ 0x9E37_79B9_7F4A_7C15);
    const rng = prng.random();
    const p = plan_por_model(rng);
    var w: Writer = .fixed(&bufs.tla);
    try w.print("---- MODULE {s} ----\nEXTENDS Integers\n\n", .{module_name});
    try write_por_vars_decl(&w, &p);
    try w.writeAll("Init ==\n");
    for (0..p.n_actors) |i| try w.print("    /\\ a{d} = 0\n", .{i});
    if (p.has_shared) try w.writeAll("    /\\ sh = 0\n");
    if (p.has_pc) try w.print("    /\\ pc = [k \\in 1..{d} |-> 0]\n", .{p.pc_slots});
    try w.writeAll("\n");
    const n_acts = try write_por_actions(&w, &p);
    assert(n_acts >= 2);
    try w.writeAll("Next ==\n");
    for (0..n_acts) |a| try w.print("    \\/ Act{d}\n", .{a});
    try w.writeAll("\n");
    try write_por_invariants(&w, rng, &p);
    try w.writeAll("\n====\n");
    return .{ .seed = seed, .n_invs = p.n_invs, .tla = w.buffered() };
}

const PorFuzzStats = struct {
    cases: u32 = 0,
    checks: u32 = 0,
    active_checks: u32 = 0,
    fallback_checks: u32 = 0,
    reduced_checks: u32 = 0,
    ok_checks: u32 = 0,
    deadlock_checks: u32 = 0,
    inv_checks: u32 = 0,
    parallel_checks: u32 = 0,
    sum_log_ratio: f64 = 0,
    max_ratio: f64 = 1.0,
    ratios: std.ArrayList(f64) = .empty,

    fn deinit(self: *PorFuzzStats, gpa: Allocator) void {
        assert(self.active_checks + self.fallback_checks == self.checks);
        assert(self.reduced_checks <= self.active_checks);
        self.ratios.deinit(gpa);
    }

    fn record_pair(
        self: *PorFuzzStats,
        gpa: Allocator,
        a: *const types.CheckResult,
        b: *const types.CheckResult,
    ) !void {
        assert(a.status == b.status);
        assert(a.status != .ok or b.distinct <= a.distinct);
        self.checks += 1;
        switch (a.status) {
            .ok => self.ok_checks += 1,
            .deadlock => self.deadlock_checks += 1,
            .invariant => self.inv_checks += 1,
            else => {},
        }
        if (!b.por_active) {
            self.fallback_checks += 1;
            return;
        }
        self.active_checks += 1;
        if (a.status == .ok and a.distinct > 0 and b.distinct > 0) {
            const ratio = @as(f64, @floatFromInt(a.distinct)) / @as(f64, @floatFromInt(b.distinct));
            if (b.distinct < a.distinct) self.reduced_checks += 1;
            self.sum_log_ratio += @log(ratio);
            if (ratio > self.max_ratio) self.max_ratio = ratio;
            try self.ratios.append(gpa, ratio);
        }
    }
};

fn compare_por_cfg(
    gpa: Allocator,
    io: std.Io,
    tla: []const u8,
    cfg: []const u8,
    check_parallel: bool,
    stats: *PorFuzzStats,
    stats_gpa: Allocator,
) !?[]const u8 {
    assert(tla.len > 0 and cfg.len > 0);
    assert(stats.active_checks <= stats.checks);
    var a = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
        .por = false,
    });
    defer a.deinit(gpa);
    var b = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
        .por = true,
    });
    defer b.deinit(gpa);
    if (a.status != .ok and a.status != .deadlock and a.status != .invariant) {
        return "unexpected Mode A status on generated POR spec";
    }
    if (a.status != b.status) return "Mode B (--por) verdict disagrees with Mode A";
    if (a.status == .ok and b.distinct > a.distinct) {
        return "Mode B (--por) visited more distinct states than Mode A";
    }
    if (check_parallel and b.por_active) {
        var b4 = pipeline.check_buffers(gpa, io, tla, cfg, .{
            .workers = 4,
            .tier_mode = .force_general,
            .por = true,
        });
        defer b4.deinit(gpa);
        stats.parallel_checks += 1;
        if (b4.status != b.status or b4.distinct != b.distinct or
            b4.generated != b.generated or b4.por_ample_commits != b.por_ample_commits)
        {
            return "parallel Mode B (w=4) disagrees with serial Mode B (w=1)";
        }
    }
    try stats.record_pair(stats_gpa, &a, &b);
    return null;
}

fn check_por_case(
    gpa: Allocator,
    io: std.Io,
    case: *const PorCase,
    check_parallel: bool,
    stats: *PorFuzzStats,
    stats_gpa: Allocator,
) !?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.n_invs >= 1 and case.n_invs <= por_invs_max);
    const dl_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK TRUE\n";
    if (try compare_por_cfg(gpa, io, case.tla, dl_cfg, check_parallel, stats, stats_gpa)) |why| {
        return why;
    }
    var cfg_buf: [128]u8 = undefined;
    var k: u8 = 0;
    while (k < case.n_invs) : (k += 1) {
        const inv_cfg = std.fmt.bufPrint(
            &cfg_buf,
            "INIT Init\nNEXT Next\nINVARIANT Inv{d}\nCHECK_DEADLOCK FALSE\n",
            .{k},
        ) catch unreachable;
        if (try compare_por_cfg(gpa, io, case.tla, inv_cfg, false, stats, stats_gpa)) |why| {
            return why;
        }
    }
    return null;
}

fn print_por_summary(w: *Writer, config: *const Config, stats: *PorFuzzStats) Writer.Error!void {
    assert(stats.cases == config.por_iters);
    assert(stats.active_checks + stats.fallback_checks == stats.checks);
    const n_rat = stats.ratios.items.len;
    var geomean: f64 = 1.0;
    var median: f64 = 1.0;
    if (n_rat > 0) {
        geomean = @exp(stats.sum_log_ratio / @as(f64, @floatFromInt(n_rat)));
        std.mem.sort(f64, stats.ratios.items, {}, std.sort.asc(f64));
        median = stats.ratios.items[n_rat / 2];
    }
    try w.print(
        "por-fuzz: {d} cases ({d} property checks) from seed {d}: " ++
            "0 mismatches, 0 false positives, 0 leaks\n",
        .{ stats.cases, stats.checks, config.seed },
    );
    try w.print(
        "  verdicts: ok {d}, deadlock {d}, invariant {d}; parallel w=4 verified: {d}\n",
        .{ stats.ok_checks, stats.deadlock_checks, stats.inv_checks, stats.parallel_checks },
    );
    try w.print(
        "  por active: {d}/{d} checks ({d} strictly reduced, {d} Mode A fallback)\n",
        .{ stats.active_checks, stats.checks, stats.reduced_checks, stats.fallback_checks },
    );
    try w.print(
        "  distinct reduction ratio (active ok, n={d}): geomean {d:.3}x, median {d:.3}x, " ++
            "max {d:.3}x\n",
        .{ n_rat, geomean, median, stats.max_ratio },
    );
}

fn fuzz_por(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
    stats_gpa: Allocator,
) !bool {
    assert(config.por_iters > 0);
    assert(config.por_iters < 1 << 31);
    var stats: PorFuzzStats = .{};
    defer stats.deinit(stats_gpa);
    var index: u32 = 0;
    while (index < config.por_iters) : (index += 1) {
        const case = try generate_por_case(bufs, config.seed +% index);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = try check_por_case(
            debug.allocator(),
            io,
            &case,
            (index % 16) == 0,
            &stats,
            stats_gpa,
        );
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "Mode B (--por) leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nPOR FUZZ FAILURE (seed {d}): {s}\n{s}\n", .{
                case.seed, reason, case.tla,
            });
            return false;
        }
        stats.cases += 1;
    }
    try print_por_summary(out, config, &stats);
    return true;
}

// ==================================================================== Disk-spill VOPR parity

fn check_disk_case(
    gpa: Allocator,
    io: std.Io,
    case: *const Case,
    work_dir: []const u8,
) !?[]const u8 {
    assert(case.tla.len > 0 and work_dir.len > 0);
    var ref = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer ref.deinit(gpa);
    const cwd = std.Io.Dir.cwd();
    for ([_]u32{ 1, 4 }) |w| {
        var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const sdir = try std.fmt.bufPrint(&pbuf, "{s}/disk-{d}-w{d}", .{ work_dir, case.seed, w });
        defer cwd.deleteTree(io, sdir) catch {};
        var res = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
            .workers = w,
            .tier_mode = .force_general,
            .store_dir = sdir,
            .fp_spill_threshold = 16,
        });
        defer res.deinit(gpa);
        if (res.status != ref.status) return "forced-spill -store verdict differs from RAM";
        if (res.generated != ref.generated or res.distinct != ref.distinct or
            res.depth != ref.depth)
        {
            return "forced-spill -store state counts/depth differ from RAM";
        }
        if (ref.trace_text) |rt| {
            const st = res.trace_text orelse return "forced-spill -store missing trace";
            if (!std.mem.eql(u8, rt, st)) return "forced-spill -store trace differs from RAM";
        }
    }
    return null;
}

fn fuzz_disk(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.disk_iters > 0);
    assert(config.disk_iters < 1 << 31);
    const families = [_]Family{ .small, .wide, .negative };
    var index: u32 = 0;
    while (index < config.disk_iters) : (index += 1) {
        const fam = config.family orelse families[index % families.len];
        const case = try generate(bufs, config.seed +% index, fam);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = try check_disk_case(debug.allocator(), io, &case, config.work_dir);
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "forced-spill -store leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nDISK FUZZ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
    }
    try out.print("disk-fuzz: {d} forced-spill -store (w=1,w=4) cases from seed {d}: " ++
        "0 mismatches, 0 leaks\n", .{ config.disk_iters, config.seed });
    return true;
}

// ==================================================================== Mode C (--symbolic) fuzzing

const sym_depth_fuzz: u32 = 16;

const SymFamily = enum(u8) {
    counters,
    transfer,
    record_fcn,
    constraint_trap,
};

const SymCase = struct {
    seed: u64,
    family: SymFamily,
    check_deadlock: bool,
    tla: []const u8,
    cfg: []const u8,
};

const SymFuzzStats = struct {
    cases: u32 = 0,
    ok_proved: u32 = 0,
    ok_bounded: u32 = 0,
    inv_found: u32 = 0,
    dl_found: u32 = 0,
    max_k_proved: u32 = 0,

    fn record(self: *SymFuzzStats, s: *const types.CheckResult) void {
        assert(s.symbolic_active);
        assert(s.status == .ok or s.status == .invariant or s.status == .deadlock);
        self.cases += 1;
        switch (s.status) {
            .ok => {
                if (s.symbolic_proved) {
                    self.ok_proved += 1;
                    self.max_k_proved = @max(self.max_k_proved, s.symbolic_k);
                } else {
                    self.ok_bounded += 1;
                }
            },
            .invariant => self.inv_found += 1,
            .deadlock => self.dl_found += 1,
            else => unreachable,
        }
    }
};

fn generate_sym_case(bufs: *Buffers, seed: u64) Writer.Error!SymCase {
    assert(bufs.tla.len >= 4096 and bufs.cfg.len >= 256);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const n_fam = @typeInfo(SymFamily).@"enum".field_names.len;
    const fam: SymFamily = @fromBackingInt(@intCast(seed % n_fam));
    var tw = Writer.fixed(&bufs.tla);
    var cw = Writer.fixed(&bufs.cfg);
    const check_dl = switch (fam) {
        .counters => try emit_sym_counters(rng, &tw, &cw),
        .transfer => try emit_sym_transfer(rng, &tw, &cw),
        .record_fcn => try emit_sym_record_fcn(rng, &tw, &cw),
        .constraint_trap => try emit_sym_constraint(rng, &tw, &cw),
    };
    assert(tw.end > 0 and cw.end > 0);
    return .{
        .seed = seed,
        .family = fam,
        .check_deadlock = check_dl,
        .tla = tw.buffered(),
        .cfg = cw.buffered(),
    };
}

fn write_check_deadlock(cw: *Writer, check_dl: bool) Writer.Error!void {
    assert(cw.end > 0);
    assert(cw.end <= cw.buffer.len);
    try cw.print("CHECK_DEADLOCK {s}\n", .{if (check_dl) "TRUE" else "FALSE"});
}

/// Closes the spec text and completes the config with `cfg_head` and the deadlock switch.
fn finish_spec(tw: *Writer, cw: *Writer, cfg_head: []const u8, check_dl: bool) Writer.Error!bool {
    assert(tw.end > 0);
    assert(cfg_head.len > 0);
    try tw.writeAll("====\n");
    try cw.writeAll(cfg_head);
    try write_check_deadlock(cw, check_dl);
    return check_dl;
}

fn emit_sym_counters(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0 and cw.end == 0);
    const hi_x = rng.intRangeAtMost(i32, 2, 6);
    const hi_y = rng.intRangeAtMost(i32, 2, 5);
    const saturates = rng.boolean();
    const has_bug = rng.uintLessThan(u8, 3) == 0;
    const check_dl = rng.boolean();
    const bug_target = rng.intRangeAtMost(i32, 0, hi_x);
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers\nVARIABLES x, y, flag, st\n");
    try tw.writeAll("Init == x = 0 /\\ y = 0 /\\ flag = FALSE /\\ st = \"a\"\n");
    if (saturates) {
        try tw.print(
            "StepX == x < {d} /\\ x' = x + 1 /\\ y' = y /\\ flag' = ~flag /\\ st' = st\n",
            .{hi_x},
        );
        try tw.print(
            "StepY == y < {d} /\\ y' = y + 1 /\\ x' = x /\\ flag' = flag /\\ st' = \"b\"\n",
            .{hi_y},
        );
    } else {
        try tw.print(
            "StepX == x' = (x + 1) % {d} /\\ y' = y /\\ flag' = ~flag /\\ st' = st\n",
            .{hi_x + 1},
        );
        try tw.print(
            "StepY == y' = (IF y < {d} THEN y + 1 ELSE 0) /\\ x' = x /\\ flag' = flag /\\ " ++
                "st' = (IF st = \"a\" THEN \"b\" ELSE \"a\")\n",
            .{hi_y},
        );
    }
    try tw.writeAll("Next == StepX \\/ StepY\n");
    if (has_bug) {
        try tw.print("Inv == ~(x = {d} /\\ y = {d})\n", .{ bug_target, @min(hi_y, 2) });
    } else {
        try tw.print(
            "Inv == x >= 0 /\\ x <= {d} /\\ y >= 0 /\\ y <= {d} /\\ st \\in {{\"a\", \"b\"}}\n",
            .{ hi_x, hi_y },
        );
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nINVARIANT Inv\n", check_dl);
}

fn emit_sym_transfer(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0 and cw.end == 0);
    const total = rng.intRangeAtMost(i32, 4, 12);
    const step_cap = rng.intRangeAtMost(i32, 1, @divTrunc(total, 2));
    const has_bug = rng.uintLessThan(u8, 3) == 0;
    const stutter = rng.boolean();
    const check_dl = rng.boolean();
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers\nVARIABLES a, b\n");
    try tw.print("Init == a = {d} /\\ b = 0\n", .{total});
    try tw.print(
        "Transfer(d) == d <= {d} /\\ d <= a /\\ a' = a - d /\\ b' = b + d\n",
        .{step_cap},
    );
    if (stutter) {
        try tw.print(
            "Next == (\\E d \\in 1..{d} : Transfer(d)) \\/ UNCHANGED <<a, b>>\n",
            .{total},
        );
    } else {
        try tw.print("Next == \\E d \\in 1..{d} : Transfer(d)\n", .{total});
    }
    if (has_bug) {
        try tw.print("Inv == b < {d}\n", .{rng.intRangeAtMost(i32, 1, total)});
    } else {
        try tw.print("Inv == a >= 0 /\\ b >= 0 /\\ a + b = {d}\n", .{total});
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nINVARIANT Inv\n", check_dl);
}

fn emit_sym_record_fcn(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0 and cw.end == 0);
    const cap = rng.intRangeAtMost(i32, 2, 4);
    const has_bug = rng.uintLessThan(u8, 3) == 0;
    const check_dl = rng.boolean();
    const bug_sum = rng.intRangeAtMost(i32, 1, cap * 2);
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers, Sequences\nVARIABLES r, f\n");
    try tw.writeAll("Init == r = [c |-> 0, ok |-> TRUE] /\\ f = [i \\in 1..2 |-> 0]\n");
    try tw.print(
        "Bump(i) ==\n" ++
            "    LET nxt == (r.c + 1) % {d}\n" ++
            "    IN /\\ f[i] < {d}\n" ++
            "       /\\ r' = [r EXCEPT !.c = nxt, !.ok = (nxt \\div 2) <= {d}]\n" ++
            "       /\\ f' = [f EXCEPT ![i] = @ + 1]\n",
        .{ cap + 1, cap, cap },
    );
    if (rng.boolean()) {
        try tw.writeAll("Next == (\\E i \\in 1..2 : Bump(i)) \\/ UNCHANGED <<r, f>>\n");
    } else {
        try tw.writeAll("Next == \\E i \\in 1..2 : Bump(i)\n");
    }
    if (has_bug) {
        try tw.print("Inv == f[1] + f[2] < {d}\n", .{bug_sum});
    } else {
        try tw.print(
            "Inv == r.ok /\\ r.c >= 0 /\\ r.c <= {d} /\\ f[1] <= {d} /\\ f[2] <= {d}\n",
            .{ cap, cap, cap },
        );
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nINVARIANT Inv\n", check_dl);
}

fn emit_sym_constraint(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0 and cw.end == 0);
    const bound = rng.intRangeAtMost(i32, 2, 5);
    const trap = rng.boolean();
    const check_dl = rng.boolean();
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers\nVARIABLES x, m\n");
    try tw.writeAll("Init == x = 0 /\\ m = 0\n");
    try tw.print(
        "Next ==\n" ++
            "    \\/ (m = 0 /\\ x' = x + 1 /\\ m' = 0)\n" ++
            "    \\/ (m = 1 /\\ x' = x /\\ m' = 2)\n" ++
            "    \\/ (m = 2 /\\ x' = x /\\ m' = 1)\n" ++
            "    \\/ (m = 2 /\\ x' = x /\\ m' = 3)\n" ++
            "C == x < {d}\n",
        .{bound},
    );
    if (trap) {
        try tw.print("Inv == x < {d} /\\ m # 3\n", .{bound});
    } else {
        try tw.print("Inv == x <= {d} /\\ m # 3\n", .{bound});
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\n", check_dl);
}

fn check_sym_case(
    gpa: Allocator,
    io: std.Io,
    case: *const SymCase,
    stats: *SymFuzzStats,
) ?[]const u8 {
    assert(case.tla.len > 0 and case.cfg.len > 0);
    var ma = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer ma.deinit(gpa);
    var sy = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .symbolic = true,
        .symbolic_depth = sym_depth_fuzz,
    });
    defer sy.deinit(gpa);
    if (ma.status != .ok and ma.status != .invariant and ma.status != .deadlock) {
        return "unexpected Mode A verdict on generated symbolic spec";
    }
    if (!sy.symbolic_active) return "symbolic_active flag not set";
    if (sy.status != .ok and sy.status != .invariant and sy.status != .deadlock) {
        if (sy.message) |m| std.debug.print("  symbolic msg: {s}\n", .{m});
        return "unexpected --symbolic failure on valid symbolic fragment spec";
    }
    if (ma.status == .ok) {
        if (sy.status != .ok) return "--symbolic false counterexample on safe spec";
    } else {
        if (sy.symbolic_proved) return "--symbolic false k-induction proof on buggy spec";
        if (sy.status == .ok and ma.depth <= sym_depth_fuzz) {
            return "--symbolic missed reachable violation within BMC depth";
        }
        // In TLC/Mode A, an invariant failure on a successor of level `d` reports `depth = d`
        // for a `d + 1`-state trace (`k = d`); a deadlock at level `d` reports `depth = d`
        // (`k = d - 1`). Thus BMC's minimum `symbolic_k` must satisfy `symbolic_k <= ma.depth`.
        if (sy.status != .ok and sy.symbolic_k > ma.depth) {
            return "--symbolic counterexample deeper than Mode A BFS shortest depth";
        }
    }
    stats.record(&sy);
    return null;
}

fn fuzz_symbolic(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.symbolic_iters > 0);
    assert(config.symbolic_iters < 1 << 31);
    var stats: SymFuzzStats = .{};
    var index: u32 = 0;
    while (index < config.symbolic_iters) : (index += 1) {
        const case = try generate_sym_case(bufs, config.seed +% index);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = check_sym_case(debug.allocator(), io, &case, &stats);
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "Mode C (--symbolic) leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nSYMBOLIC FUZZ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
    }
    try out.print(
        "symbolic-fuzz: {d} cases from seed {d}: 0 mismatches, 0 false proofs, 0 leaks\n",
        .{ stats.cases, config.seed },
    );
    try out.print(
        "  verdicts: proved-ok {d} (max k={d}), bounded-ok {d}, invariant {d}, deadlock {d}\n",
        .{ stats.ok_proved, stats.max_k_proved, stats.ok_bounded, stats.inv_found, stats.dl_found },
    );
    return true;
}

// ==================================================================== Auto-symmetry VOPR parity

const AutoSymFamily = enum(u8) {
    sym_one_block,
    sym_two_blocks,
    sym_with_sentinel_and_int,
    asym_pinned_leader,
    asym_breaker_op,
    sym_cex_replay,
};

const auto_sym_family_count = @typeInfo(AutoSymFamily).@"enum".field_names.len;

const AutoSymCase = struct {
    seed: u64,
    family: AutoSymFamily,
    expect_active: bool,
    diff_trace: bool,
    tla: []const u8,
    cfg: []const u8,
};

const AutoSymStats = struct {
    cases: u32 = 0,
    active: u32 = 0,
    fallback: u32 = 0,
    ok_cases: u32 = 0,
    inv_cases: u32 = 0,
    deadlock_cases: u32 = 0,
    max_ratio: f64 = 1.0,
    ratio_log_sum: f64 = 0.0,
    ratio_count: u32 = 0,
};

fn write_model_set(w: *Writer, prefix: []const u8, count: u8) !void {
    assert(prefix.len > 0);
    assert(count >= 2);
    assert(count <= 6);
    try w.writeAll("{");
    var i: u8 = 0;
    while (i < count) : (i += 1) {
        if (i > 0) try w.writeAll(", ");
        try w.print("{s}{d}", .{ prefix, i + 1 });
    }
    try w.writeAll("}");
}

fn generate_auto_sym_case(bufs: *Buffers, seed: u64) !AutoSymCase {
    assert(bufs.tla.len >= 4096);
    assert(bufs.cfg.len >= 256);
    var prng = Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const fam: AutoSymFamily = @fromBackingInt(@intCast(seed % auto_sym_family_count));
    var tla_w = Writer.fixed(&bufs.tla);
    var cfg_w = Writer.fixed(&bufs.cfg);
    const expect_active = switch (fam) {
        .sym_one_block => try emit_sym_one_block(rng, &tla_w, &cfg_w),
        .sym_two_blocks => try emit_sym_two_blocks(rng, &tla_w, &cfg_w),
        .sym_with_sentinel_and_int => try emit_sym_sentinel_int(rng, &tla_w, &cfg_w),
        .asym_pinned_leader => try emit_asym_pinned(rng, &tla_w, &cfg_w),
        .asym_breaker_op => try emit_asym_breaker(rng, &tla_w, &cfg_w),
        .sym_cex_replay => try emit_sym_cex(rng, &tla_w, &cfg_w),
    };
    const tla = tla_w.buffered();
    const cfg = cfg_w.buffered();
    assert(tla.len > 0);
    assert(cfg.len > 0);
    return .{
        .seed = seed,
        .family = fam,
        .expect_active = expect_active,
        .diff_trace = rng.boolean(),
        .tla = tla,
        .cfg = cfg,
    };
}

fn emit_sym_one_block(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const max_val = rng.intRangeAtMost(u8, 1, 2);
    const allow_dl = rng.boolean();
    const bad_inv = rng.intRangeAtMost(u8, 0, 3) == 0;
    const inv_limit = if (bad_inv) rng.intRangeAtMost(u8, 1, k - 1) else k;
    try tla.writeAll("---- MODULE AutoSymOne ----\nEXTENDS Naturals, FiniteSets\n");
    try tla.writeAll("CONSTANT P\nVARIABLES st, done\n");
    try tla.writeAll("Init == st = [p \\in P |-> 0] /\\ done = {}\n");
    try tla.print("Step(p) == st[p] < {d} /\\ st' = [st EXCEPT ![p] = @ + 1] " ++
        "/\\ done' = done \\cup {{p}}\n", .{max_val});
    if (allow_dl) {
        try tla.writeAll("Next == \\E p \\in P : Step(p)\n");
    } else {
        try tla.writeAll("Next == (\\E p \\in P : Step(p)) \\/ UNCHANGED <<st, done>>\n");
    }
    try tla.print("Inv == Cardinality(done) <= {d}\n====\n", .{inv_limit});
    try cfg.writeAll("CONSTANT P = ");
    try write_model_set(cfg, "p", k);
    try cfg.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    if (!allow_dl and rng.boolean()) try cfg.writeAll("CHECK_DEADLOCK FALSE\n");
    return true;
}

fn emit_sym_two_blocks(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const np = rng.intRangeAtMost(u8, 2, 3);
    const nd = rng.intRangeAtMost(u8, 2, 3);
    const bad_inv = rng.boolean();
    try tla.writeAll("---- MODULE AutoSymTwo ----\nEXTENDS Naturals, FiniteSets\n");
    try tla.writeAll("CONSTANTS P, D\nVARIABLE msgs\n");
    try tla.writeAll("Init == msgs = {}\n");
    try tla.writeAll("Send(p, d) == Cardinality(msgs) < 2 /\\ " ++
        "msgs' = msgs \\cup {[from |-> p, data |-> d]}\n");
    try tla.writeAll("Next == (\\E p \\in P, d \\in D : Send(p, d)) \\/ UNCHANGED msgs\n");
    if (bad_inv) {
        try tla.writeAll("Inv == Cardinality(msgs) < 2\n====\n");
    } else {
        try tla.writeAll("Inv == Cardinality(msgs) <= 2\n====\n");
    }
    try cfg.writeAll("CONSTANTS P = ");
    try write_model_set(cfg, "p", np);
    try cfg.writeAll("\nD = ");
    try write_model_set(cfg, "d", nd);
    try cfg.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    return true;
}

fn emit_sym_sentinel_int(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const lim = rng.intRangeAtMost(u8, 1, 2);
    const bad_inv = rng.boolean();
    try tla.writeAll("---- MODULE AutoSymSent ----\nEXTENDS Naturals\n");
    try tla.writeAll("CONSTANTS P, None\nVARIABLES owner, epoch\n");
    try tla.writeAll("Init == owner = None /\\ epoch = 0\n");
    try tla.print("Acquire(p) == owner = None /\\ epoch < {d} /\\ " ++
        "owner' = p /\\ epoch' = epoch + 1\n", .{lim});
    try tla.writeAll("Release == owner # None /\\ owner' = None /\\ UNCHANGED epoch\n");
    try tla.writeAll("Next == (\\E p \\in P : Acquire(p)) \\/ Release \\/ " ++
        "UNCHANGED <<owner, epoch>>\n");
    if (bad_inv) {
        try tla.print("Inv == epoch < {d}\n====\n", .{lim});
    } else {
        try tla.print("Inv == owner \\in P \\cup {{None}} /\\ epoch <= {d}\n====\n", .{lim});
    }
    try cfg.writeAll("CONSTANTS P = ");
    try write_model_set(cfg, "p", k);
    try cfg.writeAll("\nNone = None\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    return true;
}

fn emit_asym_pinned(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const bad = rng.boolean();
    try tla.writeAll("---- MODULE AsymPin ----\nCONSTANTS P, Leader\nVARIABLE x\n");
    try tla.writeAll("Init == x = Leader\n");
    try tla.writeAll("Next == x' \\in P\n");
    if (bad) {
        try tla.writeAll("Inv == x = Leader\n====\n");
    } else {
        try tla.writeAll("Inv == x \\in P\n====\n");
    }
    try cfg.writeAll("CONSTANTS P = ");
    try write_model_set(cfg, "p", k);
    try cfg.writeAll("\nLeader = p1\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    return false;
}

fn emit_asym_breaker(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 3);
    const kind = rng.intRangeAtMost(u8, 0, 3);
    try tla.writeAll("---- MODULE AsymBreak ----\nEXTENDS Naturals, TLC\n");
    try tla.writeAll("CONSTANT P\nVARIABLE x\n");
    if (kind == 0) {
        try tla.writeAll("Init == x = CHOOSE p \\in P : TRUE\nNext == x' \\in P\n");
        try tla.writeAll("Inv == x \\in P\n====\n");
    } else if (kind == 1) {
        try tla.writeAll("Init == x \\in P\nNext == x' \\in P\n");
        try tla.writeAll("Inv == ToString(x) # \"p1\"\n====\n");
    } else if (kind == 2) {
        try tla.writeAll("Init == x \\in P\nNext == TLCGet(\"level\") < 2 /\\ x' \\in P\n");
        try tla.writeAll("Inv == x \\in P\n====\n");
    } else {
        try tla.writeAll("Init == x \\in P\nNext == x' \\in P\n");
        try tla.writeAll("V == ToString(x)\nInv == x \\in P\n====\n");
    }
    try cfg.writeAll("CONSTANT P = ");
    try write_model_set(cfg, "p", k);
    try cfg.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    if (kind == 3) try cfg.writeAll("VIEW V\n");
    return false;
}

fn emit_sym_cex(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const mode = rng.intRangeAtMost(u8, 0, 2);
    try tla.writeAll("---- MODULE AutoSymCex ----\nEXTENDS Naturals, FiniteSets\n");
    try tla.writeAll("CONSTANT P\nVARIABLES phase, active\n");
    try tla.writeAll("Init == phase = [p \\in P |-> \"idle\"] /\\ active = {}\n");
    try tla.writeAll("Start(p) == phase[p] = \"idle\" /\\ " ++
        "phase' = [phase EXCEPT ![p] = \"run\"] /\\ active' = active \\cup {{p}}\n");
    if (mode == 0) {
        try tla.writeAll("Next == \\E p \\in P : Start(p)\n");
        try tla.writeAll("Inv == TRUE\n====\n");
    } else if (mode == 1) {
        try tla.writeAll("Next == (\\E p \\in P : Start(p)) \\/ UNCHANGED <<phase, active>>\n");
        try tla.writeAll("Inv == Cardinality(active) < 2\n====\n");
    } else {
        try tla.writeAll("Next == (\\E p \\in P : Start(p)) \\/ UNCHANGED <<phase, active>>\n");
        try tla.writeAll("Inv == Cardinality(active) < 1\n====\n");
    }
    try cfg.writeAll("CONSTANT P = ");
    try write_model_set(cfg, "p", k);
    try cfg.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    return true;
}

fn check_auto_sym_case(
    gpa: Allocator,
    io: std.Io,
    case: *const AutoSymCase,
    stats: *AutoSymStats,
) ?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    var base = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .diff_trace = case.diff_trace,
    });
    defer base.deinit(gpa);
    var reduced = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .auto_symmetry = true,
        .diff_trace = case.diff_trace,
    });
    defer reduced.deinit(gpa);
    if (base.status != reduced.status or base.exit_code() != reduced.exit_code()) {
        return "auto-symmetry status/exit-code mismatch vs unreduced";
    }
    if (!case.expect_active and reduced.auto_sym_active) {
        return "auto-symmetry falsely activated on asymmetric spec";
    }
    if (case.expect_active and !reduced.auto_sym_active) {
        return "auto-symmetry unexpectedly declined clean symmetric spec";
    }
    if (reduced.auto_sym_active and base.status == .ok and reduced.distinct > base.distinct) {
        return "auto-symmetry expanded distinct states above unreduced";
    }
    stats.cases += 1;
    if (reduced.auto_sym_active) stats.active += 1 else stats.fallback += 1;
    switch (reduced.status) {
        .ok => {
            stats.ok_cases += 1;
            if (reduced.auto_sym_active and reduced.distinct > 0) {
                const ratio = @as(f64, @floatFromInt(base.distinct)) /
                    @as(f64, @floatFromInt(reduced.distinct));
                if (ratio > stats.max_ratio) stats.max_ratio = ratio;
                stats.ratio_log_sum += @log(ratio);
                stats.ratio_count += 1;
            }
        },
        .invariant => stats.inv_cases += 1,
        .deadlock => stats.deadlock_cases += 1,
        else => {},
    }
    return null;
}

fn fuzz_auto_sym(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.auto_sym_iters > 0);
    assert(config.auto_sym_iters < 1 << 31);
    var stats: AutoSymStats = .{};
    var index: u32 = 0;
    while (index < config.auto_sym_iters) : (index += 1) {
        const case = try generate_auto_sym_case(bufs, config.seed +% index);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = check_auto_sym_case(debug.allocator(), io, &case, &stats);
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "--auto-symmetry leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nAUTO-SYMMETRY FUZZ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
    }
    const geomean = if (stats.ratio_count > 0)
        @exp(stats.ratio_log_sum / @as(f64, @floatFromInt(stats.ratio_count)))
    else
        1.0;
    try out.print(
        "auto-symmetry-fuzz: {d} cases from seed {d}: " ++
            "0 mismatches, 0 false positives/negatives, 0 leaks\n",
        .{ stats.cases, config.seed },
    );
    try out.print(
        "  active {d}, fallback {d}, verdicts: ok {d}, invariant {d}, deadlock {d}; " ++
            "reduction geomean {d:.2}x, max {d:.2}x\n",
        .{
            stats.active,    stats.fallback,       stats.ok_cases,
            stats.inv_cases, stats.deadlock_cases, geomean,
            stats.max_ratio,
        },
    );
    return true;
}

// ==================================================================== VOPR++ synthetic fuzzer

pub const VoprPlusFamily = enum(u8) {
    rec_except_helper,
    seq_subset_choose,
    bags_combo,
    symmetry_explicit,
    auto_sym_combo,
    fairness_liveness,
};

const vopr_plus_family_count = @typeInfo(VoprPlusFamily).@"enum".field_names.len;

pub const VoprPlusFlags = struct {
    has_symmetry: bool = false,
    has_view: bool = false,
    has_action_constraint: bool = false,
    has_liveness: bool = false,
};

pub const VoprPlusCase = struct {
    seed: u64,
    family: VoprPlusFamily,
    flags: VoprPlusFlags = .{},
    tla: []const u8,
    cfg: []const u8,
};

pub const VoprPlusStats = struct {
    cases: u32 = 0,
    families: [vopr_plus_family_count]u32 = @splat(0),
    statuses: [status_count]u32 = @splat(0),
    bitpack_hits: u32 = 0,
    auto_sym_active: u32 = 0,
    disk_checks: u32 = 0,
    w4_checks: u32 = 0,
    tlc_checks: u32 = 0,
    with_symmetry: u32 = 0,
    with_view: u32 = 0,
    with_action_constraint: u32 = 0,
    with_liveness: u32 = 0,
    total_distinct: u64 = 0,

    fn record(
        self: *VoprPlusStats,
        case: *const VoprPlusCase,
        ref: *const types.CheckResult,
        used_bp: bool,
        sym_on: bool,
        tlc_ran: bool,
    ) void {
        assert(case.tla.len > 0 and case.cfg.len > 0);
        assert(ref.distinct <= ref.generated or ref.generated == 0);
        self.cases += 1;
        self.families[@backingInt(case.family)] += 1;
        self.statuses[@backingInt(ref.status)] += 1;
        if (used_bp) self.bitpack_hits += 1;
        if (sym_on) self.auto_sym_active += 1;
        self.disk_checks += 1;
        self.w4_checks += 1;
        if (tlc_ran) self.tlc_checks += 1;
        if (case.flags.has_symmetry) self.with_symmetry += 1;
        if (case.flags.has_view) self.with_view += 1;
        if (case.flags.has_action_constraint) self.with_action_constraint += 1;
        if (case.flags.has_liveness) self.with_liveness += 1;
        self.total_distinct += ref.distinct;
    }
};

fn write_vp_helper_mod(tw: *Writer, hi: u8) Writer.Error!void {
    assert(hi >= 1 and hi <= 4);
    assert(tw.buffer.len >= 1024);
    try tw.print(
        "---- MODULE VoprHelper ----\n" ++
            "EXTENDS Integers\n" ++
            "CONSTANTS Lo, Hi\n" ++
            "StepVal(v) == IF v < Hi THEN v + 1 ELSE Lo\n" ++
            "ClampVal(v) == IF v > Hi THEN Hi ELSE v\n" ++
            "====\n" ++
            "H == INSTANCE VoprHelper WITH Lo <- 0, Hi <- {d}\n\n",
        .{hi},
    );
}

fn write_vp_rec_actions(
    tw: *Writer,
    hi: u8,
    use_inst: bool,
    use_choose: bool,
    saturate: bool,
    ood_except: bool,
) Writer.Error!void {
    assert(hi >= 1 and hi <= 2);
    assert(tw.end > 0);
    const step_expr = if (use_inst)
        "H!StepVal(@)"
    else if (hi == 1)
        "1 - @"
    else
        "(IF @ < 2 THEN @ + 1 ELSE 0)";
    const sat_guard = if (saturate) "tbl[k].a < 1 /\\ " else "";
    if (use_choose) {
        try tw.print(
            "ActNested ==\n" ++
                "    /\\ LET k == CHOOSE i \\in 1..2 : \\A j \\in 1..2 :\n" ++
                "                   tbl[i].a < tbl[j].a \\/ " ++
                "(tbl[i].a = tbl[j].a /\\ i <= j)\n" ++
                "        IN {s}tbl' = [tbl EXCEPT ![k].a = {s}, ![k].b = ~@]\n" ++
                "    /\\ rec' = [rec EXCEPT !.x = IF @ < {d} THEN @ + 1 ELSE 0]\n" ++
                "    /\\ UNCHANGED aux\n\n",
            .{ sat_guard, step_expr, hi },
        );
    } else {
        try tw.print(
            "ActNested ==\n" ++
                "    /\\ \\E k \\in 1..2 : {s}tbl' = " ++
                "[tbl EXCEPT ![k].a = {s}, ![k].b = ~@]\n" ++
                "    /\\ rec' = [rec EXCEPT !.x = IF @ < {d} THEN @ + 1 ELSE 0]\n" ++
                "    /\\ UNCHANGED aux\n\n",
            .{ sat_guard, step_expr, hi },
        );
    }
    if (saturate) {
        try tw.writeAll(
            "ActMulti ==\n" ++
                "    /\\ aux = 0 /\\ aux' = 1\n" ++
                "    /\\ tbl' = [tbl EXCEPT ![1].b = ~@, ![2].b = ~@]\n" ++
                "    /\\ rec' = [rec EXCEPT !.tag = \"q\"]\n\n",
        );
    } else {
        const ood = if (ood_except) ", ![9].a = 0" else "";
        try tw.print(
            "ActMulti ==\n" ++
                "    /\\ LET nv == IF rec.x < {d} THEN rec.x + 1 ELSE 0\n" ++
                "        IN tbl' = [tbl EXCEPT ![1].a = nv, ![2].b = ~@{s}]\n" ++
                "    /\\ rec' = [rec EXCEPT !.tag = " ++
                "IF @ = \"p\" THEN \"q\" ELSE \"p\"]\n" ++
                "    /\\ aux' = 1 - aux\n\n",
            .{ hi, ood },
        );
    }
}

fn gen_vp_rec_except(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0 and cw.end == 0);
    const saturate = rng.uintLessThan(u8, 4) == 0;
    const hi: u8 = if (saturate) 1 else rng.intRangeAtMost(u8, 1, 2);
    const use_inst = rng.boolean();
    const use_view = rng.uintLessThan(u8, 3) == 0;
    const use_act = rng.boolean();
    const use_choose = rng.boolean();
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const check_dl = rng.boolean();
    const ood_except = rng.boolean();
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, FiniteSets\n\n" ++
            "VARIABLES tbl, rec, aux\n\n",
        .{module_name},
    );
    if (use_inst) try write_vp_helper_mod(tw, hi);
    try tw.print(
        "TypeOK ==\n" ++
            "    /\\ tbl \\in [1..2 -> [a : 0..{d}, b : BOOLEAN]]\n" ++
            "    /\\ rec \\in [x : 0..{d}, tag : {{\"p\", \"q\"}}]\n" ++
            "    /\\ aux \\in 0..1\n\n" ++
            "Init ==\n" ++
            "    /\\ tbl = [k \\in 1..2 |-> [a |-> 0, b |-> FALSE]]\n" ++
            "    /\\ rec = [x |-> 0, tag |-> \"p\"]\n" ++
            "    /\\ aux = 0\n\n",
        .{ hi, hi },
    );
    try write_vp_rec_actions(tw, hi, use_inst, use_choose, saturate, ood_except);
    try tw.writeAll("Next == ActNested \\/ ActMulti\n");
    if (use_view) try tw.writeAll("View == <<tbl, rec>>\n");
    if (use_act) {
        try tw.print(
            "ActCons == ~(rec'.x = {d} /\\ aux' = 1 /\\ rec.x = 0)\n",
            .{hi},
        );
    }
    if (bug_inv) {
        try tw.print("Inv == ~(tbl[1].a = {d} /\\ rec.x = {d})\n", .{ hi, hi });
    } else {
        try tw.print(
            "Inv == (\\A i \\in DOMAIN tbl : tbl[i].a \\in 0..{d}) /\\ " ++
                "rec.x \\in 0..{d}\n",
            .{ hi, hi },
        );
    }
    try tw.writeAll("====\n");
    try cw.writeAll("INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n");
    if (use_view) try cw.writeAll("VIEW View\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    try write_check_deadlock(cw, check_dl);
    assert(tw.end > 0 and cw.end > 0);
    return .{ .has_view = use_view, .has_action_constraint = use_act };
}

fn write_vp_seq_actions(
    tw: *Writer,
    seq_max: u8,
    set_hi: u8,
    with_rec: bool,
    saturate: bool,
) Writer.Error!void {
    assert(seq_max >= 2 and seq_max <= 3);
    assert(set_hi >= 2 and set_hi <= 3);
    if (with_rec) {
        try tw.print(
            "ActPush ==\n" ++
                "    /\\ Len(q) < {d}\n" ++
                "    /\\ \\E x \\in 1..2 : LET nxt == Append(q, x) IN\n" ++
                "        /\\ q' = nxt\n" ++
                "        /\\ s' = UNION {{s, {{x}}}}\n" ++
                "        /\\ meta' = [meta EXCEPT !.last = Head(nxt)]\n\n" ++
                "ActPop ==\n" ++
                "    /\\ Len(q) > 0 {s}\n" ++
                "    /\\ q' = Tail(q)\n" ++
                "    /\\ meta' = [meta EXCEPT !.last = Head(q), !.shrunk = TRUE]\n" ++
                "    /\\ UNCHANGED s\n\n" ++
                "ActSub ==\n" ++
                "    /\\ Len(q) >= 2\n" ++
                "    /\\ LET sub == SubSeq(q, 1, Len(q) - 1) IN\n" ++
                "        /\\ q' = sub\n" ++
                "        /\\ s' = s \\ {{q[Len(q)]}}\n" ++
                "        /\\ meta' = [meta EXCEPT !.shrunk = TRUE]\n\n" ++
                "ActPick ==\n" ++
                "    /\\ \\E sub \\in SUBSET (1..{d}) : sub /= {{}} /\\\n" ++
                "        LET best == CHOOSE x \\in sub : \\A y \\in sub : x <= y IN\n" ++
                "        /\\ s' = UNION {{s \\ sub, {{best}}}}\n" ++
                "        /\\ meta' = [meta EXCEPT !.last = best]\n" ++
                "        /\\ UNCHANGED q\n\n",
            .{ seq_max, if (saturate) "/\\ ~meta.shrunk" else "", set_hi },
        );
    } else {
        try tw.print(
            "ActPush ==\n" ++
                "    /\\ Len(q) < {d}\n" ++
                "    /\\ \\E x \\in 1..2 : q' = Append(q, x) /\\ " ++
                "s' = s \\cup {{x}} /\\ last' = x\n\n" ++
                "ActPop ==\n" ++
                "    /\\ Len(q) > 0 /\\ q' = Tail(q) /\\ last' = Head(q) /\\ " ++
                "UNCHANGED s\n\n" ++
                "ActSub ==\n" ++
                "    /\\ Len(q) >= 2 /\\ q' = SubSeq(q, 1, Len(q) - 1) /\\ " ++
                "UNCHANGED <<s, last>>\n\n" ++
                "ActPick ==\n" ++
                "    /\\ \\E sub \\in SUBSET (1..{d}) : sub /= {{}} /\\\n" ++
                "        LET best == CHOOSE x \\in sub : \\A y \\in sub : x <= y IN\n" ++
                "        s' = UNION {{s \\ sub, {{best}}}} /\\ " ++
                "last' = best /\\ UNCHANGED q\n\n",
            .{ seq_max, set_hi },
        );
    }
}

fn gen_vp_seq_subset(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0 and cw.end == 0);
    const with_rec = rng.uintLessThan(u8, 3) != 0;
    const seq_max: u8 = rng.intRangeAtMost(u8, 2, 3);
    const set_hi: u8 = if (seq_max == 3) 2 else rng.intRangeAtMost(u8, 2, 3);
    const use_view = with_rec and rng.uintLessThan(u8, 3) == 0;
    const use_act = rng.boolean();
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const saturate = with_rec and rng.uintLessThan(u8, 5) == 0;
    const check_dl = rng.boolean();
    try tw.print("---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets\n\n", .{
        module_name,
    });
    if (with_rec) {
        try tw.print(
            "VARIABLES q, s, meta\n\n" ++
                "TypeOK == q \\in Seq(1..2) /\\ Len(q) <= {d} /\\ s \\subseteq 1..{d} /\\\n" ++
                "          meta \\in [last : 0..{d}, shrunk : BOOLEAN]\n" ++
                "Init == q = <<>> /\\ s = {{}} /\\ " ++
                "meta = [last |-> 0, shrunk |-> FALSE]\n\n",
            .{ seq_max, set_hi, set_hi },
        );
    } else {
        try tw.print(
            "VARIABLES q, s, last\n\n" ++
                "TypeOK ==\n    /\\ q \\in Seq(1..2) /\\ Len(q) <= {d}\n" ++
                "    /\\ s \\subseteq 1..{d}\n    /\\ last \\in 0..{d}\n" ++
                "Init == q = <<>> /\\ s = {{}} /\\ last = 0\n\n",
            .{ seq_max, set_hi, set_hi },
        );
    }
    try write_vp_seq_actions(tw, seq_max, set_hi, with_rec, saturate);
    const next_line = if (saturate)
        "Next == ActPush \\/ ActPop\n"
    else
        "Next == ActPush \\/ ActPop \\/ ActSub \\/ ActPick\n";
    try tw.writeAll(next_line);
    if (use_view) try tw.writeAll("View == <<q, s>>\n");
    if (use_act) {
        try tw.print(
            "ActCons == Len(q') <= {d} /\\ (Len(q) = 0 \\/ Len(q') >= Len(q) - 1)\n",
            .{seq_max},
        );
    }
    if (bug_inv) {
        try tw.print("Inv == ~(Len(q) = {d} /\\ Cardinality(s) >= 2)\n", .{seq_max});
    } else {
        try tw.print("Inv == Len(q) <= {d} /\\ Cardinality(s) <= {d}\n", .{ seq_max, set_hi });
    }
    try tw.writeAll("====\n");
    try cw.writeAll("INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n");
    if (use_view) try cw.writeAll("VIEW View\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    try write_check_deadlock(cw, check_dl);
    assert(tw.end > 0 and cw.end > 0);
    return .{ .has_view = use_view, .has_action_constraint = use_act };
}

fn gen_vp_bags(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0 and cw.end == 0);
    const cap: u8 = rng.intRangeAtMost(u8, 2, 3);
    const init_nonempty = rng.boolean();
    const use_view = rng.uintLessThan(u8, 3) == 0;
    const use_act = rng.boolean();
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const allow_rem = rng.uintLessThan(u8, 4) != 0;
    const check_dl = rng.boolean();
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets, Bags\n\n" ++
            "VARIABLES bg, log, info\n\n" ++
            "Init ==\n    /\\ bg = {s}\n    /\\ log = <<>>\n" ++
            "    /\\ info = [cnt |-> {d}, non_empty |-> {s}]\n\n" ++
            "ActAdd ==\n" ++
            "    /\\ BagCardinality(bg) < {d}\n" ++
            "    /\\ \\E k \\in 1..2 : LET nb == bg (+) SetToBag({{k}}) IN\n" ++
            "        /\\ bg' = nb\n" ++
            "        /\\ log' = IF Len(log) < 2 THEN Append(log, k) " ++
            "ELSE SubSeq(Append(log, k), 2, 3)\n" ++
            "        /\\ info' = [info EXCEPT !.cnt = BagCardinality(nb), " ++
            "!.non_empty = TRUE]\n\n" ++
            "ActRem ==\n" ++
            "    /\\ bg /= EmptyBag\n" ++
            "    /\\ \\E k \\in BagToSet(bg) : LET nb == bg (-) SetToBag({{k}}) IN\n" ++
            "        /\\ bg' = nb\n" ++
            "        /\\ log' = IF Len(log) > 0 THEN Tail(log) ELSE <<>>\n" ++
            "        /\\ info' = [info EXCEPT !.cnt = BagCardinality(nb), " ++
            "!.non_empty = (nb /= EmptyBag)]\n\n" ++
            "ActUnion ==\n" ++
            "    /\\ BagCardinality(bg) < 2\n" ++
            "    /\\ LET pick == CHOOSE k \\in 1..2 : \\A j \\in 1..2 :\n" ++
            "                      CopiesIn(k, bg) < CopiesIn(j, bg) \\/\n" ++
            "                      (CopiesIn(k, bg) = CopiesIn(j, bg) /\\ k <= j)\n" ++
            "            nb == BagUnion({{bg, SetToBag({{pick}})}})\n" ++
            "        IN /\\ bg' = nb\n" ++
            "           /\\ info' = [info EXCEPT !.cnt = BagCardinality(nb), " ++
            "!.non_empty = TRUE]\n" ++
            "           /\\ UNCHANGED log\n\n",
        .{
            module_name,
            if (init_nonempty) "SetToBag({1})" else "EmptyBag",
            @as(u8, if (init_nonempty) 1 else 0),
            if (init_nonempty) "TRUE" else "FALSE",
            cap,
        },
    );
    const next_line = if (allow_rem)
        "Next == ActAdd \\/ ActRem \\/ ActUnion\n"
    else
        "Next == ActAdd \\/ ActUnion\n";
    try tw.writeAll(next_line);
    if (use_view) try tw.writeAll("View == <<bg, log>>\n");
    if (use_act) {
        try tw.print("ActCons == BagCardinality(bg') <= {d} /\\ Len(log') <= 2\n", .{cap});
    }
    try tw.print(
        "Inv ==\n    /\\ IsABag(bg) /\\ EmptyBag \\sqsubseteq bg\n" ++
            "    /\\ BagToSet(bg) \\subseteq 1..2 /\\ info.cnt = BagCardinality(bg)\n" ++
            "    /\\ \\A b \\in SubBag(bg) : BagCardinality(b) <= BagCardinality(bg)\n" ++
            "    /\\ {s}\n====\n",
        .{if (bug_inv) "BagCardinality(bg) < 2" else "BagCardinality(bg) <= 3"},
    );
    try cw.writeAll("INIT Init\nNEXT Next\nINVARIANT Inv\n");
    if (use_view) try cw.writeAll("VIEW View\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    try write_check_deadlock(cw, check_dl);
    assert(tw.end > 0 and cw.end > 0);
    return .{ .has_view = use_view, .has_action_constraint = use_act };
}

fn gen_vp_sym_explicit(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0 and cw.end == 0);
    const n_nodes: u8 = rng.intRangeAtMost(u8, 2, 3);
    const use_view = rng.uintLessThan(u8, 3) == 0;
    const use_act = rng.boolean();
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const allow_reset = rng.uintLessThan(u8, 4) != 0;
    const check_dl = rng.boolean();
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, FiniteSets, TLC\n\n" ++
            "CONSTANTS Nodes\nVARIABLES st, grp, aux\n\n" ++
            "Perms == Permutations(Nodes)\n" ++
            "Init ==\n    /\\ st = [n \\in Nodes |-> [lvl |-> 0, active |-> FALSE]]\n" ++
            "    /\\ grp = {{}}\n    /\\ aux = 0\n\n" ++
            "ActBump(n) ==\n    /\\ st[n].lvl < 1\n" ++
            "    /\\ LET nxt == st[n].lvl + 1 IN\n" ++
            "        st' = [st EXCEPT ![n].lvl = nxt, ![n].active = TRUE]\n" ++
            "    /\\ grp' = UNION {{grp, {{n}}}}\n    /\\ aux' = 1 - aux\n\n" ++
            "ActPair(n, m) ==\n    /\\ n /= m /\\ st[n].active /\\ ~st[m].active\n" ++
            "    /\\ st' = [st EXCEPT ![n].active = FALSE, ![m].active = TRUE]\n" ++
            "    /\\ grp' = (grp \\ {{n}}) \\cup {{m}}\n    /\\ UNCHANGED aux\n\n" ++
            "ActReset(n) ==\n    /\\ st[n].lvl = 1\n" ++
            "    /\\ st' = [st EXCEPT ![n].lvl = 0, ![n].active = FALSE]\n" ++
            "    /\\ grp' = grp \\ {{n}}\n    /\\ aux' = 0\n\n",
        .{module_name},
    );
    const next_line = if (allow_reset)
        "Next == (\\E n \\in Nodes : ActBump(n) \\/ ActReset(n)) " ++
            "\\/ (\\E n, m \\in Nodes : ActPair(n, m))\n"
    else
        "Next == (\\E n \\in Nodes : ActBump(n)) " ++
            "\\/ (\\E n, m \\in Nodes : ActPair(n, m))\n";
    try tw.writeAll(next_line);
    if (use_view) try tw.writeAll("View == <<st, grp>>\n");
    if (use_act) {
        try tw.writeAll(
            "ActCons == Cardinality(grp') <= Cardinality(Nodes) /\\ " ++
                "~(aux = 1 /\\ aux' = 1 /\\ grp = grp')\n",
        );
    }
    const inv_expr = if (bug_inv)
        "Cardinality(grp) < Cardinality(Nodes)"
    else
        "\\A n \\in Nodes : st[n].lvl \\in 0..1";
    try tw.print("Inv == {s}\n====\n", .{inv_expr});
    try cw.writeAll("CONSTANT Nodes = ");
    try write_model_set(cw, "n", n_nodes);
    try cw.writeAll("\nSYMMETRY Perms\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    if (use_view) try cw.writeAll("VIEW View\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    try write_check_deadlock(cw, check_dl);
    assert(tw.end > 0 and cw.end > 0);
    return .{ .has_symmetry = true, .has_view = use_view, .has_action_constraint = use_act };
}

fn gen_vp_auto_sym(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0 and cw.end == 0);
    const n_nodes: u8 = rng.intRangeAtMost(u8, 2, 3);
    const hi: u8 = if (n_nodes == 3) 1 else 2;
    const use_act = rng.uintLessThan(u8, 5) < 2;
    const bug_inv = rng.uintLessThan(u8, 5) == 0;
    const allow_drop = rng.uintLessThan(u8, 4) != 0;
    const check_dl = rng.boolean();
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, FiniteSets\n\n" ++
            "CONSTANTS Nodes\nVARIABLES st, chosen\n\n" ++
            "Init ==\n    /\\ st = [n \\in Nodes |-> [cnt |-> 0, flag |-> FALSE]]\n" ++
            "    /\\ chosen = {{}}\n\n" ++
            "ActInc(n) ==\n    /\\ st[n].cnt < {d}\n" ++
            "    /\\ LET nxt == st[n].cnt + 1 IN\n" ++
            "        st' = [st EXCEPT ![n].cnt = nxt, ![n].flag = (nxt = {d})]\n" ++
            "    /\\ chosen' = UNION {{chosen, {{n}}}}\n\n" ++
            "ActTransfer(n, m) ==\n    /\\ n /= m /\\ st[n].cnt > 0 /\\ st[m].cnt < {d}\n" ++
            "    /\\ st' = [st EXCEPT ![n].cnt = @ - 1, ![m].cnt = @ + 1]\n" ++
            "    /\\ chosen' = chosen \\ {{n}}\n\n" ++
            "ActDrop(n) ==\n    /\\ n \\in chosen /\\ chosen' = chosen \\ {{n}} /\\ " ++
            "UNCHANGED st\n\n",
        .{ module_name, hi, hi, hi },
    );
    const next_line = if (allow_drop)
        "Next == (\\E n \\in Nodes : ActInc(n) \\/ ActDrop(n)) " ++
            "\\/ (\\E n, m \\in Nodes : ActTransfer(n, m))\n"
    else
        "Next == (\\E n \\in Nodes : ActInc(n)) " ++
            "\\/ (\\E n, m \\in Nodes : ActTransfer(n, m))\n";
    try tw.writeAll(next_line);
    if (use_act) try tw.writeAll("ActCons == Cardinality(chosen') <= Cardinality(Nodes)\n");
    const inv_expr = if (bug_inv)
        "Cardinality(chosen) < Cardinality(Nodes)"
    else
        "\\A n \\in Nodes : st[n].cnt >= 0";
    try tw.print("Inv == {s}\n====\n", .{inv_expr});
    try cw.writeAll("CONSTANT Nodes = ");
    try write_model_set(cw, "n", n_nodes);
    try cw.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    try write_check_deadlock(cw, check_dl);
    assert(tw.end > 0 and cw.end > 0);
    return .{ .has_action_constraint = use_act };
}

fn gen_vp_live_packed(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0 and cw.end == 0);
    const use_inst = rng.boolean();
    const use_act = rng.uintLessThan(u8, 3) == 0;
    const fair_a = rng.boolean();
    const strong_b = rng.boolean();
    const prop_kind = rng.uintLessThan(u8, 4);
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets\n\n" ++
            "VARIABLES pc, q, s, f\nvars == <<pc, q, s, f>>\n\n",
        .{module_name},
    );
    if (use_inst) try write_vp_helper_mod(tw, 2);
    const inc_pc = if (use_inst) "H!StepVal(pc)" else "(IF pc < 2 THEN pc + 1 ELSE 0)";
    try tw.print(
        "TypeOK ==\n    /\\ pc \\in 0..2\n    /\\ q \\in Seq(1..2) /\\ Len(q) <= 2\n" ++
            "    /\\ s \\subseteq 1..2\n    /\\ f \\in [1..2 -> 0..1]\n\n" ++
            "Init == pc = 0 /\\ q = <<>> /\\ s = {{}} /\\ f = [k \\in 1..2 |-> 0]\n\n" ++
            "ActA ==\n    /\\ pc < 2 /\\ pc' = {s}\n" ++
            "    /\\ q' = IF Len(q) < 2 THEN Append(q, 1) ELSE Tail(q)\n" ++
            "    /\\ s' = s \\cup {{1}} /\\ f' = [f EXCEPT ![1] = 1 - @]\n\n" ++
            "ActB ==\n    /\\ pc = 2 /\\ pc' = 0\n" ++
            "    /\\ q' = IF Len(q) > 0 THEN Tail(q) ELSE <<>>\n" ++
            "    /\\ s' = s \\ {{1}} /\\ f' = [f EXCEPT ![2] = 1 - @]\n\n" ++
            "ActIdle == pc' = pc /\\ UNCHANGED <<q, s, f>>\n\n" ++
            "Next == ActA \\/ ActB \\/ ActIdle\n",
        .{inc_pc},
    );
    try tw.writeAll("Spec == Init /\\ [][Next]_vars");
    if (fair_a) try tw.writeAll(" /\\ WF_vars(ActA)");
    if (strong_b) try tw.writeAll(" /\\ SF_vars(ActB)");
    try tw.writeAll("\n");
    if (use_act) try tw.writeAll("ActCons == Len(q') <= 2\n");
    const props = [_][]const u8{
        "<>(pc = 2)",
        "[]<>(pc = 0)",
        "(pc = 1) ~> (pc = 2)",
        "<>[] (pc \\in 0..2)",
    };
    try tw.print("Prop == {s}\n====\n", .{props[prop_kind]});
    try cw.writeAll("SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    assert(tw.end > 0 and cw.end > 0);
    return .{ .has_action_constraint = use_act, .has_liveness = true };
}

fn gen_vp_live_rich(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!VoprPlusFlags {
    assert(tw.end == 0 and cw.end == 0);
    const use_bags = rng.boolean();
    const use_inst = rng.boolean();
    const use_act = rng.uintLessThan(u8, 3) == 0;
    const fair_a = rng.boolean();
    const strong_b = rng.boolean();
    const prop_kind = rng.uintLessThan(u8, 4);
    try tw.print(
        "---- MODULE {s} ----\nEXTENDS Integers, Sequences, FiniteSets{s}\n\n" ++
            "VARIABLES tbl, q, bag_or_set\nvars == <<tbl, q, bag_or_set>>\n\n",
        .{ module_name, if (use_bags) ", Bags" else "" },
    );
    if (use_inst) try write_vp_helper_mod(tw, 1);
    const step_a = if (use_inst) "H!StepVal(@)" else "1 - @";
    const init_bs = if (use_bags) "EmptyBag" else "{}";
    const upd_add = if (use_bags)
        "IF BagCardinality(bag_or_set) < 2 THEN bag_or_set (+) SetToBag({1}) ELSE bag_or_set"
    else
        "UNION {bag_or_set, {1}}";
    const upd_rem = if (use_bags)
        "IF BagIn(1, bag_or_set) THEN bag_or_set (-) SetToBag({1}) ELSE EmptyBag"
    else
        "bag_or_set \\ {1}";
    try tw.print(
        "Init ==\n    /\\ tbl = [k \\in 1..2 |-> [a |-> 0, b |-> FALSE]]\n" ++
            "    /\\ q = <<>> /\\ bag_or_set = {s}\n\n" ++
            "ActA ==\n    /\\ LET k == CHOOSE i \\in 1..2 : \\A j \\in 1..2 :\n" ++
            "                   tbl[i].a < tbl[j].a \\/ " ++
            "(tbl[i].a = tbl[j].a /\\ i <= j)\n" ++
            "        IN tbl' = [tbl EXCEPT ![k].a = {s}, ![k].b = ~@]\n" ++
            "    /\\ q' = IF Len(q) < 2 THEN Append(q, 1) ELSE SubSeq(q, 2, Len(q))\n" ++
            "    /\\ bag_or_set' = {s}\n\n" ++
            "ActB ==\n    /\\ Len(q) > 0\n" ++
            "    /\\ tbl' = [tbl EXCEPT ![1].a = 0, ![2].a = 0]\n" ++
            "    /\\ q' = Tail(q)\n    /\\ bag_or_set' = {s}\n\n" ++
            "Next == ActA \\/ ActB\nSpec == Init /\\ [][Next]_vars",
        .{ init_bs, step_a, upd_add, upd_rem },
    );
    if (fair_a) try tw.writeAll(" /\\ WF_vars(ActA)");
    if (strong_b) try tw.writeAll(" /\\ SF_vars(ActB)");
    try tw.writeAll("\n");
    if (use_act) try tw.writeAll("ActCons == Len(q') <= 2\n");
    const props = [_][]const u8{
        "<>(tbl[1].a = 1)",
        "[]<>(Len(q) = 0)",
        "(Len(q) > 0) ~> (Len(q) = 0)",
        "<>[] (tbl[1].a \\in 0..1)",
    };
    try tw.print("Prop == {s}\nInv == tbl[1].a \\in 0..1 /\\ Len(q) <= 2\n====\n", .{
        props[prop_kind],
    });
    try cw.writeAll("SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n");
    if (use_act) try cw.writeAll("ACTION_CONSTRAINT ActCons\n");
    assert(tw.end > 0 and cw.end > 0);
    return .{ .has_action_constraint = use_act, .has_liveness = true };
}

pub fn generate_vopr_plus(bufs: *Buffers, seed: u64) Writer.Error!VoprPlusCase {
    assert(bufs.tla.len >= 4096);
    assert(bufs.cfg.len >= 256);
    var prng = Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const fam: VoprPlusFamily = @fromBackingInt(@intCast(seed % vopr_plus_family_count));
    var tw = Writer.fixed(&bufs.tla);
    var cw = Writer.fixed(&bufs.cfg);
    const flags = switch (fam) {
        .rec_except_helper => try gen_vp_rec_except(rng, &tw, &cw),
        .seq_subset_choose => try gen_vp_seq_subset(rng, &tw, &cw),
        .bags_combo => try gen_vp_bags(rng, &tw, &cw),
        .symmetry_explicit => try gen_vp_sym_explicit(rng, &tw, &cw),
        .auto_sym_combo => try gen_vp_auto_sym(rng, &tw, &cw),
        .fairness_liveness => if (rng.boolean())
            try gen_vp_live_packed(rng, &tw, &cw)
        else
            try gen_vp_live_rich(rng, &tw, &cw),
    };
    const tla = tw.buffered();
    const cfg = cw.buffered();
    assert(tla.len > 0 and cfg.len > 0);
    return .{ .seed = seed, .family = fam, .flags = flags, .tla = tla, .cfg = cfg };
}

fn vp_same_result(a: *const types.CheckResult, b: *const types.CheckResult) bool {
    assert(a.distinct <= a.generated or a.generated == 0);
    assert(b.distinct <= b.generated or b.generated == 0);
    return a.status == b.status and a.generated == b.generated and
        a.distinct == b.distinct and a.depth == b.depth;
}

fn vp_check_tiers(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
    used_bp: *bool,
) ?[]const u8 {
    assert(case.tla.len > 0 and case.cfg.len > 0);
    assert(ref.status == .ok or ref.status == .invariant or
        ref.status == .deadlock or ref.status == .property);
    var cmp = pipeline.check_buffers_outcome(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .compare_tiers,
    });
    defer cmp.result.deinit(gpa);
    if (cmp.tier_mismatch) return "VOPR++: Tier 1 and Tier 2 disagree (.compare_tiers)";
    if (!vp_same_result(&cmp.result, ref)) return "VOPR++: .compare_tiers disagrees with general";
    var auto_res = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer auto_res.deinit(gpa);
    if (!vp_same_result(&auto_res, ref)) return "VOPR++: .auto disagrees with general";
    used_bp.* = cmp.result.used_bitpack or auto_res.used_bitpack;
    return null;
}

fn vp_check_parallel(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
    used_bp: bool,
) ?[]const u8 {
    assert(case.tla.len > 0 and case.cfg.len > 0);
    assert(ref.distinct <= ref.generated or ref.generated == 0);
    var w4 = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 4,
        .tier_mode = .force_general,
    });
    defer w4.deinit(gpa);
    if (w4.status != ref.status) return "VOPR++: -workers 4 general verdict disagrees with w=1";
    if ((ref.status == .ok or ref.status == .property) and !vp_same_result(&w4, ref)) {
        return "VOPR++: -workers 4 general counts/depth disagree with w=1";
    }
    if (used_bp) {
        var bp4 = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
            .workers = 4,
            .tier_mode = .auto,
        });
        defer bp4.deinit(gpa);
        if (bp4.status != ref.status) return "VOPR++: -workers 4 bitpack verdict disagrees";
        if ((ref.status == .ok or ref.status == .property) and !vp_same_result(&bp4, ref)) {
            return "VOPR++: -workers 4 bitpack counts/depth disagree";
        }
    }
    return null;
}

fn vp_check_auto_sym(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
    sym_on: *bool,
) ?[]const u8 {
    assert(case.tla.len > 0 and case.cfg.len > 0);
    assert(ref.distinct <= ref.generated or ref.generated == 0);
    var asym = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .auto,
        .auto_symmetry = true,
    });
    defer asym.deinit(gpa);
    if (asym.status != ref.status) return "VOPR++: --auto-symmetry verdict disagrees with general";
    if (asym.auto_sym_active) {
        sym_on.* = true;
        if (ref.status == .ok and asym.distinct > ref.distinct) {
            return "VOPR++: --auto-symmetry visited more states than unreduced";
        }
    } else if (!vp_same_result(&asym, ref)) {
        return "VOPR++: --auto-symmetry fallback disagrees with general";
    }
    return null;
}

fn vp_check_disk(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    work_dir: []const u8,
    ref: *const types.CheckResult,
) !?[]const u8 {
    assert(case.tla.len > 0 and work_dir.len > 0);
    assert(ref.distinct <= ref.generated or ref.generated == 0);
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sdir = try std.fmt.bufPrint(&pbuf, "{s}/vp-disk-{d}", .{ work_dir, case.seed });
    const cwd = std.Io.Dir.cwd();
    defer cwd.deleteTree(io, sdir) catch {};
    var disk = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
        .store_dir = sdir,
        .fp_spill_threshold = 16,
    });
    defer disk.deinit(gpa);
    if (!vp_same_result(&disk, ref)) return "VOPR++: -store disagrees with RAM general";
    return null;
}

fn vp_check_tlc(
    gpa: Allocator,
    io: std.Io,
    tlc: *const Tlc,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
) !?[]const u8 {
    assert(std.fs.path.isAbsolute(tlc.path));
    assert(case.tla.len > 0 and case.cfg.len > 0);
    const t = try run_tlc_raw(gpa, io, tlc, case.seed, case.tla, case.cfg);
    var why: ?[]const u8 = null;
    if (t.exit_code != ref.exit_code()) {
        why = "VOPR++: exit code differs from Java TLC";
    } else if (t.initial_violation) {
        if (ref.status != .invariant or ref.depth != 1) {
            why = "VOPR++: Java TLC failed an initial state";
        }
    } else if (t.generated == null or t.distinct == null or t.depth == null) {
        why = "VOPR++: Java TLC printed no state counts or depth";
    } else if (t.depth.? != ref.depth) {
        why = "VOPR++: search depth differs from Java TLC";
    } else if (ref.status == .ok or ref.status == .property) {
        if (t.distinct.? != ref.distinct) {
            why = "VOPR++: distinct states differ from Java TLC";
        } else if (t.generated.? != ref.generated) {
            why = "VOPR++: generated states differ from Java TLC";
        }
    }
    if (why == null) try delete_case_dir_seed(io, tlc, case.seed);
    return why;
}

pub fn check_vopr_plus_case(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    work_dir: []const u8,
    tlc_opt: ?*const Tlc,
    stats: *VoprPlusStats,
) !?[]const u8 {
    assert(case.tla.len > 0 and case.cfg.len > 0);
    assert(work_dir.len > 0);
    var ref = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer ref.deinit(gpa);
    switch (ref.status) {
        .ok, .invariant, .deadlock, .property => {},
        else => return "VOPR++: engine failed on valid generated spec",
    }
    var used_bp = false;
    if (vp_check_tiers(gpa, io, case, &ref, &used_bp)) |w| return w;
    if (vp_check_parallel(gpa, io, case, &ref, used_bp)) |w| return w;
    var sym_on = false;
    if (vp_check_auto_sym(gpa, io, case, &ref, &sym_on)) |w| return w;
    if (try vp_check_disk(gpa, io, case, work_dir, &ref)) |w| return w;
    if (tlc_opt) |tlc| {
        if (try vp_check_tlc(gpa, io, tlc, case, &ref)) |w| return w;
    }
    stats.record(case, &ref, used_bp, sym_on, tlc_opt != null);
    return null;
}

fn tlc_sampled_for(total: u32, tlc_max: u32, has_tlc: bool, index: u32, done: u32) bool {
    assert(index < total);
    assert(done <= tlc_max);
    if (!has_tlc or done >= tlc_max) return false;
    var stride = @max(total / @max(tlc_max, 1), 1);
    if (stride > 1 and stride % 2 == 0) stride += 1;
    return index % stride == 0;
}

fn print_vopr_plus_summary(w: *Writer, config: *const Config, s: *const VoprPlusStats) !void {
    assert(s.cases == config.vopr_plus_iters);
    assert(s.disk_checks == s.cases and s.w4_checks == s.cases);
    try w.print(
        "vopr-plus: {d} cases from seed {d}: 0 mismatches, 0 leaks " ++
            "(distinct total {d}, bitpack {d}, auto-sym active {d}, disk {d}, w=4 {d}, tlc {d})\n",
        .{
            s.cases,           config.seed,   s.total_distinct, s.bitpack_hits,
            s.auto_sym_active, s.disk_checks, s.w4_checks,      s.tlc_checks,
        },
    );
    try w.print(
        "  families: rec-except {d}, seq-subset {d}, bags {d}, sym {d}, auto-sym {d}, live {d}\n",
        .{
            s.families[0], s.families[1], s.families[2],
            s.families[3], s.families[4], s.families[5],
        },
    );
    try w.print(
        "  features: SYMMETRY {d}, VIEW {d}, ACTION_CONSTRAINT {d}, WF/SF liveness {d}\n",
        .{ s.with_symmetry, s.with_view, s.with_action_constraint, s.with_liveness },
    );
    try w.print(
        "  verdicts: ok {d}, invariant {d}, deadlock {d}, property {d}\n",
        .{
            s.statuses[@backingInt(CheckStatus.ok)],
            s.statuses[@backingInt(CheckStatus.invariant)],
            s.statuses[@backingInt(CheckStatus.deadlock)],
            s.statuses[@backingInt(CheckStatus.property)],
        },
    );
}

fn fuzz_vopr_plus(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.vopr_plus_iters > 0);
    assert(config.vopr_plus_iters < 1 << 31);
    var stats: VoprPlusStats = .{};
    const tlc: Tlc = .{ .path = config.tlc_path orelse "/", .work_dir = config.work_dir };
    var index: u32 = 0;
    while (index < config.vopr_plus_iters) : (index += 1) {
        const case = try generate_vopr_plus(bufs, config.seed +% index);
        const sampled = tlc_sampled_for(
            config.vopr_plus_iters,
            config.tlc_max,
            config.tlc_path != null,
            index,
            stats.tlc_checks,
        );
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const tlc_opt: ?*const Tlc = if (sampled) &tlc else null;
        const why_opt = check_vopr_plus_case(
            debug.allocator(),
            io,
            &case,
            config.work_dir,
            tlc_opt,
            &stats,
        ) catch |err| {
            _ = debug.deinit();
            try out.print("vopr-plus: seed {d}: oracle error: {s}\n", .{
                case.seed, @errorName(err),
            });
            return err;
        };
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "VOPR++ leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nVOPR++ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
        if (config.dump) try out.print("{s}{s}\n", .{ case.tla, case.cfg });
    }
    try print_vopr_plus_summary(out, config, &stats);
    return true;
}

// ==================================================================== driver

const default_work_dir: []const u8 = if (builtin.os.tag == .windows)
    "C:\\Windows\\Temp\\tiger-tla-fuzz"
else
    "/tmp/tiger-tla-fuzz";

pub const Config = struct {
    seed: u64 = 1,
    iters: u32 = 100,
    iters_set: bool = false,
    por_iters: u32 = 0,
    disk_iters: u32 = 0,
    symbolic_iters: u32 = 0,
    auto_sym_iters: u32 = 0,
    vopr_plus_iters: u32 = 0,
    family: ?Family = null,
    tlc_path: ?[]const u8 = null,
    tlc_max: u32 = 15,
    work_dir: []const u8 = default_work_dir,
    verbose: bool = false,
    /// Print every generated module and configuration (implies `verbose`).
    dump: bool = false,
};

pub const ConfigError = error{ MissingValue, BadNumber, BadFamily, UnknownOption, NotAbsolute };

const usage =
    \\usage: fuzzer [--seed N] [--iters N] [--por-iters N] [--por-fuzz]
    \\              [--disk-fuzz] [--disk-iters N]
    \\              [--symbolic-fuzz] [--symbolic-iters N]
    \\              [--auto-symmetry-fuzz] [--auto-sym-iters N]
    \\              [--vopr-plus] [--vopr-plus-iters N]
    \\              [--family small|wide|liveness|negative]
    \\              [--tlc /abs/path/to/tlc] [--tlc-max N] [--work-dir /abs/dir]
    \\              [--verbose] [--dump]
    \\
;

fn parse_iter_count(value: []const u8) ConfigError!u32 {
    assert(value.len <= std.math.maxInt(u32));
    const n = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
    if (n >= 1 << 31) return error.BadNumber;
    assert(n < 1 << 31);
    return n;
}

fn parse_flag_opt(arg: []const u8, config: *Config) bool {
    assert(arg.len <= std.math.maxInt(u32));
    assert(config.iters < 1 << 31);
    if (std.mem.eql(u8, arg, "--verbose") or std.mem.eql(u8, arg, "-v")) {
        config.verbose = true;
        return true;
    }
    if (std.mem.eql(u8, arg, "--dump")) {
        config.verbose = true;
        config.dump = true;
        return true;
    }
    if (std.mem.eql(u8, arg, "--por-fuzz")) {
        if (config.por_iters == 0) config.por_iters = 10_000;
        return true;
    }
    if (std.mem.eql(u8, arg, "--disk-fuzz")) {
        if (config.disk_iters == 0) config.disk_iters = 200;
        return true;
    }
    if (std.mem.eql(u8, arg, "--symbolic-fuzz")) {
        if (config.symbolic_iters == 0) config.symbolic_iters = 200;
        return true;
    }
    if (std.mem.eql(u8, arg, "--auto-symmetry-fuzz")) {
        if (config.auto_sym_iters == 0) config.auto_sym_iters = 500;
        return true;
    }
    if (std.mem.eql(u8, arg, "--vopr-plus")) {
        if (config.vopr_plus_iters == 0) config.vopr_plus_iters = 500;
        return true;
    }
    return false;
}

fn parse_value_opt(arg: []const u8, value: []const u8, config: *Config) ConfigError!void {
    assert(arg.len <= std.math.maxInt(u32));
    assert(value.len <= std.math.maxInt(u32));
    if (std.mem.eql(u8, arg, "--seed")) {
        config.seed = std.fmt.parseUnsigned(u64, value, 0) catch return error.BadNumber;
    } else if (std.mem.eql(u8, arg, "--iters")) {
        config.iters = try parse_iter_count(value);
        config.iters_set = true;
    } else if (std.mem.eql(u8, arg, "--por-iters")) {
        config.por_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--disk-iters")) {
        config.disk_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--symbolic-iters")) {
        config.symbolic_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--auto-sym-iters") or
        std.mem.eql(u8, arg, "--auto-symmetry-iters"))
    {
        config.auto_sym_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--vopr-plus-iters")) {
        config.vopr_plus_iters = try parse_iter_count(value);
    } else if (std.mem.eql(u8, arg, "--tlc-max")) {
        config.tlc_max = std.fmt.parseUnsigned(u32, value, 10) catch return error.BadNumber;
    } else if (std.mem.eql(u8, arg, "--family")) {
        config.family = std.meta.stringToEnum(Family, value) orelse return error.BadFamily;
    } else if (std.mem.eql(u8, arg, "--tlc")) {
        if (!std.fs.path.isAbsolute(value)) return error.NotAbsolute;
        config.tlc_path = value;
    } else if (std.mem.eql(u8, arg, "--work-dir")) {
        if (!std.fs.path.isAbsolute(value)) return error.NotAbsolute;
        config.work_dir = value;
    } else return error.UnknownOption;
}

pub fn parse_config(argv: []const []const u8) ConfigError!Config {
    assert(argv.len < 1 << 16);
    var config: Config = .{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (parse_flag_opt(arg, &config)) continue;
        if (i + 1 >= argv.len) return error.MissingValue;
        i += 1;
        try parse_value_opt(arg, argv[i], &config);
    }
    const special = config.por_iters > 0 or config.disk_iters > 0 or config.symbolic_iters > 0 or
        config.auto_sym_iters > 0 or config.vopr_plus_iters > 0;
    if (special and !config.iters_set) config.iters = 0;
    assert(std.fs.path.isAbsolute(config.work_dir));
    return config;
}

/// Spreads `tlc_max` Java TLC runs across the run with an odd stride (so every family shows up).
fn tlc_sampled(config: *const Config, index: u32, done: u32) bool {
    assert(index < config.iters);
    assert(done <= config.tlc_max);
    if (config.tlc_path == null or done >= config.tlc_max) return false;
    var stride = @max(config.iters / @max(config.tlc_max, 1), 1);
    if (stride > 1 and stride % 2 == 0) stride += 1;
    return index % stride == 0;
}

/// Runs every case; returns false (after printing the failing case) on the first failure.
fn fuzz(io: std.Io, config: *const Config, bufs: *Buffers, out: *Writer) !bool {
    assert(config.iters > 0);
    assert(config.tlc_path == null or std.fs.path.isAbsolute(config.tlc_path.?));
    var stats: Stats = .{};
    const tlc: Tlc = .{ .path = config.tlc_path orelse "/", .work_dir = config.work_dir };
    var index: u32 = 0;
    while (index < config.iters) : (index += 1) {
        const case = try generate(bufs, config.seed +% index, config.family);
        const sampled = tlc_sampled(config, index, stats.tlc);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const tlc_opt: ?*const Tlc = if (sampled) &tlc else null;
        const verdict = check_case(debug.allocator(), io, &case, tlc_opt) catch |err| {
            _ = debug.deinit();
            try out.print("fuzz: case seed {d}: Java TLC failed: {s}\n", .{
                case.seed, @errorName(err),
            });
            return err;
        };
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "the engine leaked memory" else verdict.failure;
        if (why) |reason| {
            try print_failure(out, &case, &verdict, reason);
            return false;
        }
        stats.record(&case, &verdict);
        if (config.verbose) try print_case(out, &case, &verdict);
        if (config.dump) try out.print("{s}{s}\n", .{ case.tla, case.cfg });
    }
    try print_summary(out, config, &stats);
    return true;
}

fn run_modes(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
    arena: Allocator,
) !bool {
    assert(config.iters < 1 << 31);
    assert(std.fs.path.isAbsolute(config.work_dir));
    var passed = true;
    if (config.iters > 0) passed = try fuzz(io, config, bufs, out);
    if (passed and config.por_iters > 0) passed = try fuzz_por(io, config, bufs, out, arena);
    if (passed and config.disk_iters > 0) passed = try fuzz_disk(io, config, bufs, out);
    if (passed and config.symbolic_iters > 0) passed = try fuzz_symbolic(io, config, bufs, out);
    if (passed and config.auto_sym_iters > 0) passed = try fuzz_auto_sym(io, config, bufs, out);
    if (passed and config.vopr_plus_iters > 0) passed = try fuzz_vopr_plus(io, config, bufs, out);
    return passed;
}

pub fn main(init: std.process.Init.Minimal) !void {
    // Spawning Java TLC allocates and needs the environment (the tlc script runs `env bash`).
    var io_threaded: std.Io.Threaded = .init(std.heap.smp_allocator, .{ .environ = init.environ });
    defer io_threaded.deinit();
    const io = io_threaded.io();
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.args.toSlice(arena);
    assert(args.len >= 1);
    var buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buf);
    const out = &stdout.interface;
    const config = parse_config(args[1..]) catch |err| {
        try out.print("fuzzer: {s}\n{s}", .{ @errorName(err), usage });
        try out.flush();
        std.process.exit(2);
    };
    assert(config.iters < 1 << 31);
    if (config.iters == 0 and config.por_iters == 0 and config.disk_iters == 0 and
        config.symbolic_iters == 0 and config.auto_sym_iters == 0 and
        config.vopr_plus_iters == 0) return;
    const bufs = try arena.create(Buffers);
    const passed = run_modes(io, &config, bufs, out, arena) catch |err| {
        try out.flush();
        return err;
    };
    try out.flush();
    if (!passed) std.process.exit(1);
}

// ==================================================================== tests

const testing = std.testing;

test "fuzzer: generation is deterministic per seed and differs across seeds" {
    const gpa = testing.allocator;
    const a = try gpa.create(Buffers);
    defer gpa.destroy(a);
    const b = try gpa.create(Buffers);
    defer gpa.destroy(b);
    var seed: u64 = 100;
    while (seed < 140) : (seed += 1) {
        const first = try generate(a, seed, null);
        const again = try generate(b, seed, null);
        try testing.expectEqualStrings(first.tla, again.tla);
        try testing.expectEqualStrings(first.cfg, again.cfg);
        try testing.expectEqual(first.family, again.family);
        const next = try generate(b, seed + 1, first.family);
        try testing.expect(!std.mem.eql(u8, first.tla, next.tla));
    }
}

test "fuzzer: wide plans stay packable and bounded across 400 seeds" {
    var seen: [4]bool = @splat(false);
    var seed: u64 = 0;
    while (seed < 400) : (seed += 1) {
        var prng = std.Random.DefaultPrng.init(seed);
        var plan: Plan = .{ .family = .wide };
        plan_wide(prng.random(), &plan);
        const bits = plan.bits();
        try testing.expect(bits <= packed_bits_max);
        try testing.expect(plan.count <= vars_max);
        try testing.expect(plan.budget >= 1 and plan.budget <= 3);
        try testing.expect(bits >= 64);
        seen[@min(bits / 128, 3)] = true;
    }
    // Every band shows up: below 128 bits, 128..255, 256..383 and 384..511.
    try testing.expect(seen[0] and seen[1] and seen[2] and seen[3]);
}

test "fuzzer: known verdicts follow from the plan" {
    var plan: Plan = .{ .family = .negative };
    plan.push(.{ .kind = .integer, .mode = .saturate, .lo = 0, .hi = 3 });
    try testing.expectEqual(CheckStatus.deadlock, derive_expect(&plan).?);
    plan.deadlock = .off;
    try testing.expectEqual(CheckStatus.ok, derive_expect(&plan).?);
    plan.inv = .reach;
    try testing.expectEqual(CheckStatus.invariant, derive_expect(&plan).?);
    plan.inv = .none;
    plan.deadlock = .on;
    plan.vars[0].mode = .cycle;
    try testing.expectEqual(@as(?CheckStatus, null), derive_expect(&plan));
    try testing.expectEqual(@as(u32, 2), plan.vars[0].bits());
    try testing.expectEqual(@as(u64, 15), sequences(2, 3));
}

test "fuzzer: TLC output parsing reads the final counts and the depth" {
    const text =
        \\Progress(4) at 2026-12-01 13:46:38: 1,537 states generated, 444 distinct states found
        \\Finished computing initial states: 1 distinct state generated at 2026-12-01.
        \\1537 states generated, 444 distinct states found, 0 states left on queue.
        \\The depth of the complete state graph search is 4.
        \\
    ;
    var out: TlcObserved = .{ .exit_code = 12 };
    parse_tlc(text, &out);
    try testing.expectEqual(@as(?u64, 1537), out.generated);
    try testing.expectEqual(@as(?u64, 444), out.distinct);
    try testing.expectEqual(@as(?u32, 4), out.depth);
    var none: TlcObserved = .{ .exit_code = 150 };
    parse_tlc("Parse error\n", &none);
    try testing.expectEqual(@as(?u64, null), none.generated);
}

test "fuzzer: command-line parsing" {
    const config = try parse_config(&.{ "--seed", "0x10", "--iters", "7", "--family", "wide" });
    try testing.expectEqual(@as(u64, 16), config.seed);
    try testing.expectEqual(@as(u32, 7), config.iters);
    try testing.expectEqual(Family.wide, config.family.?);
    try testing.expectError(error.NotAbsolute, parse_config(&.{ "--tlc", "tools/tlc" }));
    try testing.expectError(error.MissingValue, parse_config(&.{"--seed"}));
    try testing.expectError(error.UnknownOption, parse_config(&.{ "--nope", "1" }));
    try testing.expectError(error.BadFamily, parse_config(&.{ "--family", "huge" }));
    const por_cfg = try parse_config(&.{ "--seed", "7", "--por-iters", "50" });
    try testing.expectEqual(@as(u32, 0), por_cfg.iters);
    try testing.expectEqual(@as(u32, 50), por_cfg.por_iters);
    const sym_cfg = try parse_config(&.{ "--symbolic-fuzz", "--symbolic-iters", "40" });
    try testing.expectEqual(@as(u32, 0), sym_cfg.iters);
    try testing.expectEqual(@as(u32, 40), sym_cfg.symbolic_iters);
    const asym_cfg = try parse_config(&.{ "--auto-symmetry-fuzz", "--auto-sym-iters", "25" });
    try testing.expectEqual(@as(u32, 0), asym_cfg.iters);
    try testing.expectEqual(@as(u32, 25), asym_cfg.auto_sym_iters);
    const vp_def = try parse_config(&.{"--vopr-plus"});
    try testing.expectEqual(@as(u32, 0), vp_def.iters);
    try testing.expectEqual(@as(u32, 500), vp_def.vopr_plus_iters);
    const vp_cfg = try parse_config(&.{ "--vopr-plus", "--vopr-plus-iters", "42" });
    try testing.expectEqual(@as(u32, 0), vp_cfg.iters);
    try testing.expectEqual(@as(u32, 42), vp_cfg.vopr_plus_iters);
}

test "fuzzer: 24 --auto-symmetry-fuzz cases agree with unreduced without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: AutoSymStats = .{};
    var i: u32 = 0;
    while (i < 24) : (i += 1) {
        const case = try generate_auto_sym_case(bufs, 0xA500 + i);
        if (check_auto_sym_case(gpa, testing.io, &case, &stats)) |why| {
            std.debug.print(
                "AUTO-SYM TEST FAIL seed={d}: {s}\n{s}\n",
                .{ case.seed, why, case.tla },
            );
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(@as(u32, 24), stats.cases);
    try testing.expect(stats.active > 0 and stats.fallback > 0);
}

test "fuzzer: 32 Mode B (--por) concurrent cases agree with Mode A without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: PorFuzzStats = .{};
    defer stats.deinit(gpa);
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const case = try generate_por_case(bufs, 0xB000 + i);
        const why = try check_por_case(gpa, testing.io, &case, (i % 8) == 0, &stats, gpa);
        if (why) |reason| {
            std.debug.print("POR TEST FAIL seed={d}: {s}\n{s}\n", .{ case.seed, reason, case.tla });
            return error.TestUnexpectedResult;
        }
        stats.cases += 1;
    }
    try testing.expectEqual(@as(u32, 32), stats.cases);
    try testing.expect(stats.active_checks > 0);
    try testing.expect(stats.reduced_checks > 0);
}

test "fuzzer: 32 seeds across all families agree on every oracle without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: Stats = .{};
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const family: Family = @fromBackingInt(@intCast(i % family_count));
        const case = try generate(bufs, 0x5eed_0000 + i, family);
        const verdict = try check_case(gpa, testing.io, &case, null);
        if (verdict.failure) |why| {
            var aw: std.Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            try print_failure(&aw.writer, &case, &verdict, why);
            std.debug.print("{s}", .{aw.written()});
            return error.TestUnexpectedResult;
        }
        stats.record(&case, &verdict);
    }
    for (stats.families) |n| try testing.expectEqual(@as(u32, 8), n);
    try testing.expect(stats.bitpack >= 8);
    try testing.expect(stats.wide_packed_total() >= 2);
    try testing.expect(stats.statuses[@backingInt(CheckStatus.property)] >= 1);
    try testing.expect(stats.live_ok >= 1);
    try testing.expect(stats.expected >= 8);
}

test "fuzzer: the oracles flag every kind of disagreement" {
    const case: Case = .{
        .seed = 1,
        .family = .negative,
        .bits = 3,
        .vars = 1,
        .expect = .deadlock,
        .tla = "x",
        .cfg = "y",
    };
    const base: Observed = .{ .status = .deadlock, .exit_code = 11, .generated = 9, .distinct = 7 };
    var v: Verdict = .{ .compare_w1 = base, .compare_w4 = base, .auto_w1 = base };
    try testing.expectEqual(@as(?[]const u8, null), engine_failure(&case, &v));
    v.compare_w4.tier_mismatch = true;
    try testing.expect(engine_failure(&case, &v) != null);
    v.compare_w4 = base;
    v.auto_w1.distinct = 8;
    try testing.expect(engine_failure(&case, &v) != null);
    v.auto_w1 = base;
    var unexpected = case;
    unexpected.expect = .ok;
    try testing.expect(engine_failure(&unexpected, &v) != null);
    v.tlc = .{ .exit_code = 11, .generated = 9, .distinct = 7, .depth = 0 };
    try testing.expectEqual(@as(?[]const u8, null), tlc_failure(&v));
    v.tlc.?.generated = 10;
    try testing.expect(tlc_failure(&v) != null);
    v.tlc = .{ .exit_code = 12, .initial_violation = true };
    try testing.expect(tlc_failure(&v) != null);
}

test "fuzzer: TLC initial-state violations print no counts and are recognized" {
    var out: TlcObserved = .{ .exit_code = 12 };
    parse_tlc("Error: Invariant Inv is violated by the initial state:\nx = 1\n", &out);
    try testing.expect(out.initial_violation);
    try testing.expectEqual(@as(?u64, null), out.generated);
    const first: Observed = .{ .status = .invariant, .exit_code = 12, .generated = 1, .depth = 1 };
    const v: Verdict = .{
        .compare_w1 = first,
        .compare_w4 = first,
        .auto_w1 = first,
        .tlc = out,
    };
    try testing.expectEqual(@as(?[]const u8, null), tlc_failure(&v));
}

test "fuzzer: 32 forced-spill -store (w=1, w=4) cases match RAM BFS without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(work_dir);
    const families = [_]Family{ .small, .wide, .negative };
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const case = try generate(bufs, 0xD15C_0000 + i, families[i % families.len]);
        if (try check_disk_case(gpa, testing.io, &case, work_dir)) |why| {
            std.debug.print("DISK FUZZ TEST FAIL seed={d}: {s}\n{s}\n", .{
                case.seed, why, case.tla,
            });
            return error.TestUnexpectedResult;
        }
    }
}

test "fuzzer: 32 Mode C (--symbolic) cases agree with Mode A without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var stats: SymFuzzStats = .{};
    var i: u32 = 0;
    while (i < 32) : (i += 1) {
        const case = try generate_sym_case(bufs, 0x57B0_0000 + i);
        if (check_sym_case(gpa, testing.io, &case, &stats)) |why| {
            std.debug.print("SYMBOLIC FUZZ TEST FAIL seed={d}: {s}\n{s}\n{s}\n", .{
                case.seed, why, case.tla, case.cfg,
            });
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(@as(u32, 32), stats.cases);
    try testing.expect(stats.ok_proved > 0);
    try testing.expect(stats.inv_found > 0 or stats.dl_found > 0);
}

test "fuzzer: VOPR++ generator covers all families and rich constructs deterministically" {
    const gpa = testing.allocator;
    const a = try gpa.create(Buffers);
    defer gpa.destroy(a);
    const b = try gpa.create(Buffers);
    defer gpa.destroy(b);
    var seen_fam: [vopr_plus_family_count]u32 = @splat(0);
    var seen_sym: u32 = 0;
    var seen_view: u32 = 0;
    var seen_act: u32 = 0;
    var seen_live: u32 = 0;
    var seen_bags: u32 = 0;
    var seen_inst: u32 = 0;
    var seen_choose: u32 = 0;
    var seen_subseq: u32 = 0;
    var i: u32 = 0;
    while (i < 60) : (i += 1) {
        const c1 = try generate_vopr_plus(a, 0x7000 + i);
        const c2 = try generate_vopr_plus(b, 0x7000 + i);
        try testing.expectEqualStrings(c1.tla, c2.tla);
        try testing.expectEqualStrings(c1.cfg, c2.cfg);
        seen_fam[@backingInt(c1.family)] += 1;
        if (c1.flags.has_symmetry) seen_sym += 1;
        if (c1.flags.has_view) seen_view += 1;
        if (c1.flags.has_action_constraint) seen_act += 1;
        if (c1.flags.has_liveness) seen_live += 1;
        if (std.mem.indexOf(u8, c1.tla, "Bags") != null) seen_bags += 1;
        if (std.mem.indexOf(u8, c1.tla, "INSTANCE VoprHelper WITH") != null) seen_inst += 1;
        if (std.mem.indexOf(u8, c1.tla, "CHOOSE ") != null) seen_choose += 1;
        if (std.mem.indexOf(u8, c1.tla, "SubSeq(") != null) seen_subseq += 1;
    }
    for (seen_fam) |n| try testing.expectEqual(@as(u32, 10), n);
    try testing.expect(seen_sym > 0 and seen_view > 0 and seen_act > 0 and seen_live > 0);
    try testing.expect(seen_bags > 0 and seen_inst > 0 and seen_choose > 0 and seen_subseq > 0);
}

test "fuzzer: 24 VOPR++ cases agree across Tier1/Tier2/w4/auto-sym/-store without leaks" {
    const gpa = testing.allocator;
    const bufs = try gpa.create(Buffers);
    defer gpa.destroy(bufs);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const work_dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(work_dir);
    var stats: VoprPlusStats = .{};
    var i: u32 = 0;
    while (i < 24) : (i += 1) {
        const case = try generate_vopr_plus(bufs, 0x7100 + i);
        if (try check_vopr_plus_case(gpa, testing.io, &case, work_dir, null, &stats)) |why| {
            std.debug.print("VOPR++ TEST FAIL seed={d} ({s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), why, case.tla, case.cfg,
            });
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(@as(u32, 24), stats.cases);
    try testing.expectEqual(@as(u32, 24), stats.disk_checks);
    try testing.expectEqual(@as(u32, 24), stats.w4_checks);
    try testing.expect(stats.bitpack_hits > 0);
    try testing.expect(stats.auto_sym_active > 0);
    try testing.expect(stats.with_symmetry > 0 and stats.with_liveness > 0);
    try testing.expect(stats.with_action_constraint > 0);
}
