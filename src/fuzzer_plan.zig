//! Fuzzer case plans: families, variable shapes, bounds and the known-verdict derivation.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const Random = std.Random;
const CheckStatus = types.CheckStatus;

pub const tla_capacity: usize = 96 * 1024;

const cfg_capacity: usize = 1024;

/// The bitpack tier packs at most 64 variables; the wide family stays a few below.
pub const vars_max: u32 = 60;

/// The bitpack layout must stay below 512 bits.
pub const packed_bits_max: u32 = 511;

/// The first width fasttlc cannot pack.
pub const wide_bits_min: u32 = 128;

/// Upper bounds on the estimated state space, so each case finishes in milliseconds.
const states_small_max: u64 = 2000;

const states_live_max: u64 = 300;

pub const message_capacity: usize = 240;

pub const tlc_output_max: usize = 64 << 20;

pub const tlc_timeout_s: i64 = 600;

pub const module_name = "FuzzSpec";

pub const status_count = @typeInfo(CheckStatus).@"enum".field_names.len;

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

pub const family_count = @typeInfo(Family).@"enum".field_names.len;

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
pub const Var = struct {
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
    pub fn bits(v: Var) u32 {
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
pub fn sequences(n: u64, len: u32) u64 {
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
pub const Plan = struct {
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

    pub fn push(plan: *Plan, v: Var) void {
        assert(plan.count < vars_max);
        assert(v.lo < v.hi);
        plan.vars[plan.count] = v;
        plan.count += 1;
    }

    pub fn slice(plan: *const Plan) []const Var {
        assert(plan.count <= vars_max);
        assert(plan.budget == 0 or plan.vars[0].mode == .budget);
        return plan.vars[0..plan.count];
    }

    pub fn bits(plan: *const Plan) u32 {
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
    pub fn first_action(plan: *const Plan) u32 {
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
    assert(wanted >= 1);
    assert(wanted <= 8);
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

pub fn plan_small(rng: Random, plan: *Plan) void {
    assert(plan.count == 0);
    plan_vars(rng, plan, rng.intRangeAtMost(u32, 1, 6), states_small_max);
    plan.halt = rng.uintLessThan(u8, 3) == 0;
    plan.inv = if (rng.boolean()) .random else .none;
    plan.cons = if (rng.uintLessThan(u8, 4) == 0) .random else .none;
    plan.deadlock = rng.enumValue(Deadlock);
    assert(!plan.live);
    assert(plan.bits() < wide_bits_min);
}

pub fn plan_liveness(rng: Random, plan: *Plan) void {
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
pub fn plan_negative(rng: Random, plan: *Plan) void {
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
pub fn plan_wide(rng: Random, plan: *Plan) void {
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
    assert(plan.budget >= 1);
    assert(plan.budget <= plan.vars[0].hi);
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
    assert(budget >= 1);
    assert(budget <= 3);
    return budget;
}

/// Roughly the multisets of at most `steps` choices among `choices`: sum of c^s / s!.
fn budget_states(choices: u64, steps: u32) u64 {
    assert(choices >= 1);
    assert(steps >= 1);
    assert(steps <= 3);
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
pub fn derive_expect(plan: *const Plan) ?CheckStatus {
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
