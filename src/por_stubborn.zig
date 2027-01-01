//! Runtime state-dependent stubborn set selector for Mode B (`--por`).
//!
//! Computes a Valmari strong stubborn set `T` rooted at an invisible seed action `seed` using
//! precomputed static dependence bitsets `dep[a]` and 5ns read-only guard evaluation (`NES`).
//! Pure read-only over `PorPlan` and `ValuePool`; safe in both serial and parallel BFS workers.

const std = @import("std");
const assert = std.debug.assert;
const por_const = @import("por_const.zig");
const por_guards = @import("por_guards.zig");
const por_types = @import("por_types.zig");
const value = @import("value.zig");

const ActSet = por_const.ActSet;
const ActionGuards = por_types.ActionGuards;
const ConstArena = por_const.ConstArena;
const GuardBranch = por_types.GuardBranch;
const PorGuardAtom = por_types.PorGuardAtom;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;

pub const StubbornCtx = struct {
    n_acts: u16,
    dep: []const ActSet,
    action_invisible: []const bool,
    consts: *const ConstArena,
    guard_atoms: []const PorGuardAtom,
    guard_branches: []const GuardBranch,
    action_guards: []const ActionGuards,
};

pub const StubbornResult = struct {
    t_set: ActSet,
    maybe_en: ActSet,
};

/// Attempts to compute a proper, invisible stubborn set rooted at `seed` in state `cur`.
/// Returns `null` if `seed` is definitely disabled, if closure pulls in a potentially-enabled
/// visible/non-closed action, or if `maybe_en` covers all actions (no reduction possible).
pub fn compute_stubborn_set(
    ctx: StubbornCtx,
    pool: *const ValuePool,
    cur: []const ValueId,
    seed: u16,
) ?StubbornResult {
    assert(seed < ctx.n_acts);
    assert(ctx.n_acts <= por_types.max_por_actions);
    if (!ctx.action_invisible[seed]) return null;
    if (por_guards.eval_action_disabled(
        ctx.consts,
        ctx.guard_atoms,
        ctx.guard_branches,
        ctx.action_guards[seed],
        pool,
        cur,
        ActSet.empty,
    ) != null) {
        return null;
    }
    var t_set: ActSet = .empty;
    var work: ActSet = .empty;
    var maybe_en: ActSet = .empty;
    t_set.set(seed);
    work.set(seed);
    var steps: u32 = 0;
    while (work.pop_first()) |x| : (steps += 1) {
        assert(steps < por_types.max_por_actions);
        assert(x < ctx.n_acts);
        if (x != seed) {
            if (por_guards.eval_action_disabled(
                ctx.consts,
                ctx.guard_atoms,
                ctx.guard_branches,
                ctx.action_guards[x],
                pool,
                cur,
                t_set,
            )) |nes| {
                const fresh = nes.diff(t_set);
                t_set.union_with(fresh);
                work.union_with(fresh);
                continue;
            }
        }
        if (!ctx.action_invisible[x]) return null;
        maybe_en.set(x);
        const fresh = ctx.dep[x].diff(t_set);
        t_set.union_with(fresh);
        work.union_with(fresh);
    }
    if (maybe_en.is_empty() or t_set.count() >= ctx.n_acts) return null;
    return .{ .t_set = t_set, .maybe_en = maybe_en };
}
