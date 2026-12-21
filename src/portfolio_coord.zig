//! Shared race coordinator: obligation coverage manifests and the atomic winner claim.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const btor2 = @import("btor2.zig");
const dst_yield = @import("dst_yield.zig");
const eval = @import("eval.zig");
const pt = @import("portfolio_types.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;
const WinnerKind = pt.WinnerKind;

pub const WorkerCoverage = struct {
    invariants: bool = false,
    assumes: bool = false,
    deadlock: bool = false,
    action_props: bool = false,
    init_props: bool = false,
    temporal_props: bool = false,
    postconditions: bool = false,
    possible: bool = false,
};

pub const ObligationManifest = struct {
    invariants: bool = false,
    assumes: bool = false,
    deadlock: bool = false,
    action_props: bool = false,
    init_props: bool = false,
    temporal_props: bool = false,
    postconditions: bool = false,
    possible: bool = false,

    pub fn from_env(env: *const ModelEnv, opts: types.CheckOptions) ObligationManifest {
        assert(env.frozen);
        assert(opts.workers >= 1);
        assert(env.possible.items.len == env.possible_is_action.items.len);
        return .{
            .invariants = env.invariants.items.len > 0,
            .assumes = env_has_assumes(env),
            .deadlock = opts.check_deadlock and env.check_deadlock,
            .action_props = env.implied_actions.items.len > 0,
            .init_props = env.implied_inits.items.len > 0,
            .temporal_props = env.live_props.items.len > 0,
            .postconditions = env.postconditions.items.len > 0,
            .possible = env.possible.items.len > 0,
        };
    }

    pub fn satisfies(
        self: ObligationManifest,
        res: *const types.CheckResult,
        cov: WorkerCoverage,
    ) bool {
        assert(res.status == .ok);
        assert(res.symbolic_proved);
        if (self.invariants and !cov.invariants) return false;
        if (self.assumes and !cov.assumes) return false;
        if (self.deadlock and !cov.deadlock) return false;
        if (self.action_props and !cov.action_props) return false;
        if (self.init_props and !cov.init_props) return false;
        if (self.temporal_props and !cov.temporal_props) return false;
        if (self.postconditions and !cov.postconditions) return false;
        if (self.possible and !cov.possible) return false;
        return true;
    }
};

fn env_has_assumes(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.mod_reachable.items.len == env.store.modules.items.len);
    for (env.store.modules.items, 0..) |mod, m| {
        if (!env.mod_reachable.items[m]) continue;
        const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &env.store.assumes, mod.assumes);
        for (assumes) |a| {
            if (!a.is_axiom) return true;
        }
    }
    return false;
}

pub fn ic3_can_cover(env: *const ModelEnv, m: ObligationManifest) bool {
    assert(env.frozen);
    assert(m.action_props == (env.implied_actions.items.len > 0));
    assert(m.temporal_props == (env.live_props.items.len > 0));
    const unsupported = m.action_props or
        m.init_props or
        m.temporal_props or
        m.postconditions or
        m.possible;
    return !unsupported and btor2.unencoded_obligation(env) == null;
}

pub fn ic3_worker_coverage(
    env: *const ModelEnv,
    manifest: ObligationManifest,
    res: *const types.CheckResult,
    deadlock_encoded: bool,
) WorkerCoverage {
    assert(env.frozen);
    assert(!res.symbolic_proved or res.status == .ok);
    const proved = res.status == .ok and res.symbolic_proved;
    return .{
        .invariants = proved and manifest.invariants and env.invariants.items.len > 0,
        .assumes = env.assumptions_checked,
        .deadlock = proved and manifest.deadlock and deadlock_encoded,
    };
}

pub const RaceState = enum(u8) {
    running = 0,
    hunter_bug = 1,
    bfs_done = 2,
    ic3_done = 3,
};

pub const RaceCoord = struct {
    done: std.atomic.Value(u8) = .init(@backingInt(RaceState.running)),
    stop_bfs: ?*bool = null,
    manifest: ObligationManifest = .{},
    lock: std.atomic.Mutex = .unlocked,
    winner: WinnerKind = .none,
    winner_hunter_id: u32 = 0,
    winner_result: ?types.CheckResult = null,
    hunter_states: std.atomic.Value(u64) = .init(0),
    hunter_traces: std.atomic.Value(u64) = .init(0),

    pub fn is_done(self: *const RaceCoord) bool {
        const s = self.done.load(.acquire);
        assert(s <= @backingInt(RaceState.ic3_done));
        return s != @backingInt(RaceState.running);
    }

    fn signal_stop_bfs(self: *RaceCoord) void {
        assert(self.is_done());
        if (self.stop_bfs) |flag| {
            @atomicStore(bool, flag, true, .release);
        }
        assert(self.stop_bfs == null or @atomicLoad(bool, self.stop_bfs.?, .acquire));
    }

    /// Soundness: hunters may ONLY claim victory with a verified non-`.ok` counterexample!
    pub fn try_claim_bug(
        self: *RaceCoord,
        gpa: Allocator,
        kind: WinnerKind,
        hunter_id: u32,
        res: *types.CheckResult,
    ) bool {
        assert(kind == .hunter_walk or kind == .hunter_beam);
        assert(res.status != .ok);
        dst_yield.yield_point(.coord_bug_before_cas);
        if (self.done.cmpxchgStrong(
            @backingInt(RaceState.running),
            @backingInt(RaceState.hunter_bug),
            .acq_rel,
            .acquire,
        ) != null) {
            res.deinit(gpa);
            return false;
        }
        dst_yield.yield_point(.coord_bug_before_stop);
        self.signal_stop_bfs();
        dst_yield.yield_point(.coord_bug_before_lock);
        spin_lock(&self.lock);
        defer spin_unlock(&self.lock);
        self.winner = kind;
        self.winner_hunter_id = hunter_id;
        self.winner_result = res.*;
        res.* = .{};
        return true;
    }

    /// Soundness: BFS may ONLY declare `.ok` if it was NOT cancelled mid-search!
    pub fn try_claim_bfs(self: *RaceCoord, gpa: Allocator, res: *types.CheckResult) bool {
        assert(res.distinct <= res.generated or res.generated == 0);
        const cancelled = if (self.stop_bfs) |flag|
            @atomicLoad(bool, flag, .acquire)
        else
            false;
        dst_yield.yield_point(.coord_bfs_after_cancel_check);
        if (cancelled and res.status == .ok) {
            res.deinit(gpa);
            return false;
        }
        dst_yield.yield_point(.coord_bfs_before_cas);
        if (self.done.cmpxchgStrong(
            @backingInt(RaceState.running),
            @backingInt(RaceState.bfs_done),
            .acq_rel,
            .acquire,
        ) != null) {
            res.deinit(gpa);
            return false;
        }
        dst_yield.yield_point(.coord_bfs_before_lock);
        spin_lock(&self.lock);
        defer spin_unlock(&self.lock);
        self.winner = .bfs;
        self.winner_result = res.*;
        res.* = .{};
        return true;
    }

    /// Soundness: IC3 may claim `.ok` ONLY when `symbolic_proved` and `manifest.satisfies(cov)`,
    /// or a verified bug status. Uncovered obligations never stop sibling BFS workers.
    pub fn try_claim_ic3(
        self: *RaceCoord,
        gpa: Allocator,
        res: *types.CheckResult,
        cov: WorkerCoverage,
    ) bool {
        assert(res.distinct <= res.generated or res.generated == 0);
        assert(!res.symbolic_proved or res.status == .ok);
        const valid_pass = res.status == .ok and
            res.symbolic_proved and
            self.manifest.satisfies(res, cov);
        const valid_bug = switch (res.status) {
            .invariant, .deadlock, .property, .action_property, .assumption, .assertion => true,
            .ok, .parse_error, .config_error, .runtime_error, .tautology => false,
        };
        if (!valid_pass and !valid_bug) {
            res.deinit(gpa);
            return false;
        }
        dst_yield.yield_point(.coord_ic3_before_cas);
        if (self.done.cmpxchgStrong(
            @backingInt(RaceState.running),
            @backingInt(RaceState.ic3_done),
            .acq_rel,
            .acquire,
        ) != null) {
            res.deinit(gpa);
            return false;
        }
        dst_yield.yield_point(.coord_ic3_before_stop);
        self.signal_stop_bfs();
        dst_yield.yield_point(.coord_ic3_before_lock);
        spin_lock(&self.lock);
        defer spin_unlock(&self.lock);
        self.winner = .ic3;
        self.winner_result = res.*;
        res.* = .{};
        return true;
    }
};

pub fn spin_lock(m: *std.atomic.Mutex) void {
    var spins: u64 = 0;
    while (!m.tryLock()) : (spins += 1) {
        std.atomic.spinLoopHint();
    }
    assert(spins < std.math.maxInt(u64));
}

pub fn spin_unlock(m: *std.atomic.Mutex) void {
    assert(@atomicLoad(std.atomic.Mutex, m, .unordered) == .locked);
    m.unlock();
}
