//! CSR liveness checking for TLA+ temporal properties.
//!
//! A hash-consed flat `TempExprPool` holds temporal formulas (structurally equal formulas share one
//! `TempId`). `normalize_temporal` pushes negation inward, simplifies, expands into DNF and splits
//! every disjunct into a Possible Error Model (PEM: `ae_state`, `ae_action` and `ea` constraints)
//! plus a residual formula that is compiled into a particle tableau. `check_liveness` searches the
//! product of a `types.CsrGraph` (plus implicit stuttering steps) and each tableau with an
//! iterative Tarjan SCC, and reconstructs a shortest stem plus cycle lasso for a fair violating
//! component.
//!
//! There is no recursion anywhere: every tree or graph walk uses an explicit stack. Formula atoms
//! use `GraphEvaluator`, so general and bitpacked backends share it without importing either.

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");
const types = @import("types.zig");

const liveness_checker = @import("liveness_checker.zig");
const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_safety = @import("liveness_safety.zig");
const liveness_search = @import("liveness_search.zig");

pub const TempId = liveness_pool.TempId;
pub const invalid_id = liveness_pool.invalid_id;
pub const level_constant = liveness_pool.level_constant;
pub const level_state = liveness_pool.level_state;
pub const level_action = liveness_pool.level_action;
pub const level_temporal = liveness_pool.level_temporal;
pub const EvalError = liveness_pool.EvalError;
pub const Error = liveness_pool.Error;
pub const Range = liveness_pool.Range;
pub const TempKind = liveness_pool.TempKind;
pub const TempNode = liveness_pool.TempNode;
pub const AtomKind = liveness_pool.AtomKind;
pub const AtomInfo = liveness_pool.AtomInfo;
pub const TempExprPool = liveness_pool.TempExprPool;
pub const StreettPair = liveness_normalize.StreettPair;
pub const Pem = liveness_normalize.Pem;
pub const FormKind = liveness_normalize.FormKind;
pub const Particle = liveness_normalize.Particle;
pub const Tableau = liveness_normalize.Tableau;
pub const Group = liveness_normalize.Group;
pub const Normalized = liveness_normalize.Normalized;
pub const normalize_temporal = liveness_normalize.normalize_temporal;
pub const Checker = liveness_checker.Checker;
pub const SharedEnabledBits = liveness_checker.SharedEnabledBits;
pub const build_safety_tableau = liveness_safety.build_safety_tableau;
pub const SafetyEval = liveness_safety.SafetyEval;
pub const eval_state_temp = liveness_safety.eval_state_temp;
pub const tableau_matches_state = liveness_safety.tableau_matches_state;
pub const match_init_safety_tf = liveness_safety.match_init_safety_tf;
pub const SafetyHit = liveness_safety.SafetyHit;
pub const SafetyTracker = liveness_safety.SafetyTracker;
pub const SafetyMonitor = liveness_safety.SafetyMonitor;

const particles_max = liveness_pool.particles_max;
const Search = liveness_search.Search;

const product_max: u64 = 1 << 31;

comptime {
    assert(product_max < invalid_id);
}

// ---- graph evaluation interface ----

/// Complete rows are directly readable. Only misses consult the partial rows,
/// where one validity bit covers a word of 64 states or edges.
pub const BitTable = struct {
    slices: []const []const u64 = &.{},
    partial: []const Partial = &.{},

    pub const Partial = struct {
        bits: []const u64 = &.{},
        valid: []const u64 = &.{},
    };

    pub inline fn all_valid(self: *const BitTable, id: u32) bool {
        assert(id < invalid_id);
        assert(self.partial.len == 0 or self.partial.len == self.slices.len);
        return id < self.slices.len and self.slices[id].len > 0;
    }

    pub inline fn lookup(self: *const BitTable, id: u32, item: u32) ?bool {
        assert(id < invalid_id);
        assert(item < invalid_id);
        const w = item >> 6;
        if (self.all_valid(id)) {
            assert(w < self.slices[id].len);
            return self.slices[id][w] & (@as(u64, 1) << @truncate(item)) != 0;
        }
        if (id >= self.partial.len) return null;
        const row = self.partial[id];
        if (row.valid.len == 0 or row.valid[w >> 6] & (@as(u64, 1) << @truncate(w)) == 0) {
            return null;
        }
        assert(w < row.bits.len);
        return row.bits[w] & (@as(u64, 1) << @truncate(item)) != 0;
    }
};

/// Evaluates formula atoms against the states of a `types.CsrGraph`. `atom_id` is the `ext_id`
/// the atom was registered with in the `TempExprPool`. `act_id` is the graph's action index for
/// the edge, or -1 for an implicit stuttering step (then `src_idx == dst_idx`).
pub const GraphEvaluator = struct {
    ctx: *const anyopaque,
    state_atom_fn: *const fn (ctx: *const anyopaque, state_idx: u32, atom_id: u32) EvalError!bool,
    action_atom_fn: *const fn (
        ctx: *const anyopaque,
        src_idx: u32,
        dst_idx: u32,
        act_id: i32,
        edge_csr: u32,
        atom_id: u32,
    ) EvalError!bool,
    enabled_angle_fn: *const fn (
        ctx: *const anyopaque,
        state_idx: u32,
        atom_id: u32,
    ) EvalError!bool,
    /// Optional precomputed 1-bit-per-state bitsets for `.state_pred` / `.enabled_angle`,
    /// and 1-bit-per-edge bitsets for `.action_pred`, all indexed by `ext_id`.
    state_bits: BitTable = .{},
    enabled_bits: BitTable = .{},
    action_bits: BitTable = .{},

    pub fn state_atom(self: GraphEvaluator, state_idx: u32, atom_id: u32) EvalError!bool {
        assert(state_idx < invalid_id);
        assert(atom_id < invalid_id);
        return self.state_atom_fn(self.ctx, state_idx, atom_id);
    }

    pub fn action_atom(
        self: GraphEvaluator,
        src: u32,
        dst: u32,
        act_id: i32,
        edge_csr: u32,
        atom_id: u32,
    ) EvalError!bool {
        assert(src < invalid_id);
        assert(dst < invalid_id);
        if (act_id < 0) assert(src == dst);
        return self.action_atom_fn(self.ctx, src, dst, act_id, edge_csr, atom_id);
    }

    pub fn enabled_angle(self: GraphEvaluator, state_idx: u32, atom_id: u32) EvalError!bool {
        assert(state_idx < invalid_id);
        assert(atom_id < invalid_id);
        return self.enabled_angle_fn(self.ctx, state_idx, atom_id);
    }
};

/// The state graph seen by liveness: de-duplicated successors plus a stuttering self-loop
/// (action -1) on every state, including those with real self-loops.
pub const LiveGraph = struct {
    state_count: u32,
    // Borrowed slices exclude synthetic edges. All public edge IDs include them.
    borrowed: bool = false,
    edge_start: []u32,
    edge_to: []u32,
    edge_act: []i32,
    edge_csr: []u32,

    const EdgeMark = struct {
        src: u32,
        act: i32,
    };
    const multi_act_sentinel: i32 = std.math.minInt(i32);

    fn edge_pair_key(dst: u32, act: i32) u64 {
        assert(dst < invalid_id);
        assert(act > multi_act_sentinel);
        return (@as(u64, dst) << 32) | @as(u32, @bitCast(act));
    }

    fn duplicate_free(csr: *const types.CsrGraph) bool {
        assert(csr.edges.len == csr.edge_acts.len);
        assert(csr.offsets.len == @as(usize, csr.state_count) + 1);
        for (0..csr.state_count) |s| {
            const start = csr.offsets[s];
            const end = csr.offsets[s + 1];
            if (end - start < 2) continue;
            if (end - start > 64) {
                if (!wide_unique(csr, start, end)) return false;
                continue;
            }
            // A bit collision only requests an exact comparison. Never conflate actions.
            var seen: u64 = 0;
            for (start..end) |e| {
                const dst = csr.edges[e];
                const bit = @as(u64, 1) << @truncate(dst);
                if (seen & bit != 0) {
                    for (start..e) |prev| {
                        if (csr.edges[prev] != dst) continue;
                        if (csr.edge_acts[prev] == csr.edge_acts[e]) return false;
                    }
                }
                seen |= bit;
            }
        }
        return true;
    }

    /// Keep a bounded stack table for high fan-out. Check each block against its
    /// entire suffix, so duplicates crossing block boundaries cannot escape.
    noinline fn wide_unique(csr: *const types.CsrGraph, start: u32, end: u32) bool {
        assert(start < end);
        assert(end <= csr.edges.len);
        const size = 2048;
        var table: [size]u32 = undefined;
        var first = start;
        while (first < end) {
            const limit = first + @min(end - first, size / 2);
            @memset(&table, invalid_id);
            var e = first;
            while (e < end) : (e += 1) {
                const dst = csr.edges[e];
                const act: u32 = @bitCast(csr.edge_acts[e]);
                const hash = dst *% 0x9e3779b1 ^ act *% 0x85ebca77;
                var slot = (hash ^ (hash >> 16)) & (size - 1);
                // At most half the slots are occupied, even with adversarial collisions.
                for (0..size / 2 + 1) |_| {
                    const prev = table[slot];
                    if (prev == invalid_id) {
                        if (e < limit) table[slot] = e;
                        break;
                    }
                    if (csr.edges[prev] == dst and csr.edge_acts[prev] == csr.edge_acts[e]) {
                        return false;
                    }
                    slot = (slot + 1) & (size - 1);
                } else unreachable;
            }
            first = limit;
        }
        return true;
    }

    /// O(1) amortized dedup of `(s, dst, edge_act)`: single-action targets stay in `mark`,
    /// upgrading to `multi_seen` only when distinct actions target the same `(s, dst)`.
    fn is_dup_edge(
        gpa: std.mem.Allocator,
        mark: []EdgeMark,
        multi_seen: *std.AutoHashMapUnmanaged(u64, void),
        used_multi: *bool,
        s: u32,
        dst: u32,
        edge_act: i32,
    ) Error!bool {
        assert(dst < mark.len);
        assert(edge_act > multi_act_sentinel);
        const slot = &mark[dst];
        if (slot.src != s) {
            slot.* = .{ .src = s, .act = edge_act };
            return false;
        }
        if (slot.act == edge_act) return true;
        if (slot.act != multi_act_sentinel) {
            try multi_seen.put(gpa, edge_pair_key(dst, slot.act), {});
            try multi_seen.put(gpa, edge_pair_key(dst, edge_act), {});
            slot.act = multi_act_sentinel;
            used_multi.* = true;
            return false;
        }
        const gop = try multi_seen.getOrPut(gpa, edge_pair_key(dst, edge_act));
        return gop.found_existing;
    }

    pub fn build(gpa: std.mem.Allocator, csr: *const types.CsrGraph) Error!LiveGraph {
        csr.validate();
        const n = csr.state_count;
        assert(n < invalid_id);
        if (@as(u64, csr.edges.len) + n >= invalid_id) return error.ProductTooLarge;
        if (n == 0 or csr.sym_succ_rows.len != 0 or !duplicate_free(csr)) {
            return build_owned(gpa, csr);
        }
        return .{
            .state_count = n,
            .borrowed = true,
            .edge_start = csr.offsets,
            .edge_to = csr.edges,
            .edge_act = csr.edge_acts,
            .edge_csr = &.{},
        };
    }

    pub fn build_owned(gpa: std.mem.Allocator, csr: *const types.CsrGraph) Error!LiveGraph {
        const n = csr.state_count;
        assert(n < invalid_id);
        assert(csr.edges.len == csr.edge_acts.len);
        const keep_parallel = csr.sym_succ_rows.len > 0;
        const needs_dedup = !keep_parallel;
        const mark: []EdgeMark = if (needs_dedup) try gpa.alloc(EdgeMark, n) else &.{};
        defer if (mark.len > 0) gpa.free(mark);
        if (mark.len > 0) @memset(mark, .{ .src = invalid_id, .act = 0 });
        var multi_seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer multi_seen.deinit(gpa);
        const edge_start = try gpa.alloc(u32, @as(usize, n) + 1);
        errdefer gpa.free(edge_start);
        var to: std.ArrayList(u32) = .empty;
        errdefer to.deinit(gpa);
        var act: std.ArrayList(i32) = .empty;
        errdefer act.deinit(gpa);
        var csr_ids: std.ArrayList(u32) = .empty;
        errdefer csr_ids.deinit(gpa);
        try to.ensureTotalCapacity(gpa, csr.edges.len + n);
        try act.ensureTotalCapacity(gpa, csr.edges.len + n);
        if (keep_parallel) try csr_ids.ensureTotalCapacity(gpa, csr.edges.len + n);
        var s: u32 = 0;
        while (s < n) : (s += 1) {
            edge_start[s] = @intCast(to.items.len);
            const start = csr.offsets[s];
            const end = csr.offsets[s + 1];
            const dedup_s = needs_dedup and (end - start > 1);
            var used_multi = false;
            var e: u32 = start;
            while (e < end) : (e += 1) {
                const t = csr.edges[e];
                const edge_act = csr.edge_acts[e];
                assert(t < n);
                if (dedup_s and try is_dup_edge(
                    gpa,
                    mark,
                    &multi_seen,
                    &used_multi,
                    s,
                    t,
                    edge_act,
                )) continue;
                to.appendAssumeCapacity(t);
                act.appendAssumeCapacity(edge_act);
                if (keep_parallel) csr_ids.appendAssumeCapacity(e);
            }
            if (used_multi) multi_seen.clearRetainingCapacity();
            to.appendAssumeCapacity(s);
            act.appendAssumeCapacity(-1);
            if (keep_parallel) csr_ids.appendAssumeCapacity(invalid_id);
        }
        edge_start[n] = @intCast(to.items.len);
        assert(edge_start[n] == act.items.len);
        const edge_to = try to.toOwnedSlice(gpa);
        errdefer gpa.free(edge_to);
        const edge_act = try act.toOwnedSlice(gpa);
        errdefer gpa.free(edge_act);
        const empty_u32: []u32 = &.{};
        return .{
            .state_count = n,
            .edge_start = edge_start,
            .edge_to = edge_to,
            .edge_act = edge_act,
            .edge_csr = if (keep_parallel) try csr_ids.toOwnedSlice(gpa) else empty_u32,
        };
    }

    pub fn deinit(self: *LiveGraph, gpa: std.mem.Allocator) void {
        assert(self.edge_start.len == @as(usize, self.state_count) + 1);
        assert(self.edge_to.len == self.edge_act.len);
        defer self.* = undefined;
        if (self.borrowed) return;
        gpa.free(self.edge_start);
        gpa.free(self.edge_to);
        gpa.free(self.edge_act);
        if (self.edge_csr.len > 0) gpa.free(self.edge_csr);
    }

    pub inline fn edge_begin(self: *const LiveGraph, state: u32) u32 {
        assert(state <= self.state_count);
        assert(state < self.edge_start.len);
        return self.edge_start[state] + if (self.borrowed) state else 0;
    }

    pub inline fn edge_dst(self: *const LiveGraph, state: u32, edge: u32) u32 {
        assert(edge >= self.edge_begin(state));
        assert(edge < self.edge_begin(state + 1));
        if (!self.borrowed) return self.edge_to[edge];
        const raw = edge - state;
        return if (raw == self.edge_start[state + 1]) state else self.edge_to[raw];
    }

    pub inline fn edge_act_at(self: *const LiveGraph, state: u32, edge: u32) i32 {
        assert(edge >= self.edge_begin(state));
        assert(edge < self.edge_begin(state + 1));
        if (!self.borrowed) return self.edge_act[edge];
        const raw = edge - state;
        return if (raw == self.edge_start[state + 1]) -1 else self.edge_act[raw];
    }

    pub fn edge_count(self: *const LiveGraph) u32 {
        assert(self.edge_to.len == self.edge_act.len);
        assert(self.edge_to.len < invalid_id);
        return self.edge_begin(self.state_count);
    }
};

/// A lasso-shaped counterexample over graph state indices.
pub const Counterexample = struct {
    states: []u32,
    /// The action leading into `states[i]`; -1 for the initial state or a stuttering step.
    actions: []i32,
    /// 0-based index of the state the cycle returns to, or -1 for "stuttering" at the last state.
    loop_to: i64,
    /// The action that closes the cycle back to `states[loop_to]`, or -1.
    loop_action: i32,

    pub fn deinit(self: *Counterexample, gpa: std.mem.Allocator) void {
        assert(self.states.len == self.actions.len);
        assert(self.loop_to < @as(i64, @intCast(self.states.len)));
        gpa.free(self.states);
        gpa.free(self.actions);
        self.* = undefined;
    }
};

pub const Verdict = union(enum) {
    satisfied,
    violated: Counterexample,
};

/// Per-worker liveness checker bound to a shared read-only `LiveGraph`.
pub const GroupRunner = struct {
    chk: Checker,

    pub fn init(
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        csr: *const types.CsrGraph,
        live: *const LiveGraph,
        evaluator: GraphEvaluator,
    ) Error!GroupRunner {
        assert(live.state_count == csr.state_count);
        assert(pool.atoms.items.len < invalid_id);
        return .{ .chk = try Checker.init(gpa, pool, csr, live, evaluator) };
    }

    pub fn deinit(self: *GroupRunner) void {
        assert(self.chk.state_cache.len == self.chk.edge_cache.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        self.chk.deinit();
    }

    pub fn precheck_enabled(self: *GroupRunner) Error!void {
        assert(self.chk.state_cache.len == self.chk.pool.atoms.items.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        return self.chk.precheck_enabled();
    }

    pub fn precheck_atoms(self: *GroupRunner, norm: *const Normalized) Error!void {
        assert(self.chk.state_cache.len == self.chk.pool.atoms.items.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        return self.chk.precheck_atoms(norm);
    }

    pub fn precheck_atoms_shared(
        self: *GroupRunner,
        norm: *const Normalized,
        eligible: ?[]const bool,
        out: *SharedEnabledBits,
    ) Error!void {
        assert(self.chk.state_cache.len == self.chk.pool.atoms.items.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        return self.chk.precheck_atoms_shared(norm, eligible, out);
    }

    pub fn check_group(
        self: *GroupRunner,
        norm: *const Normalized,
        group: u32,
    ) Error!?Counterexample {
        assert(group < norm.groups.items.len);
        assert(self.chk.live.state_count == self.chk.csr.state_count);
        return check_group_inner(&self.chk, norm, group);
    }
};

/// Checks the normalised temporal formula against `csr`; the first violating fair cycle wins.
pub fn check_liveness(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    norm: *const Normalized,
    csr: *const types.CsrGraph,
    evaluator: GraphEvaluator,
) Error!Verdict {
    return check_liveness_certified(gpa, pool, norm, csr, evaluator, false);
}

/// Like `check_liveness`; when `all_reachable` is certified by a completed BFS producer,
/// unconditional `live_view` tableaux skip the redundant serial product BFS and mark array.
pub fn check_liveness_certified(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    norm: *const Normalized,
    csr: *const types.CsrGraph,
    evaluator: GraphEvaluator,
    all_reachable: bool,
) Error!Verdict {
    csr.validate();
    assert(norm.groups.items.len <= norm.pems.items.len);
    if (norm.groups.items.len == 0 or csr.state_count == 0) return .satisfied;
    var live = try LiveGraph.build(gpa, csr);
    defer live.deinit(gpa);
    var runner = try GroupRunner.init(gpa, pool, csr, &live, evaluator);
    defer runner.deinit();
    runner.chk.all_reachable = all_reachable;
    try runner.precheck_atoms(norm);
    var group: u32 = 0;
    while (group < norm.groups.items.len) : (group += 1) {
        if (try runner.check_group(norm, group)) |cx| {
            assert(cx.states.len == cx.actions.len);
            assert(cx.states[0] < csr.state_count);
            return .{ .violated = cx };
        }
    }
    return .satisfied;
}

/// Reachable (state, particle) pairs, with CSR adjacency built in BFS order.
/// For 1-particle self-looping tableaux (`p0 -> p0`) and 2-particle transient-init tableaux
/// (`p_init -> p_loop -> p_loop`), aliases `live` directly via a 2-bit state mask (`live_view`)
/// instead of duplicating CSR adjacency.
pub const Product = struct {
    p_count: u32,
    live_view: bool = false,
    all_active: bool = false,
    has_inits: bool = false,
    init_part: u32 = 0,
    loop_part: u32 = 0,
    live: ?*const LiveGraph = null,
    init_ref: []const u32 = &.{},
    active_2bit: []u8 = &.{},
    n_state: std.ArrayList(u32) = .empty,
    n_part: std.ArrayList(u32) = .empty,
    adj_start: std.ArrayList(u32) = .empty,
    adj_to: std.ArrayList(u32) = .empty,
    adj_edge: std.ArrayList(u32) = .empty,
    init_nodes: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *Product, gpa: std.mem.Allocator) void {
        assert(self.n_state.items.len == self.n_part.items.len);
        assert(self.adj_to.items.len == self.adj_edge.items.len);
        assert(!self.live_view or self.live != null);
        if (self.active_2bit.len > 0) gpa.free(self.active_2bit);
        mem_util.deinit_fields(self, gpa);
    }

    pub inline fn node_count(self: *const Product) u32 {
        if (self.live_view) {
            const lv = self.live.?;
            assert(lv.state_count < invalid_id);
            return lv.state_count;
        }
        assert(self.n_state.items.len == self.n_part.items.len);
        assert(self.n_state.items.len < invalid_id);
        return @intCast(self.n_state.items.len);
    }

    pub inline fn edge_count(self: *const Product) usize {
        if (self.live_view) {
            const lv = self.live.?;
            assert(lv.edge_to.len == lv.edge_act.len);
            return lv.edge_count();
        }
        assert(self.adj_to.items.len == self.adj_edge.items.len);
        return self.adj_to.items.len;
    }

    pub inline fn is_active(self: *const Product, n: u32) bool {
        assert(n < self.node_count());
        if (!self.live_view or self.all_active) return true;
        assert(self.active_2bit.len > 0);
        return Checker.get_2bit(self.active_2bit, n) >= 2;
    }

    pub inline fn is_loop_init(self: *const Product, n: u32) bool {
        assert(self.live_view);
        assert(!self.all_active);
        assert(n < self.node_count());
        assert(self.active_2bit.len > 0);
        return Checker.get_2bit(self.active_2bit, n) == 3;
    }

    pub inline fn state_of(self: *const Product, n: u32) u32 {
        assert(n < self.node_count());
        if (self.live_view) return n;
        assert(n < self.n_state.items.len);
        return self.n_state.items[n];
    }

    pub inline fn part_of(self: *const Product, n: u32) u32 {
        assert(n < self.node_count());
        if (self.live_view) return self.loop_part;
        assert(n < self.n_part.items.len);
        return self.n_part.items[n];
    }

    pub inline fn adj_begin(self: *const Product, n: u32) u32 {
        assert(n <= self.node_count());
        if (self.live_view) return self.live.?.edge_begin(n);
        assert(n < self.adj_start.items.len);
        return self.adj_start.items[n];
    }

    pub inline fn adj_to_of(self: *const Product, n: u32, j: u32) u32 {
        assert(j < self.edge_count());
        assert(!self.live_view or self.live != null);
        if (self.live_view) return self.live.?.edge_dst(n, j);
        return self.adj_to.items[j];
    }

    pub inline fn adj_edge_of(self: *const Product, j: u32) u32 {
        assert(j < self.edge_count());
        assert(!self.live_view or self.live != null);
        if (self.live_view) return j;
        return self.adj_edge.items[j];
    }

    pub inline fn inits(self: *const Product) []const u32 {
        assert(self.has_inits);
        assert(!self.live_view or self.live != null);
        if (self.live_view) return self.init_ref;
        assert(self.init_nodes.items.len > 0);
        return self.init_nodes.items;
    }
};

const LiveViewParts = struct {
    init_part: u32,
    loop_part: u32,
};

fn live_view_parts(tab: *const Tableau) ?LiveViewParts {
    assert(tab.form_ids.items.len > 0);
    assert(tab.particles.items.len <= particles_max + 1);
    if (tab.init.items.len != 1) return null;
    const p0 = tab.init.items[0];
    const pc = tab.particle_count();
    if (pc == 1) {
        const succ = tab.succ_of(p0);
        if (succ.len == 1 and succ[0] == p0) return .{ .init_part = p0, .loop_part = p0 };
        return null;
    }
    if (pc == 2) {
        const p1: u32 = 1 - p0;
        const s0 = tab.succ_of(p0);
        const s1 = tab.succ_of(p1);
        if (s0.len == 1 and s0[0] == p1 and s1.len == 1 and s1[0] == p1) {
            return .{ .init_part = p0, .loop_part = p1 };
        }
    }
    return null;
}

pub fn state_sat_particle(chk: *Checker, tab: *const Tableau, s: u32, p: u32) Error!bool {
    assert(s < chk.live.state_count);
    assert(p < tab.particle_count());
    for (tab.preds_of(p)) |pred| {
        if (!try chk.eval_pred(pred, s, null)) return false;
    }
    return true;
}

fn seed_live_view(
    chk: *Checker,
    tab: *const Tableau,
    parts: LiveViewParts,
    mark: []u8,
    queue: *std.ArrayList(u32),
) Error!void {
    assert(mark.len == Checker.packed_bytes(chk.live.state_count));
    assert(queue.items.len == 0);
    if (parts.init_part == parts.loop_part) {
        for (chk.csr.init_indices) |s| {
            if (Checker.get_2bit(mark, s) != 0) continue;
            const ok = try state_sat_particle(chk, tab, s, parts.loop_part);
            Checker.set_2bit(mark, s, if (ok) 2 else 1);
            if (ok) try queue.append(chk.gpa, s);
        }
        return;
    }
    for (chk.csr.init_indices) |s0| {
        if (!try state_sat_particle(chk, tab, s0, parts.init_part)) continue;
        var e: u32 = chk.live.edge_begin(s0);
        while (e < chk.live.edge_begin(s0 + 1)) : (e += 1) {
            const t = chk.live.edge_dst(s0, e);
            if (Checker.get_2bit(mark, t) != 0) continue;
            const ok = try state_sat_particle(chk, tab, t, parts.loop_part);
            Checker.set_2bit(mark, t, if (ok) 3 else 1);
            if (ok) try queue.append(chk.gpa, t);
        }
    }
}

fn particle_unconditional(pool: *const TempExprPool, tab: *const Tableau, p: u32) bool {
    assert(p < tab.particle_count());
    assert(pool.nodes.items.len < invalid_id);
    for (tab.preds_of(p)) |pred| {
        const nd = pool.node(pred);
        if (nd.kind != .bool_const or nd.a != 1) return false;
    }
    return true;
}

fn live_view_unconditional(
    pool: *const TempExprPool,
    tab: *const Tableau,
    parts: LiveViewParts,
) bool {
    assert(parts.init_part < tab.particle_count());
    assert(parts.loop_part < tab.particle_count());
    if (!particle_unconditional(pool, tab, parts.loop_part)) return false;
    if (parts.init_part == parts.loop_part) return true;
    return particle_unconditional(pool, tab, parts.init_part);
}

fn build_live_view_product(chk: *Checker, tab: *const Tableau, parts: LiveViewParts) Error!Product {
    const n = chk.live.state_count;
    assert(n < invalid_id);
    assert(parts.init_part < tab.particle_count());
    assert(parts.loop_part < tab.particle_count());
    if (chk.all_reachable and live_view_unconditional(chk.pool, tab, parts)) {
        const has_inits = n > 0 and chk.csr.init_indices.len > 0;
        return .{
            .p_count = tab.particle_count(),
            .live_view = true,
            .all_active = has_inits,
            .has_inits = has_inits,
            .init_part = parts.init_part,
            .loop_part = parts.loop_part,
            .live = chk.live,
            .init_ref = chk.csr.init_indices,
            .active_2bit = &.{},
        };
    }
    const mark = try chk.gpa.alloc(u8, Checker.packed_bytes(n));
    errdefer chk.gpa.free(mark);
    @memset(mark, 0);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(chk.gpa);
    try seed_live_view(chk, tab, parts, mark, &queue);
    const has_inits = queue.items.len > 0;
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const s = queue.items[head];
        var e: u32 = chk.live.edge_begin(s);
        while (e < chk.live.edge_begin(s + 1)) : (e += 1) {
            const t = chk.live.edge_dst(s, e);
            if (Checker.get_2bit(mark, t) != 0) continue;
            const ok = try state_sat_particle(chk, tab, t, parts.loop_part);
            Checker.set_2bit(mark, t, if (ok) 2 else 1);
            if (ok) try queue.append(chk.gpa, t);
        }
    }
    return .{
        .p_count = tab.particle_count(),
        .live_view = true,
        .has_inits = has_inits,
        .init_part = parts.init_part,
        .loop_part = parts.loop_part,
        .live = chk.live,
        .init_ref = chk.csr.init_indices,
        .active_2bit = mark,
    };
}

const dense_particles_max: u32 = 8;

/// Temporary lookup tables used while building `Product`; freed immediately once built.
const ProductIndex = struct {
    p_count: u32,
    dense: bool,
    trivial: bool,
    node_of: []u32 = &.{},
    cons_bits: []u8 = &.{},
    node_map: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    cons_map: std.AutoHashMapUnmanaged(u64, bool) = .empty,

    fn init(
        gpa: std.mem.Allocator,
        state_count: u32,
        tab: *const Tableau,
    ) Error!ProductIndex {
        const p_count = tab.particle_count();
        assert(p_count > 0);
        assert(state_count < invalid_id);
        const trivial = p_count == 1 and tab.preds_of(0).len == 0;
        const cells: u64 = @as(u64, state_count) * p_count;
        const dense = p_count <= dense_particles_max and cells < product_max;
        if (!dense) return .{ .p_count = p_count, .dense = false, .trivial = false };
        const node_of = try gpa.alloc(u32, @intCast(cells));
        errdefer gpa.free(node_of);
        @memset(node_of, invalid_id);
        const cons_bits: []u8 = if (trivial) &.{} else blk: {
            const cb = try gpa.alloc(u8, Checker.packed_bytes(@intCast(cells)));
            @memset(cb, 0);
            break :blk cb;
        };
        return .{
            .p_count = p_count,
            .dense = true,
            .trivial = trivial,
            .node_of = node_of,
            .cons_bits = cons_bits,
        };
    }

    fn deinit(self: *ProductIndex, gpa: std.mem.Allocator) void {
        assert(self.p_count > 0);
        assert(!self.trivial or self.cons_bits.len == 0);
        if (self.node_of.len > 0) gpa.free(self.node_of);
        if (self.cons_bits.len > 0) gpa.free(self.cons_bits);
        mem_util.deinit_fields(self, gpa);
    }

    fn key(s: u32, p: u32) u64 {
        assert(s < invalid_id);
        assert(p < invalid_id);
        assert(p <= particles_max);
        return (@as(u64, s) << 32) | p;
    }

    fn node(self: *ProductIndex, gpa: std.mem.Allocator, prod: *Product, s: u32, p: u32) Error!u32 {
        assert(p < self.p_count);
        assert(s < invalid_id);
        assert(prod.n_state.items.len == prod.n_part.items.len);
        if (self.dense) {
            const cell = @as(usize, s) * self.p_count + p;
            assert(cell < self.node_of.len);
            if (self.node_of[cell] != invalid_id) return self.node_of[cell];
            if (prod.n_state.items.len >= product_max) return error.ProductTooLarge;
            const id: u32 = @intCast(prod.n_state.items.len);
            self.node_of[cell] = id;
            try prod.n_state.append(gpa, s);
            try prod.n_part.append(gpa, p);
            return id;
        }
        const k = key(s, p);
        if (self.node_map.get(k)) |existing| return existing;
        if (prod.n_state.items.len >= product_max) return error.ProductTooLarge;
        const id: u32 = @intCast(prod.n_state.items.len);
        try self.node_map.put(gpa, k, id);
        try prod.n_state.append(gpa, s);
        try prod.n_part.append(gpa, p);
        return id;
    }

    fn cons(
        self: *ProductIndex,
        chk: *Checker,
        tab: *const Tableau,
        s: u32,
        p: u32,
    ) Error!bool {
        assert(p < self.p_count);
        assert(s < chk.live.state_count);
        assert(tab.particle_count() == self.p_count);
        if (self.trivial) return true;
        const preds = tab.preds_of(p);
        if (preds.len == 0) return true;
        if (self.dense) {
            const cell: u32 = @intCast(@as(usize, s) * self.p_count + p);
            const hit = Checker.get_2bit(self.cons_bits, cell);
            if (hit != 0) return hit == 2;
            const ok = try state_sat_particle(chk, tab, s, p);
            Checker.set_2bit(self.cons_bits, cell, if (ok) 2 else 1);
            return ok;
        }
        const k = key(s, p);
        if (self.cons_map.get(k)) |ok| return ok;
        const ok = try state_sat_particle(chk, tab, s, p);
        try self.cons_map.put(chk.gpa, k, ok);
        return ok;
    }
};

pub fn build_product(chk: *Checker, tab: *const Tableau) Error!Product {
    const p_count = tab.particle_count();
    assert(p_count > 0);
    assert(chk.live.state_count == chk.csr.state_count);
    if (live_view_parts(tab)) |parts| return build_live_view_product(chk, tab, parts);
    var pidx = try ProductIndex.init(chk.gpa, chk.live.state_count, tab);
    defer pidx.deinit(chk.gpa);
    var prod: Product = .{ .p_count = p_count };
    errdefer prod.deinit(chk.gpa);
    if (pidx.trivial) {
        try prod.n_state.ensureTotalCapacity(chk.gpa, chk.live.state_count);
        try prod.n_part.ensureTotalCapacity(chk.gpa, chk.live.state_count);
        try prod.adj_start.ensureTotalCapacity(chk.gpa, @as(usize, chk.live.state_count) + 1);
        try prod.adj_to.ensureTotalCapacity(chk.gpa, chk.live.edge_count());
        try prod.adj_edge.ensureTotalCapacity(chk.gpa, chk.live.edge_count());
    }
    for (chk.csr.init_indices) |s| {
        for (tab.init.items) |p| {
            if (!try pidx.cons(chk, tab, s, p)) continue;
            try prod.init_nodes.append(chk.gpa, try pidx.node(chk.gpa, &prod, s, p));
        }
    }
    var n: u32 = 0;
    while (n < prod.n_state.items.len) : (n += 1) {
        try prod.adj_start.append(chk.gpa, @intCast(prod.adj_to.items.len));
        const s = prod.n_state.items[n];
        const p = prod.n_part.items[n];
        const succs = tab.succ_of(p);
        var e: u32 = chk.live.edge_begin(s);
        while (e < chk.live.edge_begin(s + 1)) : (e += 1) {
            const t = chk.live.edge_dst(s, e);
            for (succs) |q| {
                if (!try pidx.cons(chk, tab, t, q)) continue;
                const id = try pidx.node(chk.gpa, &prod, t, q);
                try prod.adj_to.append(chk.gpa, id);
                try prod.adj_edge.append(chk.gpa, e);
            }
        }
    }
    try prod.adj_start.append(chk.gpa, @intCast(prod.adj_to.items.len));
    prod.has_inits = prod.init_nodes.items.len > 0;
    shrink_product(chk.gpa, &prod);
    assert(prod.adj_start.items.len == prod.n_state.items.len + 1);
    return prod;
}

fn shrink_product(gpa: std.mem.Allocator, prod: *Product) void {
    assert(!prod.live_view);
    assert(prod.adj_to.items.len == prod.adj_edge.items.len);
    prod.n_state.shrinkAndFree(gpa, prod.n_state.items.len);
    prod.n_part.shrinkAndFree(gpa, prod.n_part.items.len);
    prod.adj_start.shrinkAndFree(gpa, prod.adj_start.items.len);
    prod.adj_to.shrinkAndFree(gpa, prod.adj_to.items.len);
    prod.adj_edge.shrinkAndFree(gpa, prod.adj_edge.items.len);
    prod.init_nodes.shrinkAndFree(gpa, prod.init_nodes.items.len);
}

fn check_group_inner(chk: *Checker, norm: *const Normalized, group: u32) Error!?Counterexample {
    assert(group < norm.groups.items.len);
    const tab = &norm.groups.items[group].tableau;
    assert(tab.form_ids.items.len > 0);
    var prod = try build_product(chk, tab);
    defer prod.deinit(chk.gpa);
    if (!prod.has_inits) return null;
    var class: std.ArrayList(u32) = .empty;
    defer class.deinit(chk.gpa);
    var search = try Search.init(chk, norm, tab, &prod);
    defer search.deinit();
    for (norm.pems.items, 0..) |leader, li| {
        if (leader.group != group) continue;
        const ea = norm.range_lits(leader.ea);
        if (ea_seen_before(norm, group, @intCast(li))) continue;
        class.clearRetainingCapacity();
        for (norm.pems.items[li..], li..) |pem, pi| {
            if (pem.group != group) continue;
            if (!std.mem.eql(TempId, norm.range_lits(pem.ea), ea)) continue;
            try class.append(chk.gpa, @intCast(pi));
        }
        try search.reset(ea, class.items);
        if (try search.run()) |cx| return cx;
    }
    return null;
}

pub fn ea_seen_before(norm: *const Normalized, group: u32, index: u32) bool {
    assert(index < norm.pems.items.len);
    assert(norm.pems.items[index].group == group);
    const ea = norm.range_lits(norm.pems.items[index].ea);
    for (norm.pems.items[0..index]) |pem| {
        if (pem.group != group) continue;
        if (std.mem.eql(TempId, norm.range_lits(pem.ea), ea)) return true;
    }
    return false;
}

// ---- tests ----

test {
    _ = @import("liveness_tests_core.zig");
    _ = @import("liveness_tests_fair.zig");
}
