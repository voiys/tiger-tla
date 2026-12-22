//! Liveness safety fast path: safety tableaux, `SafetyTracker` and `SafetyMonitor`.

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");
const types = @import("types.zig");

const liveness_checker = @import("liveness_checker.zig");
const liveness_dnf = @import("liveness_dnf.zig");
const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_tableau = @import("liveness_tableau.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const level_state = liveness_pool.level_state;
const level_temporal = liveness_pool.level_temporal;
const steps_max = liveness_pool.steps_max;
const EvalError = liveness_pool.EvalError;
const Error = liveness_pool.Error;
const TempKind = liveness_pool.TempKind;
const TempNode = liveness_pool.TempNode;
const TempExprPool = liveness_pool.TempExprPool;
const Rewriter = liveness_dnf.Rewriter;
const Tableau = liveness_normalize.Tableau;
const expr_matches = liveness_normalize.expr_matches;
const is_action_node = liveness_tableau.is_action_node;
const build_tableau = liveness_tableau.build_tableau;
const EvalFrame = liveness_checker.EvalFrame;
const eval_bool_heap = liveness_checker.eval_bool_heap;
const eval_bool_fixed = liveness_checker.eval_bool_fixed;

// ---- on-the-fly pure-safety temporal monitor (K13) ----

/// Whether `neg_simp` (negated property in simplified NNF) is a pure co-safety formula:
/// no `[]` operator and no action-level atom anywhere (so any violation has a finite witness
/// reaching a tableau particle with `next.len == 0`).
fn is_non_safety_node(n: TempNode) bool {
    assert(@backingInt(n.kind) <= @backingInt(TempKind.eventually));
    assert(n.level <= level_temporal);
    return n.kind == .always or is_action_node(n);
}

fn is_safety_neg(gpa: std.mem.Allocator, pool: *const TempExprPool, root: TempId) Error!bool {
    assert(root < pool.nodes.items.len);
    assert(pool.atoms.items.len <= pool.nodes.items.len);
    const rn = pool.node(root);
    if (rn.kind == .bool_const) return rn.a == 1;
    return !try expr_matches(gpa, pool, root, is_non_safety_node);
}

/// If `prop` is a pure-safety temporal property, returns the particle tableau for `~prop`;
/// otherwise returns `null` (so `prop` stays in full liveness checking).
pub fn build_safety_tableau(
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
    prop: TempId,
) Error!?Tableau {
    assert(prop < pool.nodes.items.len);
    const neg = try pool.negate(gpa, prop);
    var rw = Rewriter.init(gpa, pool);
    defer rw.deinit();
    const nnf = try rw.run(.pos, neg);
    if (!try is_safety_neg(gpa, pool, nnf)) return null;
    const simp = try rw.run(.simp, nnf);
    if (!try is_safety_neg(gpa, pool, simp)) return null;
    const tab = try build_tableau(gpa, pool, simp);
    assert(tab.form_ids.items.len > 0);
    return tab;
}

pub const SafetyEval = struct {
    ctx: *const anyopaque,
    eval_atom_fn: *const fn (ctx: *const anyopaque, state_id: u32, atom_id: u32) EvalError!bool,

    pub fn eval_atom(self: SafetyEval, state_id: u32, atom_id: u32) EvalError!bool {
        assert(atom_id < invalid_id);
        return self.eval_atom_fn(self.ctx, state_id, atom_id);
    }
};

/// Evaluates a state-level temporal node (`pool.level(root) <= level_state`) at `state_id`
/// using a fixed stack (zero heap allocations).
pub fn eval_state_temp(
    pool: *const TempExprPool,
    root: TempId,
    state_id: u32,
    ev: SafetyEval,
) Error!bool {
    assert(root < pool.nodes.items.len);
    assert(pool.level(root) <= level_state);
    const v = try eval_bool_fixed(pool, root, pool, state_temp_atom, state_id, ev);
    return v orelse error.StepLimitExceeded;
}

fn state_temp_atom(
    pool: *const TempExprPool,
    atom_index: u32,
    state_id: u32,
    ev: SafetyEval,
) Error!bool {
    assert(atom_index < pool.atoms.items.len);
    const info = pool.atoms.items[atom_index];
    if (info.kind == .action_pred) return error.ActionInStatePosition;
    return ev.eval_atom(state_id, info.ext_id);
}

/// Returns true iff at least one initial particle of `tab` is consistent with `state_id`.
pub fn tableau_matches_state(
    pool: *const TempExprPool,
    tab: *const Tableau,
    state_id: u32,
    ev: SafetyEval,
) Error!bool {
    assert(tab.form_ids.items.len > 0);
    assert(pool.nodes.items.len < invalid_id);
    for (tab.init.items) |p| {
        var ok = true;
        for (tab.preds_of(p)) |pred| {
            if (pool.level(pred) > level_state) return error.ActionInStatePosition;
            if (!try eval_state_temp(pool, pred, state_id, ev)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

/// If a group's negated residual formula `tf` requires reaching a state predicate `R` (`<>R`
/// alone or as a conjunct of `tf`), returns `R`. When no state reachable from the initial states
/// matching `tab` satisfies `R`, the group cannot have any violating behavior (under any fairness).
pub fn match_init_safety_tf(pool: *const TempExprPool, tf: TempId) ?TempId {
    assert(tf < pool.nodes.items.len);
    assert(pool.nodes.items.len < invalid_id);
    const n = pool.node(tf);
    if (n.kind == .eventually and pool.level(n.a) <= level_state) return n.a;
    if (n.kind == .and_op) {
        for (pool.kids_of(tf)) |k| {
            const kn = pool.node(k);
            if (kn.kind == .eventually and pool.level(kn.a) <= level_state) return kn.a;
        }
    }
    return null;
}

pub const SafetyHit = struct {
    prop_idx: u32,
    states: []u32,
    actions: []i32,

    pub fn deinit(self: *SafetyHit, gpa: std.mem.Allocator) void {
        assert(self.states.len == self.actions.len);
        assert(self.states.len > 0);
        gpa.free(self.states);
        gpa.free(self.actions);
        self.* = undefined;
    }
};

const PartNode = struct { part: u32, next: u32 };

const EdgeNode = struct { to: u32, act: i32, next: u32 };

const ParentLink = struct { prev_state: u32, prev_part: u32, act: i32 };

const PairItem = struct { state: u32, part: u32 };

/// Tracks one pure-safety temporal property's `(state, particle)` reachability on the fly.
pub const SafetyTracker = struct {
    prop_idx: u32,
    tab: Tableau,
    state_parts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    part_nodes: std.ArrayList(PartNode) = .empty,
    parents: std.AutoHashMapUnmanaged(u64, ParentLink) = .empty,
    work: std.ArrayList(PairItem) = .empty,

    pub fn deinit(self: *SafetyTracker, gpa: std.mem.Allocator) void {
        assert(self.part_nodes.items.len >= self.state_parts.count());
        assert(self.parents.count() <= self.part_nodes.items.len);
        self.tab.deinit(gpa);
        mem_util.deinit_fields(self, gpa);
    }

    pub fn reset(self: *SafetyTracker) void {
        assert(self.tab.form_ids.items.len > 0);
        self.state_parts.clearRetainingCapacity();
        self.part_nodes.clearRetainingCapacity();
        self.parents.clearRetainingCapacity();
        self.work.clearRetainingCapacity();
        assert(self.parents.count() == 0);
    }

    fn pair_key(state: u32, part: u32) u64 {
        assert(state != invalid_id);
        assert(part != invalid_id);
        return (@as(u64, state) << 32) | part;
    }

    fn record_pair(
        self: *SafetyTracker,
        gpa: std.mem.Allocator,
        state: u32,
        part: u32,
        link: ParentLink,
    ) Error!bool {
        assert(state != invalid_id);
        const key = pair_key(state, part);
        if (self.parents.contains(key)) return false;
        try self.parents.put(gpa, key, link);
        const head = self.state_parts.get(state) orelse invalid_id;
        const idx: u32 = @intCast(self.part_nodes.items.len);
        try self.part_nodes.append(gpa, .{ .part = part, .next = head });
        try self.state_parts.put(gpa, state, idx);
        return true;
    }

    fn reconstruct(
        self: *const SafetyTracker,
        gpa: std.mem.Allocator,
        src_state: u32,
        src_part: u32,
        end_state: u32,
        end_act: i32,
    ) Error!SafetyHit {
        assert(end_act >= -1);
        var states: std.ArrayList(u32) = .empty;
        errdefer states.deinit(gpa);
        var actions: std.ArrayList(i32) = .empty;
        errdefer actions.deinit(gpa);
        try states.append(gpa, end_state);
        try actions.append(gpa, end_act);
        var cur_s = src_state;
        var cur_p = src_part;
        var guard: u32 = 0;
        while (cur_s != invalid_id) : (guard += 1) {
            if (guard >= steps_max) return error.StepLimitExceeded;
            const link = self.parents.get(pair_key(cur_s, cur_p)).?;
            try states.append(gpa, cur_s);
            try actions.append(gpa, link.act);
            cur_s = link.prev_state;
            cur_p = link.prev_part;
        }
        std.mem.reverse(u32, states.items);
        std.mem.reverse(i32, actions.items);
        assert(states.items.len == actions.items.len);
        const acts_owned = try actions.toOwnedSlice(gpa);
        errdefer gpa.free(acts_owned);
        return .{
            .prop_idx = self.prop_idx,
            .states = try states.toOwnedSlice(gpa),
            .actions = acts_owned,
        };
    }
};

/// On-the-fly monitor for all pure-safety temporal properties during BFS.
pub const SafetyMonitor = struct {
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    trackers: std.ArrayList(SafetyTracker) = .empty,
    edge_head: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    edge_nodes: std.ArrayList(EdgeNode) = .empty,
    atom_cache: std.AutoHashMapUnmanaged(u64, bool) = .empty,
    eval_stack: std.ArrayList(EvalFrame) = .empty,
    skip_atom_cache: bool = false,

    pub fn init(gpa: std.mem.Allocator, pool: *const TempExprPool) SafetyMonitor {
        assert(pool.nodes.items.len < invalid_id);
        assert(pool.atoms.items.len < invalid_id);
        return .{ .gpa = gpa, .pool = pool };
    }

    pub fn deinit(self: *SafetyMonitor) void {
        assert(self.edge_nodes.items.len >= self.edge_head.count());
        assert(self.eval_stack.items.len == 0);
        for (self.trackers.items) |*tr| tr.deinit(self.gpa);
        mem_util.deinit_fields(self, self.gpa);
    }

    pub fn reset(self: *SafetyMonitor) void {
        assert(self.eval_stack.items.len == 0);
        self.edge_head.clearRetainingCapacity();
        self.edge_nodes.clearRetainingCapacity();
        self.atom_cache.clearRetainingCapacity();
        for (self.trackers.items) |*tr| tr.reset();
        assert(self.edge_nodes.items.len == 0);
    }

    pub fn add_tracker(self: *SafetyMonitor, prop_idx: u32, tab: Tableau) Error!void {
        assert(tab.form_ids.items.len > 0);
        assert(prop_idx < invalid_id);
        try self.trackers.append(self.gpa, .{ .prop_idx = prop_idx, .tab = tab });
    }

    /// Checks all pure-safety trackers directly over a recorded `CsrGraph` in BFS order without
    /// duplicating graph edges into `edge_head`/`edge_nodes`.
    pub fn check_graph(
        self: *SafetyMonitor,
        graph: *const types.CsrGraph,
        ev: SafetyEval,
        skip_atom_cache: bool,
    ) Error!?SafetyHit {
        assert(self.trackers.items.len > 0);
        assert(self.eval_stack.items.len == 0);
        if (graph.state_count == 0) return null;
        self.reset();
        const prev_skip = self.skip_atom_cache;
        self.skip_atom_cache = skip_atom_cache;
        defer self.skip_atom_cache = prev_skip;
        for (self.trackers.items) |*tr| {
            if (try self.check_tracker_graph(tr, graph, ev)) |hit| return hit;
        }
        return null;
    }

    pub fn check_tracker_graph(
        self: *SafetyMonitor,
        tr: *SafetyTracker,
        graph: *const types.CsrGraph,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(tr.work.items.len == 0);
        assert(graph.offsets.len == graph.state_count + 1);
        errdefer tr.work.clearRetainingCapacity();
        for (graph.init_indices) |s| {
            for (tr.tab.init.items) |p| {
                if (!try self.particle_holds(&tr.tab, p, s, ev)) continue;
                if (tr.tab.particles.items[p].next.len == 0) {
                    tr.work.clearRetainingCapacity();
                    return try tr.reconstruct(self.gpa, invalid_id, invalid_id, s, -1);
                }
                if (try tr.record_pair(self.gpa, s, p, .{
                    .prev_state = invalid_id,
                    .prev_part = invalid_id,
                    .act = -1,
                })) {
                    try tr.work.append(self.gpa, .{ .state = s, .part = p });
                }
            }
        }
        var head: usize = 0;
        while (head < tr.work.items.len) : (head += 1) {
            const item = tr.work.items[head];
            var e = graph.offsets[item.state];
            const e_end = graph.offsets[item.state + 1];
            while (e < e_end) : (e += 1) {
                if (try self.try_transition(
                    tr,
                    item.state,
                    item.part,
                    graph.edges[e],
                    graph.edge_acts[e],
                    ev,
                )) |hit| {
                    tr.work.clearRetainingCapacity();
                    return hit;
                }
            }
        }
        tr.work.clearRetainingCapacity();
        return null;
    }

    pub fn on_init(
        self: *SafetyMonitor,
        state_id: u32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(self.trackers.items.len > 0);
        assert(self.eval_stack.items.len == 0);
        for (self.trackers.items) |*tr| {
            for (tr.tab.init.items) |p| {
                if (!try self.particle_holds(&tr.tab, p, state_id, ev)) continue;
                if (tr.tab.particles.items[p].next.len == 0) {
                    return try tr.reconstruct(self.gpa, invalid_id, invalid_id, state_id, -1);
                }
                if (state_id != invalid_id) {
                    _ = try tr.record_pair(self.gpa, state_id, p, .{
                        .prev_state = invalid_id,
                        .prev_part = invalid_id,
                        .act = -1,
                    });
                }
            }
        }
        return null;
    }

    pub fn on_step(
        self: *SafetyMonitor,
        src_id: u32,
        dst_id: u32,
        act: i32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(src_id != invalid_id);
        assert(self.trackers.items.len > 0);
        if (dst_id != invalid_id) {
            const head = self.edge_head.get(src_id) orelse invalid_id;
            const idx: u32 = @intCast(self.edge_nodes.items.len);
            try self.edge_nodes.append(self.gpa, .{ .to = dst_id, .act = act, .next = head });
            try self.edge_head.put(self.gpa, src_id, idx);
        }
        for (self.trackers.items) |*tr| {
            if (try self.step_tracker(tr, src_id, dst_id, act, ev)) |hit| return hit;
        }
        return null;
    }

    fn step_tracker(
        self: *SafetyMonitor,
        tr: *SafetyTracker,
        src_id: u32,
        dst_id: u32,
        act: i32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(src_id != invalid_id);
        assert(tr.work.items.len == 0);
        var node = tr.state_parts.get(src_id) orelse invalid_id;
        while (node != invalid_id) {
            const p = tr.part_nodes.items[node].part;
            node = tr.part_nodes.items[node].next;
            if (try self.try_transition(tr, src_id, p, dst_id, act, ev)) |hit| {
                tr.work.clearRetainingCapacity();
                return hit;
            }
        }
        var steps: u32 = 0;
        while (tr.work.pop()) |item| : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            var en = self.edge_head.get(item.state) orelse invalid_id;
            while (en != invalid_id) {
                const edge = self.edge_nodes.items[en];
                en = edge.next;
                if (try self.try_transition(
                    tr,
                    item.state,
                    item.part,
                    edge.to,
                    edge.act,
                    ev,
                )) |hit| {
                    tr.work.clearRetainingCapacity();
                    return hit;
                }
            }
        }
        return null;
    }

    fn try_transition(
        self: *SafetyMonitor,
        tr: *SafetyTracker,
        src_id: u32,
        p: u32,
        dst_id: u32,
        act: i32,
        ev: SafetyEval,
    ) Error!?SafetyHit {
        assert(src_id != invalid_id);
        assert(p < tr.tab.particles.items.len);
        for (tr.tab.succ_of(p)) |q| {
            if (dst_id != invalid_id and tr.parents.contains(SafetyTracker.pair_key(dst_id, q))) {
                continue;
            }
            if (!try self.particle_holds(&tr.tab, q, dst_id, ev)) continue;
            if (tr.tab.particles.items[q].next.len == 0) {
                return try tr.reconstruct(self.gpa, src_id, p, dst_id, act);
            }
            if (dst_id != invalid_id) {
                if (try tr.record_pair(self.gpa, dst_id, q, .{
                    .prev_state = src_id,
                    .prev_part = p,
                    .act = act,
                })) {
                    try tr.work.append(self.gpa, .{ .state = dst_id, .part = q });
                }
            }
        }
        return null;
    }

    fn particle_holds(
        self: *SafetyMonitor,
        tab: *const Tableau,
        p: u32,
        state_id: u32,
        ev: SafetyEval,
    ) Error!bool {
        assert(p < tab.particles.items.len);
        assert(self.eval_stack.items.len == 0);
        for (tab.preds_of(p)) |pred| {
            if (!try self.eval_pred(pred, state_id, ev)) return false;
        }
        return true;
    }

    pub fn eval_pred(
        self: *SafetyMonitor,
        root: TempId,
        state_id: u32,
        ev: SafetyEval,
    ) Error!bool {
        assert(self.pool.level(root) <= level_state);
        assert(self.eval_stack.items.len == 0);
        defer self.eval_stack.clearRetainingCapacity();
        const atom_fn = SafetyMonitor.eval_state_atom;
        const stack = &self.eval_stack;
        return eval_bool_heap(self.gpa, self.pool, stack, root, self, atom_fn, state_id, ev);
    }

    pub fn eval_state_atom(
        self: *SafetyMonitor,
        atom_index: u32,
        state_id: u32,
        ev: SafetyEval,
    ) Error!bool {
        assert(atom_index < self.pool.atoms.items.len);
        const info = self.pool.atoms.items[atom_index];
        assert(info.kind != .action_pred);
        if (state_id != invalid_id and !self.skip_atom_cache) {
            const key = (@as(u64, state_id) << 32) | atom_index;
            if (self.atom_cache.get(key)) |cached| return cached;
            const v = try ev.eval_atom(state_id, info.ext_id);
            try self.atom_cache.put(self.gpa, key, v);
            return v;
        }
        return ev.eval_atom(state_id, info.ext_id);
    }
};
