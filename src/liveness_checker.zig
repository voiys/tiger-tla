//! Liveness predicate evaluation over a `LiveGraph` (`Checker`), with bounded
//! explicit-stack boolean evaluation.

const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");

const liveness = @import("liveness.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_scc = @import("liveness_scc.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const level_action = liveness_pool.level_action;
const steps_max = liveness_pool.steps_max;
const Error = liveness_pool.Error;
const AtomInfo = liveness_pool.AtomInfo;
const TempExprPool = liveness_pool.TempExprPool;
const GraphEvaluator = liveness.GraphEvaluator;
const LiveGraph = liveness.LiveGraph;
const mask_set = liveness_scc.mask_set;
const mask_test = liveness_scc.mask_test;

pub const EvalFrame = struct {
    node: TempId,
    next_kid: u32,
};

/// Evaluates the boolean formula `root` (constants, atoms, `~`, `/\`, `\/`) with a growable
/// explicit stack. Atoms go to `atom_fn(ctx, atom_index, p1, p2)`; `/\` and `\/` short-circuit.
pub fn eval_bool_heap(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    stack: *std.ArrayList(EvalFrame),
    root: TempId,
    ctx: anytype,
    comptime atom_fn: anytype,
    p1: anytype,
    p2: anytype,
) Error!bool {
    assert(pool.level(root) <= level_action);
    assert(root < pool.nodes.items.len);
    stack.clearRetainingCapacity();
    try stack.append(gpa, .{ .node = root, .next_kid = 0 });
    var last: bool = false;
    var steps: u32 = 0;
    while (stack.items.len > 0) : (steps += 1) {
        if (steps >= steps_max) return error.StepLimitExceeded;
        const top = &stack.items[stack.items.len - 1];
        const n = pool.node(top.node);
        switch (n.kind) {
            .bool_const => {
                last = n.a == 1;
                _ = stack.pop();
            },
            .atom => {
                last = try atom_fn(ctx, n.a, p1, p2);
                _ = stack.pop();
            },
            .not_op => if (top.next_kid == 0) {
                top.next_kid = 1;
                try stack.append(gpa, .{ .node = n.a, .next_kid = 0 });
            } else {
                last = !last;
                _ = stack.pop();
            },
            .and_op, .or_op => {
                assert(n.kids_len >= 2);
                const is_and = n.kind == .and_op;
                const settled = top.next_kid > 0 and last != is_and;
                if (settled or top.next_kid == n.kids_len) {
                    _ = stack.pop();
                } else {
                    const kid = pool.kids.items[n.kids_start + top.next_kid];
                    top.next_kid += 1;
                    try stack.append(gpa, .{ .node = kid, .next_kid = 0 });
                }
            },
            .always, .eventually => unreachable,
        }
    }
    return last;
}

/// Like `eval_bool_heap` on a 64-frame stack; null when the formula nests deeper than that.
pub fn eval_bool_fixed(
    pool: *const TempExprPool,
    root: TempId,
    ctx: anytype,
    comptime atom_fn: anytype,
    p1: anytype,
    p2: anytype,
) Error!?bool {
    assert(pool.level(root) <= level_action);
    assert(root < pool.nodes.items.len);
    var stack: [64]EvalFrame = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root, .next_kid = 0 };
    var last: bool = false;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= steps_max) return error.StepLimitExceeded;
        const top = &stack[sp - 1];
        const n = pool.node(top.node);
        switch (n.kind) {
            .bool_const => {
                last = n.a == 1;
                sp -= 1;
            },
            .atom => {
                last = try atom_fn(ctx, n.a, p1, p2);
                sp -= 1;
            },
            .not_op => if (top.next_kid == 0) {
                if (sp == stack.len) return null;
                top.next_kid = 1;
                stack[sp] = .{ .node = n.a, .next_kid = 0 };
                sp += 1;
            } else {
                last = !last;
                sp -= 1;
            },
            .and_op, .or_op => {
                assert(n.kids_len >= 2);
                const is_and = n.kind == .and_op;
                if ((top.next_kid > 0 and last != is_and) or top.next_kid == n.kids_len) {
                    sp -= 1;
                } else {
                    if (sp == stack.len) return null;
                    const kid = pool.kids.items[n.kids_start + top.next_kid];
                    top.next_kid += 1;
                    stack[sp] = .{ .node = kid, .next_kid = 0 };
                    sp += 1;
                }
            },
            .always, .eventually => unreachable,
        }
    }
    return last;
}

/// Fills `todo` with the literals of `idxs` not evaluated yet and returns how many there are;
/// null when an already evaluated one is unsatisfied (so the whole conjunction fails).
pub fn gather_todo(done: []u64, sat: []u64, todo: []u64, idxs: []const u32) ?usize {
    assert(done.len == sat.len);
    assert(done.len == todo.len);
    @memset(todo, 0);
    var left: usize = 0;
    for (idxs) |u| {
        if (mask_test(done, u)) {
            if (!mask_test(sat, u)) return null;
        } else if (!mask_test(todo, u)) {
            mask_set(todo, u);
            left += 1;
        }
    }
    return left;
}

pub const Checker = struct {
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    csr: *const types.CsrGraph,
    evaluator: GraphEvaluator,
    live: *const LiveGraph,
    state_cache: []std.ArrayList(u8),
    edge_cache: []std.ArrayList(u8),
    eval_stack: std.ArrayList(EvalFrame),

    pub fn init(
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        csr: *const types.CsrGraph,
        live: *const LiveGraph,
        evaluator: GraphEvaluator,
    ) Error!Checker {
        assert(pool.atoms.items.len < invalid_id);
        assert(live.state_count == csr.state_count);
        const atom_count = pool.atoms.items.len;
        const state_cache = try gpa.alloc(std.ArrayList(u8), atom_count);
        errdefer gpa.free(state_cache);
        const edge_cache = try gpa.alloc(std.ArrayList(u8), atom_count);
        @memset(state_cache, .empty);
        @memset(edge_cache, .empty);
        return .{
            .gpa = gpa,
            .pool = pool,
            .csr = csr,
            .evaluator = evaluator,
            .live = live,
            .state_cache = state_cache,
            .edge_cache = edge_cache,
            .eval_stack = .empty,
        };
    }

    pub fn deinit(self: *Checker) void {
        assert(self.state_cache.len == self.edge_cache.len);
        assert(self.state_cache.len == self.pool.atoms.items.len);
        for (self.state_cache) |*c| c.deinit(self.gpa);
        for (self.edge_cache) |*c| c.deinit(self.gpa);
        self.gpa.free(self.state_cache);
        self.gpa.free(self.edge_cache);
        self.eval_stack.deinit(self.gpa);
    }

    fn precomputed_bits(self: *const Checker, info: AtomInfo) ?[]const u64 {
        assert(self.live.state_count == self.csr.state_count);
        assert(info.kind != .action_pred);
        assert(info.ext_id < invalid_id);
        const table = switch (info.kind) {
            .state_pred => self.evaluator.state_bits,
            .enabled_angle => self.evaluator.enabled_bits,
            .action_pred => unreachable,
        };
        if (info.ext_id < table.len and table[info.ext_id].len > 0) {
            return table[info.ext_id];
        }
        return null;
    }

    /// Evaluates every fairness `ENABLED <<A>>_v` atom on every state up front (TLC's order).
    pub fn precheck_enabled(self: *Checker) Error!void {
        assert(self.state_cache.len == self.pool.atoms.items.len);
        assert(self.live.state_count == self.csr.state_count);
        for (self.pool.atoms.items, 0..) |info, index| {
            if (info.kind != .enabled_angle) continue;
            if (self.precomputed_bits(info) != null) continue;
            var s: u32 = 0;
            while (s < self.live.state_count) : (s += 1) {
                _ = try self.eval_state_atom(@intCast(index), info, s);
            }
        }
    }

    fn precomputed_single_root(self: *const Checker, root: TempId) bool {
        var cur = root;
        if (self.pool.node(cur).kind == .not_op) cur = self.pool.node(cur).a;
        const nd = self.pool.node(cur);
        if (nd.kind != .atom) return false;
        const info = self.pool.atoms.items[nd.a];
        if (info.kind == .action_pred) {
            return info.ext_id < self.evaluator.action_bits.len and
                self.evaluator.action_bits[info.ext_id].len > 0;
        }
        return self.precomputed_bits(info) != null;
    }

    fn is_fairness_only_root(self: *const Checker, root: TempId) bool {
        var stk: [64]TempId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var saw_atom = false;
        while (sp > 0) {
            sp -= 1;
            const id = stk[sp];
            const nd = self.pool.node(id);
            switch (nd.kind) {
                .bool_const => {},
                .atom => {
                    saw_atom = true;
                    if (!self.pool.atoms.items[nd.a].from_fairness) return false;
                },
                .not_op, .always, .eventually => {
                    if (sp >= stk.len) return false;
                    stk[sp] = nd.a;
                    sp += 1;
                },
                .and_op, .or_op => {
                    for (self.pool.kids_of(id)) |k| {
                        if (sp >= stk.len) return false;
                        stk[sp] = k;
                        sp += 1;
                    }
                },
            }
        }
        return saw_atom;
    }

    fn precheck_temp_root(self: *Checker, root: TempId) Error!void {
        assert(root < self.pool.nodes.items.len);
        const lvl = self.pool.level(root);
        if (lvl > level_action) return;
        if (lvl == level_action and self.is_fairness_only_root(root)) return;
        if (self.precomputed_single_root(root)) return;
        if (lvl < level_action) {
            var s: u32 = 0;
            while (s < self.live.state_count) : (s += 1) {
                _ = try self.eval_pred(root, s, null);
            }
            return;
        }
        var s: u32 = 0;
        while (s < self.live.state_count) : (s += 1) {
            var e = self.live.edge_start[s];
            while (e < self.live.edge_start[s + 1]) : (e += 1) {
                _ = try self.eval_pred(root, s, e);
            }
        }
    }

    fn all_tableau_preds_precomputed(self: *const Checker, tab: *const liveness.Tableau) bool {
        assert(tab.particles.items.len > 0);
        assert(self.live.state_count == self.csr.state_count);
        for (tab.pred_ids.items) |pid| {
            if (!self.precomputed_single_root(pid)) return false;
        }
        return true;
    }

    /// Evaluates each tableau particle's state predicates left-to-right with short-circuiting
    /// on every reachable state, matching TLC's `TableauLiveChecker.addNextState` /
    /// `TBGraphNode.isConsistent` order (avoiding spurious errors in pruned branches).
    fn precheck_tableau(self: *Checker, tab: *const liveness.Tableau) Error!void {
        assert(tab.particles.items.len > 0);
        assert(self.live.state_count == self.csr.state_count);
        if (tab.pred_ids.items.len == 0 or self.all_tableau_preds_precomputed(tab)) return;
        const pc = tab.particle_count();
        var p: u32 = 0;
        while (p < pc) : (p += 1) {
            const preds = tab.preds_of(p);
            if (preds.len == 0) continue;
            if (preds.len == 1 and self.precomputed_single_root(preds[0])) continue;
            var s: u32 = 0;
            while (s < self.live.state_count) : (s += 1) {
                _ = try liveness.state_sat_particle(self, tab, s, p);
            }
        }
    }

    /// Evaluates every ENABLED, PEM state/action, and tableau particle formula referenced by
    /// `norm` on every reachable state/step up front, preserving short-circuit semantics
    /// within compound action formulas (`<<A>>_v`/`[A]_v`) and tableau particles (matching TLC).
    pub fn precheck_atoms(self: *Checker, norm: *const liveness.Normalized) Error!void {
        assert(self.state_cache.len == self.pool.atoms.items.len);
        assert(self.live.state_count == self.csr.state_count);
        try self.precheck_enabled();
        var seen: std.AutoHashMapUnmanaged(TempId, void) = .empty;
        defer seen.deinit(self.gpa);
        for (norm.lits.items) |lit| {
            if (!(try seen.getOrPut(self.gpa, lit)).found_existing) {
                try self.precheck_temp_root(lit);
            }
        }
        for (norm.streett.items) |sp| {
            if (!(try seen.getOrPut(self.gpa, sp.ea_body)).found_existing) {
                try self.precheck_temp_root(sp.ea_body);
            }
            if (!(try seen.getOrPut(self.gpa, sp.ae_body)).found_existing) {
                try self.precheck_temp_root(sp.ae_body);
            }
        }
        for (norm.groups.items) |*grp| {
            try self.precheck_tableau(&grp.tableau);
        }
    }

    pub fn eval_atom(self: *Checker, atom_index: u32, state: u32, edge: ?u32) Error!bool {
        assert(atom_index < self.pool.atoms.items.len);
        assert(state < self.live.state_count);
        const info = self.pool.atoms.items[atom_index];
        if (info.kind == .action_pred) {
            const e = edge orelse return error.ActionInStatePosition;
            return self.eval_edge_atom(atom_index, info, state, e);
        }
        return self.eval_state_atom(atom_index, info, state);
    }

    pub fn packed_bytes(count: u32) usize {
        assert(count < invalid_id);
        const bytes = (@as(usize, count) + 3) / 4;
        assert(bytes * 4 >= count);
        return bytes;
    }

    pub fn get_2bit(buf: []const u8, idx: u32) u2 {
        const byte_idx: usize = @intCast(idx >> 2);
        assert(byte_idx < buf.len);
        const shift: u3 = @intCast((idx & 3) * 2);
        const val: u2 = @truncate(buf[byte_idx] >> shift);
        assert(shift <= 6);
        return val;
    }

    pub fn set_2bit(buf: []u8, idx: u32, val: u2) void {
        const byte_idx: usize = @intCast(idx >> 2);
        assert(byte_idx < buf.len);
        assert(idx < invalid_id);
        const shift: u3 = @intCast((idx & 3) * 2);
        const mask: u8 = @as(u8, 0b11) << shift;
        buf[byte_idx] = (buf[byte_idx] & ~mask) | (@as(u8, val) << shift);
    }

    fn eval_state_atom(self: *Checker, atom_index: u32, info: AtomInfo, state: u32) Error!bool {
        assert(info.kind != .action_pred);
        assert(state < self.live.state_count);
        if (self.precomputed_bits(info)) |bits| {
            const w: usize = @intCast(state >> 6);
            assert(w < bits.len);
            return (bits[w] & (@as(u64, 1) << @intCast(state & 63))) != 0;
        }
        const cache = &self.state_cache[atom_index];
        if (cache.items.len == 0) {
            try cache.resize(self.gpa, packed_bytes(self.live.state_count));
            @memset(cache.items, 0);
        }
        const hit = get_2bit(cache.items, state);
        if (hit != 0) return hit == 2;
        const value = switch (info.kind) {
            .state_pred => try self.evaluator.state_atom(state, info.ext_id),
            .enabled_angle => try self.evaluator.enabled_angle(state, info.ext_id),
            .action_pred => unreachable,
        };
        set_2bit(cache.items, state, if (value) 2 else 1);
        return value;
    }

    pub fn eval_edge_atom(
        self: *Checker,
        atom_index: u32,
        info: AtomInfo,
        state: u32,
        edge: u32,
    ) Error!bool {
        assert(info.kind == .action_pred);
        assert(edge >= self.live.edge_start[state]);
        assert(edge < self.live.edge_start[state + 1]);
        if (info.ext_id < self.evaluator.action_bits.len and
            self.evaluator.action_bits[info.ext_id].len > 0)
        {
            const bits = self.evaluator.action_bits[info.ext_id];
            const w: usize = @intCast(edge >> 6);
            assert(w < bits.len);
            return (bits[w] & (@as(u64, 1) << @intCast(edge & 63))) != 0;
        }
        const cache = &self.edge_cache[atom_index];
        if (cache.items.len == 0) {
            try cache.resize(self.gpa, packed_bytes(self.live.edge_count()));
            @memset(cache.items, 0);
        }
        const hit = get_2bit(cache.items, edge);
        if (hit != 0) return hit == 2;
        const dst = self.live.edge_to[edge];
        const act = self.live.edge_act[edge];
        const csr_e = if (self.live.edge_csr.len > 0) self.live.edge_csr[edge] else invalid_id;
        const value = try self.evaluator.action_atom(state, dst, act, csr_e, info.ext_id);
        set_2bit(cache.items, edge, if (value) 2 else 1);
        return value;
    }

    /// Evaluates a non-temporal formula at `state` (and along `edge` for action atoms), with
    /// fast inline paths for leaf atoms/negations and a fixed stack for composite formulas.
    pub fn eval_pred(self: *Checker, root: TempId, state: u32, edge: ?u32) Error!bool {
        assert(self.pool.level(root) <= level_action);
        assert(state < self.live.state_count);
        const rn = self.pool.node(root);
        switch (rn.kind) {
            .bool_const => return rn.a == 1,
            .atom => return self.eval_atom(rn.a, state, edge),
            .not_op => {
                const sub = self.pool.node(rn.a);
                if (sub.kind == .atom) return !(try self.eval_atom(sub.a, state, edge));
                if (sub.kind == .bool_const) return sub.a == 0;
            },
            else => {},
        }
        return self.eval_pred_fast(root, state, edge);
    }

    /// Whether every formula of the non-empty `preds` holds at `state` (and along `edge`).
    pub fn eval_all(self: *Checker, preds: []const TempId, state: u32, edge: ?u32) Error!bool {
        assert(preds.len > 0);
        assert(state < self.live.state_count);
        for (preds) |x| {
            if (!try self.eval_pred(x, state, edge)) return false;
        }
        return true;
    }

    fn eval_pred_fast(self: *Checker, root: TempId, state: u32, edge: ?u32) Error!bool {
        assert(self.pool.level(root) <= level_action);
        assert(state < self.live.state_count);
        const atom_fn = Checker.eval_atom;
        if (try eval_bool_fixed(self.pool, root, self, atom_fn, state, edge)) |v| return v;
        return self.eval_pred_heap(root, state, edge);
    }

    fn eval_pred_heap(self: *Checker, root: TempId, state: u32, edge: ?u32) Error!bool {
        assert(self.pool.level(root) <= level_action);
        assert(state < self.live.state_count);
        const atom_fn = Checker.eval_atom;
        const stack = &self.eval_stack;
        return eval_bool_heap(self.gpa, self.pool, stack, root, self, atom_fn, state, edge);
    }
};
