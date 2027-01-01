//! Liveness lasso reconstruction: PEM target collection, BFS paths and
//! counterexample projection for `Search`.

const std = @import("std");
const assert = std.debug.assert;

const liveness = @import("liveness.zig");
const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_scc = @import("liveness_scc.zig");
const liveness_search = @import("liveness_search.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const level_state = liveness_pool.level_state;
const level_action = liveness_pool.level_action;
const unvisited = liveness_pool.unvisited;
const path_root = liveness_pool.path_root;
const Error = liveness_pool.Error;
const Pem = liveness_normalize.Pem;
const Counterexample = liveness.Counterexample;
const state_sat_particle = liveness.state_sat_particle;
const Target = liveness_scc.Target;
const Goal = liveness_scc.Goal;
const mask_words_len = liveness_scc.mask_words_len;
const mask_clear = liveness_scc.mask_clear;
const MaskIter = liveness_scc.MaskIter;
const fill_mask_bits = liveness_scc.fill_mask_bits;
const Search = liveness_search.Search;

/// Finds an internal edge (optionally satisfying action formula `action`) in the component.
pub fn find_edge(self: *Search, members: []const u32, cid: u32, action: ?TempId) Error!?Target {
    assert(members.len > 0);
    if (action) |x| assert(self.chk.pool.level(x) <= level_action);
    for (members) |m| {
        var j = self.prod.adj_begin(m);
        while (j < self.prod.adj_begin(m + 1)) : (j += 1) {
            if (!try self.internal(m, j, cid)) continue;
            if (action) |x| {
                const s = self.prod.state_of(m);
                if (!try self.chk.eval_pred(x, s, self.prod.adj_edge_of(j))) continue;
            }
            return .{ .node = m, .adj = j };
        }
    }
    return null;
}

/// Clears every still-pending literal of `rem` that holds at (`s`, `e`), recording `wit` for
/// it in `sp_wit`; returns how many were newly satisfied.
pub fn scan_pem_lits(
    self: *Search,
    rem: []u64,
    lits: []const TempId,
    s: u32,
    e: ?u32,
    wit: Target,
) Error!usize {
    assert(rem.len == mask_words_len(lits.len));
    assert(self.masks.sp_wit.items.len >= lits.len);
    var hit: usize = 0;
    var it_rem = MaskIter.init(rem);
    while (it_rem.next()) |k| {
        if (try self.chk.eval_pred(lits[k], s, e)) {
            self.masks.sp_wit.items[k] = wit;
            mask_clear(rem, k);
            hit += 1;
        }
    }
    return hit;
}

pub fn collect_pem_ae_state(self: *Search, members: []const u32, lits: []const TempId) Error!bool {
    assert(members.len > 0);
    assert(lits.len <= invalid_id);
    if (lits.len == 0) return true;
    const gpa = self.chk.gpa;
    try self.masks.sp_ae_s.resize(gpa, mask_words_len(lits.len));
    try self.masks.sp_wit.resize(gpa, lits.len);
    const rem = self.masks.sp_ae_s.items;
    fill_mask_bits(rem, lits.len);
    var left = lits.len;
    for (members) |m| {
        const wit: Target = .{ .node = m, .adj = invalid_id };
        left -= try self.scan_pem_lits(rem, lits, self.prod.state_of(m), null, wit);
        if (left == 0) break;
    }
    if (left != 0) return false;
    try self.targets.appendSlice(gpa, self.masks.sp_wit.items[0..lits.len]);
    return true;
}

pub fn collect_pem_ae_action(
    self: *Search,
    members: []const u32,
    cid: u32,
    lits: []const TempId,
) Error!bool {
    assert(members.len > 0);
    assert(lits.len <= invalid_id);
    if (lits.len == 0) return true;
    const gpa = self.chk.gpa;
    try self.masks.sp_ae_a.resize(gpa, mask_words_len(lits.len));
    try self.masks.sp_wit.resize(gpa, lits.len);
    const rem = self.masks.sp_ae_a.items;
    fill_mask_bits(rem, lits.len);
    var left = lits.len;
    for (members) |m| {
        const s = self.prod.state_of(m);
        var j = self.singleton_first orelse self.prod.adj_begin(m);
        const end = self.prod.adj_begin(m + 1);
        while (j < end and left > 0) : (j += 1) {
            if (!try self.internal(m, j, cid)) continue;
            const e = self.prod.adj_edge_of(j);
            left -= try self.scan_pem_lits(rem, lits, s, e, .{ .node = m, .adj = j });
        }
        if (left == 0) break;
    }
    if (left != 0) return false;
    try self.targets.appendSlice(gpa, self.masks.sp_wit.items[0..lits.len]);
    return true;
}

pub fn collect_pem_targets(self: *Search, members: []const u32, cid: u32, pem: Pem) Error!bool {
    assert(members.len > 0);
    assert(pem.group < self.norm.groups.items.len);
    if (!try self.collect_pem_ae_state(members, self.norm.range_lits(pem.ae_state))) {
        return false;
    }
    return self.collect_pem_ae_action(members, cid, self.norm.range_lits(pem.ae_action));
}

pub fn goal_reached(self: *const Search, goal: Goal, n: u32) bool {
    assert(n < self.active_comp.len);
    assert(self.active_comp.len == self.index.len);
    return switch (goal) {
        .component => |cid| self.active_comp[n] == cid,
        .node => |target| n == target,
    };
}

/// Breadth-first shortest path into `path_nodes`/`path_edges` (live-graph edge indices).
/// `inside` restricts the walk to `ea`-respecting edges of component `cid`; `min_one`
/// requires a path of at least one edge.
pub fn ensure_bfs_bufs(self: *Search) Error!void {
    const n = self.prod.node_count();
    assert(n > 0);
    assert(self.prev.len == self.prev_e.len);
    if (self.prev.len > 0) return;
    const gpa = self.chk.gpa;
    const prev = try gpa.alloc(i64, n);
    errdefer gpa.free(prev);
    const prev_e = try gpa.alloc(u32, n);
    self.prev = prev;
    self.prev_e = prev_e;
}

pub fn bfs_from_inits(self: *Search, cid: u32) Error!bool {
    assert(self.prod.has_inits);
    assert(cid < self.comp_count or self.active_comp.ptr != self.comp.ptr);
    if (!self.prod.live_view or self.prod.init_part == self.prod.loop_part) {
        return self.bfs(self.prod.inits(), .{ .component = cid }, null, false);
    }
    try self.ensure_bfs_bufs();
    @memset(self.prev, unvisited);
    self.queue.clearRetainingCapacity();
    const live = self.chk.live;
    for (self.chk.csr.init_indices) |s0| {
        if (!try state_sat_particle(self.chk, self.tab, s0, self.prod.init_part)) continue;
        var e: u32 = live.edge_begin(s0);
        while (e < live.edge_begin(s0 + 1)) : (e += 1) {
            const t = live.edge_dst(s0, e);
            const is_seed = self.prod.all_active or self.prod.is_loop_init(t);
            if (!is_seed or self.prev[t] != unvisited) continue;
            self.prev[t] = -3 - @as(i64, s0);
            self.prev_e[t] = e;
            try self.queue.append(self.chk.gpa, t);
        }
    }
    return self.bfs_drain(.{ .component = cid }, null);
}

pub fn bfs(self: *Search, from: []const u32, goal: Goal, cid: ?u32, min_one: bool) Error!bool {
    assert(from.len > 0);
    try self.ensure_bfs_bufs();
    assert(self.prev.len == self.prod.node_count());
    @memset(self.prev, unvisited);
    self.queue.clearRetainingCapacity();
    for (from) |f| {
        if (!self.prod.is_active(f)) continue;
        if (!min_one) {
            if (self.prev[f] == unvisited) {
                self.prev[f] = path_root;
                try self.queue.append(self.chk.gpa, f);
            }
        } else {
            try self.bfs_expand(f, -3 - @as(i64, f), cid);
        }
    }
    return self.bfs_drain(goal, cid);
}

pub fn bfs_drain(self: *Search, goal: Goal, cid: ?u32) Error!bool {
    assert(self.prev.len == self.prod.node_count());
    assert(self.queue.items.len <= self.prev.len);
    var head: usize = 0;
    while (head < self.queue.items.len) : (head += 1) {
        const n = self.queue.items[head];
        if (self.goal_reached(goal, n)) {
            try self.bfs_path(n);
            return true;
        }
        try self.bfs_expand(n, n, cid);
    }
    return false;
}

pub fn bfs_expand(self: *Search, n: u32, link: i64, cid: ?u32) Error!void {
    assert(n < self.prev.len);
    assert(link != unvisited);
    var j = self.prod.adj_begin(n);
    while (j < self.prod.adj_begin(n + 1)) : (j += 1) {
        const w = self.prod.adj_to_of(n, j);
        if (!self.prod.is_active(w)) continue;
        if (cid) |c| {
            if (!try self.internal(n, j, c)) continue;
        }
        if (self.prev[w] != unvisited) continue;
        self.prev[w] = link;
        self.prev_e[w] = self.prod.adj_edge_of(j);
        try self.queue.append(self.chk.gpa, w);
    }
}

pub fn bfs_path(self: *Search, goal: u32) Error!void {
    assert(self.prev[goal] != unvisited);
    const gpa = self.chk.gpa;
    self.path_nodes.clearRetainingCapacity();
    self.path_edges.clearRetainingCapacity();
    var x = goal;
    var steps: u32 = 0;
    while (steps < self.prev.len + 1) : (steps += 1) {
        try self.path_nodes.append(gpa, x);
        const p = self.prev[x];
        if (p == path_root) break;
        try self.path_edges.append(gpa, self.prev_e[x]);
        if (p <= -3) {
            try self.path_nodes.append(gpa, @intCast(-3 - p));
            break;
        }
        x = @intCast(p);
    }
    assert(self.path_nodes.items.len == self.path_edges.items.len + 1);
    std.mem.reverse(u32, self.path_nodes.items);
    std.mem.reverse(u32, self.path_edges.items);
}

pub fn append_path(self: *Search) Error!void {
    assert(self.path_nodes.items.len == self.path_edges.items.len + 1);
    assert(self.cyc_nodes.items.len > 0);
    try self.cyc_nodes.appendSlice(self.chk.gpa, self.path_nodes.items[1..]);
    try self.cyc_edges.appendSlice(self.chk.gpa, self.path_edges.items);
}

pub fn counterexample(self: *Search, cid: u32) Error!Counterexample {
    const gpa = self.chk.gpa;
    assert(self.prod.has_inits);
    if (!try self.bfs_from_inits(cid)) return error.InternalNoPath;
    self.pre_nodes.clearRetainingCapacity();
    self.pre_edges.clearRetainingCapacity();
    try self.pre_nodes.appendSlice(gpa, self.path_nodes.items);
    try self.pre_edges.appendSlice(gpa, self.path_edges.items);
    const entry = self.pre_nodes.items[self.pre_nodes.items.len - 1];
    self.cyc_nodes.clearRetainingCapacity();
    self.cyc_edges.clearRetainingCapacity();
    try self.cyc_nodes.append(gpa, entry);
    var cur = entry;
    for (self.targets.items) |t| {
        if (cur != t.node) {
            const from = [1]u32{cur};
            const found = try self.bfs(&from, .{ .node = t.node }, cid, false);
            if (!found) return error.InternalNoPath;
            try self.append_path();
            cur = t.node;
        }
        if (t.adj != invalid_id) {
            cur = self.prod.adj_to_of(t.node, t.adj);
            try self.cyc_nodes.append(gpa, cur);
            try self.cyc_edges.append(gpa, self.prod.adj_edge_of(t.adj));
        }
    }
    if (cur != entry or self.cyc_edges.items.len == 0) {
        const from = [1]u32{cur};
        const found = try self.bfs(&from, .{ .node = entry }, cid, cur == entry);
        if (!found) return error.InternalNoPath;
        try self.append_path();
    }
    assert(self.cyc_nodes.items.len == self.cyc_edges.items.len + 1);
    return self.project();
}

fn action_formula_differs(
    self: *Search,
    lit: TempId,
    state: u32,
    edge: u32,
    stutter_e: u32,
) Error!bool {
    assert(state < self.chk.live.state_count);
    assert(self.chk.pool.level(lit) <= level_action);
    const on_edge = try self.chk.eval_pred(lit, state, edge);
    const on_stutter = try self.chk.eval_pred(lit, state, stutter_e);
    return on_edge != on_stutter;
}

pub fn is_nonstutter_self_loop(self: *Search, state: u32, edge: u32) Error!bool {
    const live = self.chk.live;
    assert(state < live.state_count);
    assert(edge >= live.edge_begin(state));
    assert(edge < live.edge_begin(state + 1));
    assert(live.edge_dst(state, edge) == state);
    if (live.edge_act_at(state, edge) < 0) return false;
    if (live.edge_csr.len > 0) return live.edge_csr[edge] != invalid_id;
    var stutter_e: u32 = invalid_id;
    var e: u32 = live.edge_begin(state);
    while (e < live.edge_begin(state + 1)) : (e += 1) {
        if (live.edge_act_at(state, e) < 0) {
            stutter_e = e;
            break;
        }
    }
    if (stutter_e == invalid_id) return true;
    for (self.ea_action.items) |lit| {
        if (try action_formula_differs(self, lit, state, edge, stutter_e)) return true;
    }
    for (self.masks.class_ae_a.items) |lit| {
        if (try action_formula_differs(self, lit, state, edge, stutter_e)) return true;
    }
    for (self.class) |pi| {
        for (self.norm.range_streett(self.norm.pems.items[pi].streett)) |sp| {
            if (self.chk.pool.level(sp.ea_body) > level_state and
                try action_formula_differs(self, sp.ea_body, state, edge, stutter_e))
            {
                return true;
            }
            if (self.chk.pool.level(sp.ae_body) > level_state and
                try action_formula_differs(self, sp.ae_body, state, edge, stutter_e))
            {
                return true;
            }
        }
    }
    return false;
}

/// Projects the product lasso onto graph states, collapsing stuttering steps while
/// preserving non-stuttering self-loops (such as symmetry quotient edges).
pub fn project(self: *Search) Error!Counterexample {
    assert(self.pre_nodes.items.len >= 1);
    assert(self.cyc_nodes.items.len >= 2);
    const gpa = self.chk.gpa;
    const live = self.chk.live;
    var states: std.ArrayList(u32) = .empty;
    errdefer states.deinit(gpa);
    var actions: std.ArrayList(i32) = .empty;
    errdefer actions.deinit(gpa);
    var last: u32 = invalid_id;
    for (self.pre_nodes.items, 0..) |n, i| {
        const st = self.prod.state_of(n);
        const is_loop = i > 0 and st == last and
            try self.is_nonstutter_self_loop(st, self.pre_edges.items[i - 1]);
        if (st == last and !is_loop) continue;
        last = st;
        try states.append(gpa, last);
        const act = if (i == 0) -1 else live.edge_act_at(
            self.prod.state_of(self.pre_nodes.items[i - 1]),
            self.pre_edges.items[i - 1],
        );
        try actions.append(gpa, act);
    }
    const loop_start = states.items.len - 1;
    var loop_action: i32 = -1;
    const cyc = self.cyc_nodes.items;
    for (cyc[1..], 1..) |n, i| {
        const st = self.prod.state_of(n);
        const edge = self.cyc_edges.items[i - 1];
        const is_loop = st == last and try self.is_nonstutter_self_loop(st, edge);
        if (st == last and !is_loop) continue;
        const act = live.edge_act_at(self.prod.state_of(cyc[i - 1]), edge);
        if (i == cyc.len - 1) {
            loop_action = act;
            break;
        }
        last = st;
        try states.append(gpa, last);
        try actions.append(gpa, act);
    }
    const tail = states.items.len - 1;
    const closes = states.items[tail] == states.items[loop_start];
    if (loop_action < 0 and tail > loop_start and closes) {
        loop_action = actions.pop().?;
        _ = states.pop();
    }
    const stutter = states.items.len - 1 == loop_start and loop_action < 0;
    assert(states.items.len == actions.items.len);
    const actions_owned = try actions.toOwnedSlice(gpa);
    errdefer gpa.free(actions_owned);
    return .{
        .states = try states.toOwnedSlice(gpa),
        .actions = actions_owned,
        .loop_to = if (stutter) -1 else @intCast(loop_start),
        .loop_action = loop_action,
    };
}
