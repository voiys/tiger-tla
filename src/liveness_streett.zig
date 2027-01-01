//! Liveness Streett refinement: per-component PEM / Streett pair evaluation and
//! sub-SCC refinement for `Search`.

const std = @import("std");
const assert = std.debug.assert;

const liveness = @import("liveness.zig");
const liveness_checker = @import("liveness_checker.zig");
const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_scc = @import("liveness_scc.zig");
const liveness_search = @import("liveness_search.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const level_state = liveness_pool.level_state;
const steps_max = liveness_pool.steps_max;
const Error = liveness_pool.Error;
const StreettPair = liveness_normalize.StreettPair;
const Pem = liveness_normalize.Pem;
const Counterexample = liveness.Counterexample;
const gather_todo = liveness_checker.gather_todo;
const mask_words_len = liveness_scc.mask_words_len;
const mask_set = liveness_scc.mask_set;
const mask_clear = liveness_scc.mask_clear;
const mask_test = liveness_scc.mask_test;
const MaskIter = liveness_scc.MaskIter;
const Search = liveness_search.Search;
const SubTarjanAdapter = Search.SubTarjanAdapter;

pub fn eval_class_ae_state(self: anytype, members: []const u32, ci: usize) Error!bool {
    assert(members.len > 0);
    assert(ci < self.masks.pem_ae_s_range.items.len);
    const r = self.masks.pem_ae_s_range.items[ci];
    if (r.len == 0) return true;
    const idxs = self.masks.pem_ae_s_idx.items[r.start..][0..r.len];
    const done = self.masks.done_s.items;
    const sat = self.masks.sat_s.items;
    const todo = self.masks.todo_s.items;
    var left = gather_todo(done, sat, todo, idxs) orelse return false;
    if (left == 0) return true;
    const lits = self.masks.class_ae_s.items;
    for (members) |m| {
        const s = self.prod.state_of(m);
        var it_todo = MaskIter.init(todo);
        while (it_todo.next()) |u| {
            if (try self.chk.eval_pred(lits[u], s, null)) {
                self.masks.wit_s.items[u] = m;
                mask_set(sat, u);
                mask_set(done, u);
                mask_clear(todo, u);
                left -= 1;
            }
        }
        if (left == 0) return true;
    }
    for (done, todo) |*d, t| d.* |= t;
    return false;
}

pub fn eval_class_ae_action(self: anytype, members: []const u32, cid: u32, ci: usize) Error!bool {
    assert(members.len > 0);
    assert(ci < self.masks.pem_ae_a_range.items.len);
    const r = self.masks.pem_ae_a_range.items[ci];
    if (r.len == 0) return true;
    const idxs = self.masks.pem_ae_a_idx.items[r.start..][0..r.len];
    const done = self.masks.done_a.items;
    const sat = self.masks.sat_a.items;
    const todo = self.masks.todo_a.items;
    var left = gather_todo(done, sat, todo, idxs) orelse return false;
    if (left == 0) return true;
    const lits = self.masks.class_ae_a.items;
    for (members) |m| {
        const s = self.prod.state_of(m);
        var j = self.singleton_first orelse self.prod.adj_begin(m);
        const end = self.prod.adj_begin(m + 1);
        while (j < end) : (j += 1) {
            if (!try self.internal(m, j, cid)) continue;
            const e = self.prod.adj_edge_of(j);
            var it_todo = MaskIter.init(todo);
            while (it_todo.next()) |u| {
                if (try self.chk.eval_pred(lits[u], s, e)) {
                    self.masks.wit_a.items[u] = .{ .node = m, .adj = j };
                    mask_set(sat, u);
                    mask_set(done, u);
                    mask_clear(todo, u);
                    left -= 1;
                }
            }
            if (left == 0) return true;
        }
    }
    for (done, todo) |*d, t| d.* |= t;
    return false;
}

pub fn collect_class_pem_targets(
    self: *Search,
    members: []const u32,
    cid: u32,
    ci: usize,
) Error!bool {
    assert(members.len > 0);
    assert(ci < self.class.len);
    if (!try self.eval_class_ae_state(members, ci)) return false;
    if (!try self.eval_class_ae_action(members, cid, ci)) return false;
    const gpa = self.chk.gpa;
    const sr = self.masks.pem_ae_s_range.items[ci];
    for (self.masks.pem_ae_s_idx.items[sr.start..][0..sr.len]) |u| {
        try self.targets.append(gpa, .{ .node = self.masks.wit_s.items[u], .adj = invalid_id });
    }
    const ar = self.masks.pem_ae_a_range.items[ci];
    for (self.masks.pem_ae_a_idx.items[ar.start..][0..ar.len]) |u| {
        try self.targets.append(gpa, self.masks.wit_a.items[u]);
    }
    return true;
}

pub fn streett_node_pass(
    self: anytype,
    members: []const u32,
    pairs: []const StreettPair,
    ea_s_left: *usize,
    ae_s_left: *usize,
) Error!void {
    assert(members.len > 0);
    assert(pairs.len > 0);
    assert(self.masks.sp_ea_s.items.len == mask_words_len(pairs.len));
    const ea_s = self.masks.sp_ea_s.items;
    const ae_s = self.masks.sp_ae_s.items;
    const has_wit = self.masks.sp_has_wit.items;
    for (members) |m| {
        if (ea_s_left.* == 0 and ae_s_left.* == 0) break;
        const s = self.prod.state_of(m);
        var it_ea_s = MaskIter.init(ea_s);
        while (it_ea_s.next()) |k| {
            if (!try self.chk.eval_pred(pairs[k].ea_body, s, null)) {
                mask_clear(ea_s, k);
                ea_s_left.* -= 1;
            }
        }
        var it_ae_s = MaskIter.init(ae_s);
        while (it_ae_s.next()) |k| {
            if (try self.chk.eval_pred(pairs[k].ae_body, s, null)) {
                self.masks.sp_wit.items[k] = .{ .node = m, .adj = invalid_id };
                mask_set(has_wit, k);
                mask_clear(ae_s, k);
                ae_s_left.* -= 1;
            }
        }
    }
}

pub fn streett_edge_pass(
    self: anytype,
    members: []const u32,
    cid: u32,
    pairs: []const StreettPair,
    ae_a_left: *usize,
    ea_a_left: *usize,
) Error!void {
    assert(members.len > 0);
    assert(pairs.len > 0);
    assert(self.masks.sp_ae_a.items.len == mask_words_len(pairs.len));
    for (members) |m| {
        if (ae_a_left.* == 0 and ea_a_left.* == 0) break;
        var j = self.singleton_first orelse self.prod.adj_begin(m);
        const end = self.prod.adj_begin(m + 1);
        while (j < end) : (j += 1) {
            if (!try self.internal(m, j, cid)) continue;
            try streett_edge_step(self, pairs, m, j, ae_a_left, ea_a_left);
            if (ae_a_left.* == 0 and ea_a_left.* == 0) break;
        }
    }
}

/// Settles the action-level Streett pair bits that the internal product edge `j` out of `m`
/// decides: witnesses `ae_a` bodies it satisfies and drops `ea_a` bodies it violates.
fn streett_edge_step(
    self: anytype,
    pairs: []const StreettPair,
    m: u32,
    j: u32,
    ae_a_left: *usize,
    ea_a_left: *usize,
) Error!void {
    assert(j >= self.prod.adj_begin(m));
    assert(j < self.prod.adj_begin(m + 1));
    assert(self.masks.sp_ea_a.items.len == mask_words_len(pairs.len));
    const ae_a = self.masks.sp_ae_a.items;
    const ea_a = self.masks.sp_ea_a.items;
    const has_wit = self.masks.sp_has_wit.items;
    const s = self.prod.state_of(m);
    const e = self.prod.adj_edge_of(j);
    var it_ae_a = MaskIter.init(ae_a);
    while (it_ae_a.next()) |k| {
        if (!try self.chk.eval_pred(pairs[k].ae_body, s, e)) continue;
        self.masks.sp_wit.items[k] = .{ .node = m, .adj = j };
        mask_set(has_wit, k);
        mask_clear(ae_a, k);
        ae_a_left.* -= 1;
        if (mask_test(ea_a, k)) {
            mask_clear(ea_a, k);
            ea_a_left.* -= 1;
        }
    }
    var it_ea_a = MaskIter.init(ea_a);
    while (it_ea_a.next()) |k| {
        if (!try self.chk.eval_pred(pairs[k].ea_body, s, e)) {
            mask_clear(ea_a, k);
            ea_a_left.* -= 1;
        }
    }
}

pub fn check_streett_pairs(self: anytype, members: []const u32, cid: u32, pem: Pem) Error!bool {
    assert(members.len > 0);
    assert(pem.streett.len > 0);
    assert(pem.group < self.norm.groups.items.len);
    const gpa = self.chk.gpa;
    const pairs = self.norm.range_streett(pem.streett);
    self.sub.viol_s.clearRetainingCapacity();
    self.sub.viol_a.clearRetainingCapacity();
    try self.masks.ensure_streett(gpa, pairs.len);
    var ea_s_left: usize = 0;
    var ae_s_left: usize = 0;
    for (pairs, 0..) |sp, k| {
        if (self.chk.pool.level(sp.ea_body) <= level_state) {
            mask_set(self.masks.sp_ea_s.items, k);
            ea_s_left += 1;
        }
        if (self.chk.pool.level(sp.ae_body) <= level_state) {
            mask_set(self.masks.sp_ae_s.items, k);
            ae_s_left += 1;
        }
    }
    if (ea_s_left > 0 or ae_s_left > 0) {
        try self.streett_node_pass(members, pairs, &ea_s_left, &ae_s_left);
    }
    var ae_a_left: usize = 0;
    var ea_a_left: usize = 0;
    for (pairs, 0..) |sp, k| {
        const ea_is_state = self.chk.pool.level(sp.ea_body) <= level_state;
        if (ea_is_state and mask_test(self.masks.sp_ea_s.items, k)) continue;
        if (mask_test(self.masks.sp_has_wit.items, k)) continue;
        if (self.chk.pool.level(sp.ae_body) > level_state) {
            mask_set(self.masks.sp_ae_a.items, k);
            ae_a_left += 1;
        }
        if (!ea_is_state) {
            mask_set(self.masks.sp_ea_a.items, k);
            ea_a_left += 1;
        }
    }
    if (ae_a_left > 0 or ea_a_left > 0) {
        try self.streett_edge_pass(members, cid, pairs, &ae_a_left, &ea_a_left);
    }
    for (pairs, 0..) |sp, k| {
        const ea_is_state = self.chk.pool.level(sp.ea_body) <= level_state;
        if (ea_is_state and mask_test(self.masks.sp_ea_s.items, k)) continue;
        if (mask_test(self.masks.sp_has_wit.items, k)) {
            if (comptime @TypeOf(self) == *Search) {
                try self.targets.append(gpa, self.masks.sp_wit.items[k]);
            }
            continue;
        }
        if (!ea_is_state and mask_test(self.masks.sp_ea_a.items, k)) continue;
        if (ea_is_state) {
            try self.sub.viol_s.append(gpa, sp.ea_body);
        } else {
            try self.sub.viol_a.append(gpa, sp.ea_body);
        }
    }
    return self.sub.viol_s.items.len == 0 and self.sub.viol_a.items.len == 0;
}

pub fn push_streett_frame(
    self: *Search,
    members: []const u32,
    base_ea_a: []const TempId,
) Error!void {
    assert(members.len > 0);
    assert(self.sub.viol_s.items.len > 0 or self.sub.viol_a.items.len > 0);
    const gpa = self.chk.gpa;
    const n_start: u32 = @intCast(self.sub.work_nodes.items.len);
    for (members) |m| {
        var keep = true;
        for (self.sub.viol_s.items) |x| {
            if (!try self.chk.eval_pred(x, self.prod.state_of(m), null)) {
                keep = false;
                break;
            }
        }
        if (keep) try self.sub.work_nodes.append(gpa, m);
    }
    const n_len: u32 = @intCast(self.sub.work_nodes.items.len - n_start);
    if (n_len == 0) return;
    const ea_start: u32 = @intCast(self.sub.work_ea_a.items.len);
    try self.sub.work_ea_a.appendSlice(gpa, base_ea_a);
    try self.sub.work_ea_a.appendSlice(gpa, self.sub.viol_a.items);
    const ea_len: u32 = @intCast(self.sub.work_ea_a.items.len - ea_start);
    try self.sub.frames.append(gpa, .{
        .nodes_start = n_start,
        .nodes_len = n_len,
        .ea_a_start = ea_start,
        .ea_a_len = ea_len,
    });
}

pub fn refine_streett(self: *Search, outer_members: []const u32, pem: Pem) Error!?Counterexample {
    var witness: ?Counterexample = null;
    _ = try refine(self, outer_members, pem, &witness);
    return witness;
}

/// Boolean visitors pass no output and leave lasso construction to serial replay.
pub fn refine(
    self: *Search,
    outer_members: []const u32,
    pem: Pem,
    out: ?*?Counterexample,
) Error!bool {
    assert(outer_members.len > 0);
    assert(pem.streett.len > 0);
    assert(self.active_ea_a.len == 0);
    const gpa = self.chk.gpa;
    self.sub.work_nodes.clearRetainingCapacity();
    self.sub.work_ea_a.clearRetainingCapacity();
    self.sub.frames.clearRetainingCapacity();
    try self.push_streett_frame(outer_members, &.{});
    if (self.sub.frames.items.len == 0) return false;
    try self.sub.ensure_init(gpa, self.prod.node_count());
    const parent_first = self.singleton_first;
    defer {
        self.singleton_first = parent_first;
        self.active_comp = self.comp;
        self.active_ea_a = &.{};
    }
    var rounds: u32 = 0;
    while (self.sub.frames.pop()) |fr| : (rounds += 1) {
        if (rounds >= steps_max) return error.StepLimitExceeded;
        self.sub.cur_ea_a.clearRetainingCapacity();
        try self.sub.cur_ea_a.appendSlice(
            gpa,
            self.sub.work_ea_a.items[fr.ea_a_start..][0..fr.ea_a_len],
        );
        self.active_comp = self.sub.comp;
        self.active_ea_a = self.sub.cur_ea_a.items;
        const nodes = self.sub.work_nodes.items[fr.nodes_start..][0..fr.nodes_len];
        try self.run_sub_tarjan(nodes);
        assert(fr.nodes_start + fr.nodes_len == self.sub.work_nodes.items.len);
        assert(fr.ea_a_start + fr.ea_a_len == self.sub.work_ea_a.items.len);
        self.sub.work_nodes.shrinkRetainingCapacity(fr.nodes_start);
        self.sub.work_ea_a.shrinkRetainingCapacity(fr.ea_a_start);
        for (self.sub.scc_ranges.items, self.sub.scc_cids.items) |sr, scid| {
            const sm = self.sub.scc_nodes.items[sr.start..][0..sr.len];
            if (!try self.has_cycle(sm, scid)) continue;
            if (!try self.fill_promises(sm)) continue;
            if (!try self.collect_pem_targets(sm, scid, pem)) continue;
            if (try self.check_streett_pairs(sm, scid, pem)) {
                if (out) |cx| cx.* = try self.counterexample(scid);
                return true;
            }
            try self.push_streett_frame(sm, self.sub.cur_ea_a.items);
        }
    }
    return false;
}

pub fn run_sub_tarjan(self: *Search, nodes: []const u32) Error!void {
    assert(nodes.len > 0);
    assert(self.sub.index.len == self.prod.node_count());
    const sub = &self.sub;
    if (sub.gen == std.math.maxInt(u32)) {
        @memset(sub.member_gen, 0);
        sub.gen = 0;
    }
    sub.gen += 1;
    const gen = sub.gen;
    for (nodes) |m| {
        sub.member_gen[m] = gen;
        sub.index[m] = invalid_id;
        sub.on_stack[m] = false;
    }
    sub.next_index = 0;
    sub.stack.clearRetainingCapacity();
    sub.call_n.clearRetainingCapacity();
    sub.call_j.clearRetainingCapacity();
    sub.scc_nodes.clearRetainingCapacity();
    sub.scc_ranges.clearRetainingCapacity();
    sub.scc_cids.clearRetainingCapacity();
    for (nodes) |root| {
        if (sub.index[root] != invalid_id) continue;
        try self.tarjan_visit(SubTarjanAdapter, root, gen);
    }
}

pub fn sub_advance(self: *Search, n: u32, gen: u32) Error!?u32 {
    const sub = &self.sub;
    const frame = sub.call_j.items.len - 1;
    assert(sub.call_n.items[frame] == n);
    const end = self.prod.adj_begin(n + 1);
    var j = sub.call_j.items[frame];
    assert(j <= end);
    while (j < end) : (j += 1) {
        const w = self.prod.adj_to_of(n, j);
        if (sub.member_gen[w] != gen) continue;
        if (!try self.edge_ok(n, j)) continue;
        if (self.active_ea_a.len > 0) {
            const s = self.prod.state_of(n);
            if (!try self.chk.eval_all(self.active_ea_a, s, self.prod.adj_edge_of(j))) continue;
        }
        if (sub.index[w] == invalid_id) {
            sub.call_j.items[frame] = j + 1;
            return w;
        }
        if (sub.on_stack[w]) sub.low[n] = @min(sub.low[n], sub.index[w]);
    }
    sub.call_j.items[frame] = end;
    return null;
}

pub fn sub_close_comp(self: *Search, n: u32) Error!void {
    const sub = &self.sub;
    assert(sub.on_stack[n]);
    var start: usize = sub.stack.items.len;
    while (start > 0) {
        start -= 1;
        if (sub.stack.items[start] == n) break;
    }
    assert(sub.stack.items[start] == n);
    if (sub.comp_count >= invalid_id - 1) {
        @memset(sub.comp, invalid_id);
        sub.comp_count = 0;
    }
    const cid = sub.comp_count;
    sub.comp_count += 1;
    const members = sub.stack.items[start..];
    for (members) |w| {
        sub.on_stack[w] = false;
        sub.comp[w] = cid;
    }
    const s_start: u32 = @intCast(sub.scc_nodes.items.len);
    try sub.scc_nodes.appendSlice(self.chk.gpa, members);
    try sub.scc_ranges.append(self.chk.gpa, .{
        .start = s_start,
        .len = @intCast(members.len),
    });
    try sub.scc_cids.append(self.chk.gpa, cid);
    sub.stack.shrinkRetainingCapacity(start);
}
