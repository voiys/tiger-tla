//! Initial-state loading, per-observation stepping, hidden-step BFS, and invariants.

const std = @import("std");
const assert = std.debug.assert;
const trace_engine = @import("trace_engine.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const Error = trace_types.Error;
const exit_invariant = trace_types.exit_invariant;
const exit_runtime_error = trace_types.exit_runtime_error;
const TraceResult = trace_types.TraceResult;
const StepNode = trace_types.StepNode;
const Slot = trace_types.Slot;
const make_error = trace_types.make_error;
const none_u32 = trace_types.none_u32;
const act_init = trace_types.act_init;
const act_stutter = trace_types.act_stutter;
const Engine = trace_engine.Engine;

fn is_better_slot(existing: Slot, clean: bool, hidden: u32, stutters: u32) bool {
    assert(existing.pos < none_u32);
    if (clean and !existing.clean) return true;
    if (!clean and existing.clean) return false;
    if (hidden < existing.hidden) return true;
    if (hidden > existing.hidden) return false;
    const better = stutters < existing.stutters;
    assert(hidden == existing.hidden);
    return better;
}

pub fn load_initial(self: *Engine) Error!?TraceResult {
    assert(self.frontier.items.len == 0);
    assert(self.obs.items.len > 0);
    self.succ_rows.clearRetainingCapacity();
    self.env.eval_init(&self.succ_rows) catch |err| {
        return try self.eval_error(err, self.obs.items[0].line, "Evaluating Init failed: ");
    };
    const total = if (self.n == 0) 0 else self.succ_rows.items.len / self.n;
    self.next.clearRetainingCapacity();
    self.matched.clearRetainingCapacity();
    var k: usize = 0;
    while (k < total) : (k += 1) {
        const r = self.succ_rows.items[k * self.n ..][0..self.n];
        if (try self.ingest_initial(r)) |err_res| return err_res;
    }
    std.mem.swap(std.ArrayList(u32), &self.frontier, &self.next);
    self.env.reset_scratch();
    return null;
}

pub fn ingest_initial(self: *Engine, r: []const ValueId) Error!?TraceResult {
    assert(r.len == self.n);
    assert(self.obs.items.len > 0);
    const line0 = self.obs.items[0].line;
    const key = self.find_matched_key(r) catch |err| {
        return try self.eval_error(err, line0, "Init state error: ");
    };
    if (self.matched.contains(key)) return null;
    const ok = self.in_model(null, r) catch |err| {
        return try self.eval_error(err, line0, "Init constraint error: ");
    };
    if (!ok) return null;
    if (self.next.items.len >= self.opts.state_limit) {
        return try make_error(
            self.gpa,
            .runtime_error,
            exit_runtime_error,
            line0,
            "Initial state count exceeds state_limit ({d}).",
            .{self.opts.state_limit},
        );
    }
    const inv = self.first_violated_inv(r) catch |err| {
        return try self.eval_error(err, line0, "Invariant evaluation failed: ");
    };
    const nd: StepNode = .{
        .parent = none_u32,
        .act = act_init,
        .obs_idx = none_u32,
        .hidden_total = 0,
        .stutter_total = 0,
        .is_stutter = false,
        .violated_inv = inv,
        .violated_line = if (inv != none_u32) line0 else 0,
    };
    const id = self.add_node(r, nd) catch |err| {
        return try self.eval_error(err, line0, "Init promotion error: ");
    };
    try self.matched.put(self.gpa, key, .{
        .pos = @intCast(self.next.items.len),
        .clean = inv == none_u32,
        .hidden = 0,
        .stutters = 0,
    });
    try self.next.append(self.gpa, id);
    return null;
}

pub fn step_obs(self: *Engine, oi: u32) Error!?TraceResult {
    assert(oi < self.obs.items.len);
    assert(self.frontier.items.len > 0 or oi == 0);
    const o = self.obs.items[oi];
    self.next.clearRetainingCapacity();
    self.matched.clearRetainingCapacity();
    if (oi == 0 and o.action == none_u32 and o.args == none_u32) {
        if (try self.match_initial_states(oi, self.frontier.items, false)) |err_res|
            return err_res;
    } else {
        if (try self.match_direct_step(oi)) |err_res| return err_res;
    }
    // Union of matching endpoints over hidden depths 0..max_hidden_steps (not just the
    // first depth that matches): a direct match must never hide a deeper endpoint that a
    // later observation needs, or deleting an observed field could reject a valid trace.
    // `record_matched_successor` keeps the fewest hidden steps per endpoint.
    if (self.opts.max_hidden_steps > 0) {
        if (try self.bridge_hidden_steps(oi)) |err_res| return err_res;
    }
    self.env.reset_scratch();
    if (self.next.items.len == 0) {
        return try self.build_divergence(oi);
    }
    if (try self.filter_invariants(oi)) |err_res| return err_res;
    std.mem.swap(std.ArrayList(u32), &self.frontier, &self.next);
    assert(self.frontier.items.len > 0);
    return null;
}

pub fn match_initial_states(self: *Engine, oi: u32, s: []const u32, hid: bool) Error!?TraceResult {
    assert(oi == 0);
    assert(s.len <= self.nodes.items.len);
    const err_prefix = if (hid)
        "Hidden initial match error: "
    else
        "Value matching error: ";
    const line = self.obs.items[oi].line;
    for (s) |nid| {
        const ok = self.obs_match(oi, self.row(nid)) catch |err| {
            return try self.eval_error(err, line, err_prefix);
        };
        if (!ok) continue;
        if (try self.record_direct_initial_match(nid, oi)) |err_res| return err_res;
    }
    return null;
}

const SlotAdmission = enum { skip, limit, accept };

pub fn check_slot_admission(
    self: *const Engine,
    slot_opt: ?Slot,
    clean: bool,
    hidden: u32,
    stutters: u32,
) SlotAdmission {
    assert(self.opts.state_limit >= 1);
    assert(self.next.items.len <= self.opts.state_limit);
    if (slot_opt) |existing| {
        return if (is_better_slot(existing, clean, hidden, stutters)) .accept else .skip;
    }
    if (self.next.items.len >= self.opts.state_limit) return .limit;
    return .accept;
}

pub fn store_matched_slot(
    self: *Engine,
    key: u64,
    slot_opt: ?Slot,
    nid: u32,
    clean: bool,
    hidden: u32,
    stutters: u32,
) Error!void {
    assert(nid < self.nodes.items.len);
    assert(self.matched.count() <= self.next.items.len);
    const new_slot: Slot = .{
        .pos = if (slot_opt) |ex| ex.pos else @intCast(self.next.items.len),
        .clean = clean,
        .hidden = hidden,
        .stutters = stutters,
    };
    if (slot_opt) |ex| {
        self.next.items[ex.pos] = nid;
    } else {
        try self.next.append(self.gpa, nid);
    }
    try self.matched.put(self.gpa, key, new_slot);
}

pub fn state_limit_error(self: *Engine, line: u32) Error!TraceResult {
    assert(line >= 1);
    assert(self.next.items.len >= self.opts.state_limit);
    return make_error(
        self.gpa,
        .runtime_error,
        exit_runtime_error,
        line,
        "Consistent frontier exceeds state_limit ({d}) at line {d}.",
        .{ self.opts.state_limit, line },
    );
}

pub fn eval_succs_from(
    self: *Engine,
    nid: u32,
    line: u32,
    err_prefix: []const u8,
) Error!?TraceResult {
    assert(nid < self.nodes.items.len);
    assert(line >= 1);
    self.cur.clearRetainingCapacity();
    try self.cur.appendSlice(self.gpa, self.row(nid));
    self.succ_rows.clearRetainingCapacity();
    self.succ_acts.clearRetainingCapacity();
    self.env.eval_next(self.cur.items, &self.succ_rows, &self.succ_acts) catch |err| {
        return try self.eval_error(err, line, err_prefix);
    };
    return null;
}

pub fn record_direct_initial_match(self: *Engine, nid: u32, oi: u32) Error!?TraceResult {
    assert(oi == 0);
    assert(nid < self.nodes.items.len);
    const line = self.obs.items[oi].line;
    const key = self.find_matched_key(self.row(nid)) catch |err| {
        return try self.eval_error(err, line, "Fingerprint error: ");
    };
    const nd = &self.nodes.items[nid];
    const clean = nd.violated_inv == none_u32;
    const slot_opt = self.matched.get(key);
    switch (self.check_slot_admission(slot_opt, clean, nd.hidden_total, nd.stutter_total)) {
        .skip => return null,
        .limit => return try self.state_limit_error(line),
        .accept => {},
    }
    nd.obs_idx = oi;
    try self.store_matched_slot(key, slot_opt, nid, clean, nd.hidden_total, nd.stutter_total);
    return null;
}

pub fn match_direct_step(self: *Engine, oi: u32) Error!?TraceResult {
    assert(oi < self.obs.items.len);
    assert(self.next.items.len == 0);
    const o = self.obs.items[oi];
    for (self.frontier.items) |fid| {
        if (try self.expand_match_from(fid, oi, 0)) |err_res| return err_res;
        self.env.reset_scratch();
    }
    if (oi > 0 and o.action == none_u32 and o.args == none_u32) {
        for (self.frontier.items) |fid| {
            if (try self.try_stutter_match(fid, oi)) |err_res| return err_res;
            self.env.reset_scratch();
        }
    }
    return null;
}

pub fn try_stutter_match(self: *Engine, fid: u32, oi: u32) Error!?TraceResult {
    assert(fid < self.nodes.items.len);
    assert(oi < self.obs.items.len);
    const line = self.obs.items[oi].line;
    self.cur.clearRetainingCapacity();
    try self.cur.appendSlice(self.gpa, self.row(fid));
    const ok = self.obs_match(oi, self.cur.items) catch |err| {
        return try self.eval_error(err, line, "Stutter matching error: ");
    };
    if (!ok) return null;
    return self.record_matched_successor(fid, self.cur.items, act_stutter, oi, 0, true);
}

pub fn expand_match_from(
    self: *Engine,
    fid: u32,
    oi: u32,
    hidden_added: u32,
) Error!?TraceResult {
    assert(fid < self.nodes.items.len);
    assert(oi < self.obs.items.len);
    const o = self.obs.items[oi];
    if (try self.eval_succs_from(fid, o.line, "Evaluating Next failed: ")) |res| return res;
    const s = self.cur.items;
    for (self.succ_acts.items, 0..) |ai, k| {
        const act_ok = self.action_matches_hint(ai, o) catch |err| {
            return try self.eval_error(err, o.line, "Action hint evaluation failed: ");
        };
        if (!act_ok) continue;
        const t = self.succ_rows.items[k * self.n ..][0..self.n];
        const ok = self.obs_match(oi, t) catch |err| {
            return try self.eval_error(err, o.line, "Observation match failed: ");
        };
        if (!ok) continue;
        const allowed = self.in_model(s, t) catch |err| {
            return try self.eval_error(err, o.line, "Constraint check failed: ");
        };
        if (!allowed) continue;
        const is_stut = self.same_row(s, t) catch |err| {
            return try self.eval_error(err, o.line, "State comparison failed: ");
        };
        if (try self.record_matched_successor(
            fid,
            t,
            @intCast(ai),
            oi,
            hidden_added,
            is_stut,
        )) |err_res| return err_res;
    }
    return null;
}

pub fn record_matched_successor(
    self: *Engine,
    parent: u32,
    t: []const ValueId,
    act: i32,
    oi: u32,
    hidden_added: u32,
    is_stutter: bool,
) Error!?TraceResult {
    assert(parent < self.nodes.items.len);
    assert(t.len == self.n);
    const line = self.obs.items[oi].line;
    const pnode = self.nodes.items[parent];
    const key = self.find_matched_key(t) catch |err| {
        return try self.eval_error(err, line, "Fingerprint error: ");
    };
    var inv = pnode.violated_inv;
    var inv_line = pnode.violated_line;
    if (inv == none_u32) {
        inv = self.first_violated_inv(t) catch |err| {
            return try self.eval_error(err, line, "Invariant evaluation failed: ");
        };
        if (inv != none_u32) inv_line = line;
    }
    const clean = inv == none_u32;
    const new_hidden = pnode.hidden_total + hidden_added;
    const new_stut = pnode.stutter_total + @intFromBool(is_stutter);
    const slot_opt = self.matched.get(key);
    switch (self.check_slot_admission(slot_opt, clean, new_hidden, new_stut)) {
        .skip => return null,
        .limit => return try self.state_limit_error(line),
        .accept => {},
    }
    const nd: StepNode = .{
        .parent = parent,
        .act = act,
        .obs_idx = oi,
        .hidden_total = new_hidden,
        .stutter_total = new_stut,
        .is_stutter = is_stutter,
        .violated_inv = inv,
        .violated_line = inv_line,
    };
    const id = self.add_node(t, nd) catch |err| {
        return try self.eval_error(err, line, "State promotion error: ");
    };
    try self.store_matched_slot(key, slot_opt, id, clean, new_hidden, new_stut);
    return null;
}

/// Bounded BFS over hidden steps from the frontier. Every depth up to `max_hidden_steps`
/// is matched against observation `oi`, adding endpoints to the direct matches already in
/// `next`; the search stays bounded by `hidden_state_limit` and `state_limit`.
pub fn bridge_hidden_steps(self: *Engine, oi: u32) Error!?TraceResult {
    assert(self.opts.max_hidden_steps > 0);
    assert(oi < self.obs.items.len);
    const o = self.obs.items[oi];
    self.layer_a.clearRetainingCapacity();
    self.layer_b.clearRetainingCapacity();
    self.visited.clearRetainingCapacity();
    for (self.frontier.items) |fid| {
        const clean = self.nodes.items[fid].violated_inv == none_u32;
        const k = self.find_visited_key(self.row(fid), clean) catch |err| {
            return try self.eval_error(err, o.line, "Hidden BFS fingerprint error: ");
        };
        if (!self.visited.contains(k)) {
            try self.visited.put(self.gpa, k, fid);
            try self.layer_a.append(self.gpa, fid);
        }
    }
    var hidden: u32 = 1;
    while (hidden <= self.opts.max_hidden_steps) : (hidden += 1) {
        self.layer_b.clearRetainingCapacity();
        for (self.layer_a.items) |uid| {
            if (try self.expand_hidden_layer(uid, o.line)) |err_res| return err_res;
            self.env.reset_scratch();
        }
        if (self.layer_b.items.len == 0) break;
        if (oi == 0 and o.action == none_u32 and o.args == none_u32) {
            assert(hidden >= 1);
            if (try self.match_initial_states(oi, self.layer_b.items, true)) |err_res|
                return err_res;
        } else {
            for (self.layer_b.items) |hid| {
                if (try self.expand_match_from(hid, oi, 0)) |err_res| return err_res;
                self.env.reset_scratch();
            }
        }
        std.mem.swap(std.ArrayList(u32), &self.layer_a, &self.layer_b);
    }
    return null;
}

pub fn expand_hidden_layer(self: *Engine, uid: u32, line: u32) Error!?TraceResult {
    assert(uid < self.nodes.items.len);
    assert(line >= 1);
    if (try self.eval_succs_from(uid, line, "Hidden step Next failed: ")) |res| return res;
    const s = self.cur.items;
    for (self.succ_acts.items, 0..) |ai, k| {
        const t = self.succ_rows.items[k * self.n ..][0..self.n];
        if (try self.push_hidden_state(uid, s, t, ai, line)) |err_res| return err_res;
    }
    return null;
}

pub fn push_hidden_state(
    self: *Engine,
    uid: u32,
    s: []const ValueId,
    t: []const ValueId,
    ai: u32,
    line: u32,
) Error!?TraceResult {
    assert(uid < self.nodes.items.len);
    assert(s.len == self.n);
    assert(t.len == self.n);
    const allowed = self.in_model(s, t) catch |err| {
        return try self.eval_error(err, line, "Hidden constraint check failed: ");
    };
    if (!allowed) return null;
    const pnode = self.nodes.items[uid];
    var inv = pnode.violated_inv;
    var inv_line = pnode.violated_line;
    if (inv == none_u32) {
        inv = self.first_violated_inv(t) catch |err| {
            return try self.eval_error(err, line, "Hidden invariant check failed: ");
        };
        if (inv != none_u32) inv_line = line;
    }
    const clean = inv == none_u32;
    if (!clean) {
        const ckey = self.find_visited_key(t, true) catch |err| {
            return try self.eval_error(err, line, "Hidden visited fingerprint failed: ");
        };
        if (self.visited.contains(ckey)) return null;
    }
    const vkey = self.find_visited_key(t, clean) catch |err| {
        return try self.eval_error(err, line, "Hidden visited fingerprint failed: ");
    };
    if (self.visited.contains(vkey)) return null;
    if (self.visited.count() >= self.opts.hidden_state_limit) {
        return try make_error(
            self.gpa,
            .runtime_error,
            exit_runtime_error,
            line,
            "Hidden-step BFS exceeded hidden_state_limit ({d}) at line {d}.",
            .{ self.opts.hidden_state_limit, line },
        );
    }
    const is_stut = self.same_row(s, t) catch |err| {
        return try self.eval_error(err, line, "Hidden stutter comparison failed: ");
    };
    const nd: StepNode = .{
        .parent = uid,
        .act = @intCast(ai),
        .obs_idx = none_u32,
        .hidden_total = pnode.hidden_total + 1,
        .stutter_total = pnode.stutter_total + @intFromBool(is_stut),
        .is_stutter = is_stut,
        .violated_inv = inv,
        .violated_line = inv_line,
    };
    const nid = self.add_node(t, nd) catch |err| {
        return try self.eval_error(err, line, "Hidden state promotion failed: ");
    };
    try self.visited.put(self.gpa, vkey, nid);
    try self.layer_b.append(self.gpa, nid);
    return null;
}

pub fn filter_invariants(self: *Engine, oi: u32) Error!?TraceResult {
    assert(self.next.items.len > 0);
    assert(oi < self.obs.items.len);
    if (!self.opts.check_invariants) return null;
    var write_idx: usize = 0;
    for (self.next.items) |nid| {
        if (self.nodes.items[nid].violated_inv == none_u32) {
            self.next.items[write_idx] = nid;
            write_idx += 1;
        }
    }
    if (write_idx > 0) {
        self.next.shrinkRetainingCapacity(write_idx);
        return null;
    }
    const best = self.pick_best_node(self.next.items);
    const nd = self.nodes.items[best];
    assert(nd.violated_inv < self.env.invariants.items.len);
    const inv_name = self.env.name_text(self.env.invariants.items[nd.violated_inv].name);
    var res: TraceResult = .{
        .status = .diverged,
        .exit_code = exit_invariant,
        .lines_processed = @intCast(self.obs.items.len),
        .states_matched = oi + 1,
        .hidden_steps_used = nd.hidden_total,
        .stutter_count = nd.stutter_total,
        .diverged_line = self.obs.items[oi].line,
        .violated_invariant = try self.gpa.dupe(u8, inv_name),
        .message = try std.fmt.allocPrint(
            self.gpa,
            "Invariant {s} violated at trace line {d}.",
            .{ inv_name, self.obs.items[oi].line },
        ),
        .matched_prefix = try self.format_witness_prefix(best),
    };
    errdefer res.deinit(self.gpa);
    try self.populate_coverage(best, &res);
    return res;
}
