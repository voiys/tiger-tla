//! Checker serial POR expansion: canonical-order sleep sets and state-dependent stubborn sets.
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const por = @import("por.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const no_parent = fpset_mod.no_parent;

const gb_checker = @import("general_bfs_checker.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const Failure = gb_sym_util.Failure;
const PorC3Result = Checker.PorC3Result;
const Succ = Checker.Succ;

pub fn check_por_c3(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!PorC3Result {
    assert(self.por_plan.active());
    assert(self.acts.items.len > 0);
    const n = self.n;
    self.por_keys.clearRetainingCapacity();
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
        const key = self.fingerprint_succ(x) catch |err| {
            return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
        };
        const existing = if (self.exact_keys_active())
            self.find_existing_exact(t, key) catch |err| {
                return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
            }
        else
            self.fps.get(key.fp);
        if (existing != null and existing.? < level_end) return .fail_c3;
        try self.por_keys.append(self.gpa, key);
    }
    return .pass;
}

pub fn commit_por_ample(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!?Failure {
    assert(self.por_plan.active());
    assert(self.por_keys.items.len == self.acts.items.len);
    var fresh: u32 = 0;
    if (try commit_por_ample_inner(self, sid, lvl, level_end, cur, null, &fresh)) |f| return f;
    try self.record_outdegree(fresh);
    assert(self.outdeg_count == self.head);
    return null;
}

const StorePorResult = union(enum) {
    stored: u32,
    failure: Failure,
};

fn store_por_new_succ(
    self: *Checker,
    sid: u32,
    lvl: u32,
    t: []const ValueId,
    ai: i32,
    ord: u32,
    key: Checker.StateKey,
) BfsError!StorePorResult {
    assert(self.por_plan.active());
    assert(t.len == self.n);
    const id = self.store_state(t, sid, lvl + 1, ai, ord, key) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return .{
            .failure = try self.spec_eval_failure(error.EvalFailed, "", sid, t, ai),
        },
        else => |se| return .{ .failure = try self.store_failure("Disk store write failed", se) },
    };
    if (self.exact_keys_active()) {
        try self.fps.insert_new(self.gpa, key.fp, id);
        if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
            self.spill_hot_fps() catch |err| {
                return .{ .failure = try self.store_failure("Disk fingerprint store failed", err) };
            };
        }
    }
    return .{ .stored = id };
}

fn commit_por_ample_inner(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
    sleep_k_opt: ?u16,
    fresh_out: *u32,
) BfsError!?Failure {
    assert(self.por_plan.active());
    assert(self.por_keys.items.len == self.acts.items.len);
    const n = self.n;
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        const key = self.por_keys.items[k];
        self.generated += 1;
        const existing = if (self.exact_keys_active())
            self.find_existing_exact(t, key) catch |err| {
                return try self.spec_eval_failure(err, "", sid, t, ai);
            }
        else
            try self.fps.put(self.gpa, key.fp, self.count());
        var unseen = true;
        var id: u32 = no_parent;
        if (existing) |eid| {
            assert(eid >= level_end);
            unseen = false;
            id = eid;
        } else {
            switch (try store_por_new_succ(self, sid, lvl, t, ai, self.por_ords.items[k], key)) {
                .stored => |nid| id = nid,
                .failure => |f| return f,
            }
            fresh_out.* += 1;
        }
        if (sleep_k_opt) |sk| try self.por_plan.record_sleep_k(self.gpa, id, sk, unseen);
        const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
        if (try self.successor_checks(x, id, true, unseen)) |f| return f;
    }
    return null;
}

fn commit_por_sleep_batch(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
    target_sleep_k: u16,
    fresh_out: *u32,
) BfsError!?Failure {
    assert(self.por_plan.mode == .components);
    assert(target_sleep_k <= self.por_plan.ample_order.len);
    const n = self.n;
    var k: usize = 0;
    while (k < self.acts.items.len) : (k += 1) {
        const t = self.rows.items[k * n .. (k + 1) * n];
        const ai: i32 = @intCast(self.acts.items[k]);
        self.generated += 1;
        const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
        const key = self.fingerprint_succ(x) catch |err| {
            return try self.spec_eval_failure(err, "", sid, t, ai);
        };
        const existing = if (self.exact_keys_active())
            self.find_existing_exact(t, key) catch |err| {
                return try self.spec_eval_failure(err, "", sid, t, ai);
            }
        else
            try self.fps.put(self.gpa, key.fp, self.count());
        var unseen = true;
        var id: u32 = no_parent;
        if (existing) |eid| {
            unseen = false;
            id = eid;
            if (eid < level_end) {
                if (self.por_plan.sleep_k_of(eid) > target_sleep_k) {
                    self.por_plan.sleep_aborted = true;
                }
            } else {
                try self.por_plan.record_sleep_k(self.gpa, eid, target_sleep_k, false);
            }
        } else {
            switch (try store_por_new_succ(self, sid, lvl, t, ai, self.por_ords.items[k], key)) {
                .stored => |nid| id = nid,
                .failure => |f| return f,
            }
            try self.por_plan.record_sleep_k(self.gpa, id, target_sleep_k, true);
            fresh_out.* += 1;
        }
        if (try self.successor_checks(x, id, true, unseen)) |f| return f;
    }
    return null;
}

fn expand_por_components_sleep(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!?Failure {
    assert(self.por_plan.mode == .components);
    assert(self.por_plan.use_comp_sleep);
    const k0 = self.por_plan.sleep_k_of(sid);
    const order = self.por_plan.ample_order;
    var total_fresh: u32 = 0;
    var total_emitted: u64 = 0;
    var j: usize = k0;
    while (j < order.len) : (j += 1) {
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        self.por_ords.clearRetainingCapacity();
        for (self.por_plan.component_actions(order[j])) |ai| {
            self.expand_one_action(ai, cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
        }
        if (self.acts.items.len == 0) continue;
        switch (try check_por_c3(self, sid, lvl, level_end, cur)) {
            .pass => {
                self.por_ample_commits += 1;
                if (try commit_por_ample_inner(
                    self,
                    sid,
                    lvl,
                    level_end,
                    cur,
                    @intCast(j),
                    &total_fresh,
                )) |f| return f;
                self.stream_emitted = 1;
                try self.record_outdegree(total_fresh);
                assert(self.outdeg_count == self.head);
                return null;
            },
            .fail_c3 => {
                total_emitted += self.acts.items.len;
                if (try commit_por_sleep_batch(
                    self,
                    sid,
                    lvl,
                    level_end,
                    cur,
                    @intCast(j),
                    &total_fresh,
                )) |f| return f;
            },
            .failure => |f| return f,
        }
    }
    return finish_por_sleep_remainder(
        self,
        sid,
        lvl,
        level_end,
        cur,
        k0,
        &total_fresh,
        &total_emitted,
    );
}

fn finish_por_sleep_remainder(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
    k0: u16,
    total_fresh: *u32,
    total_emitted: *u64,
) BfsError!?Failure {
    assert(self.por_plan.mode == .components);
    assert(k0 <= self.por_plan.ample_order.len);
    const vis_k: u16 = @intCast(self.por_plan.ample_order.len);
    self.rows.clearRetainingCapacity();
    self.acts.clearRetainingCapacity();
    self.por_ords.clearRetainingCapacity();
    for (self.por_plan.components, 0..) |comp, ci| {
        if (comp.invisible) continue;
        for (self.por_plan.component_actions(@intCast(ci))) |ai| {
            self.expand_one_action(ai, cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
        }
    }
    if (self.acts.items.len > 0) {
        total_emitted.* += self.acts.items.len;
        if (try commit_por_sleep_batch(
            self,
            sid,
            lvl,
            level_end,
            cur,
            vis_k,
            total_fresh,
        )) |f| return f;
    }
    if (total_emitted.* == 0 and k0 > 0 and self.effective_deadlock_check()) {
        for (self.por_plan.ample_order[0..k0]) |ci| {
            self.rows.clearRetainingCapacity();
            self.acts.clearRetainingCapacity();
            self.por_ords.clearRetainingCapacity();
            for (self.por_plan.component_actions(ci)) |ai| {
                self.expand_one_action(ai, cur, true) catch |err| {
                    return try self.spec_eval_failure(err, "", sid, null, -1);
                };
            }
            if (self.acts.items.len > 0) {
                self.stream_emitted = 1;
                break;
            }
        }
    } else if (total_emitted.* > 0) {
        self.stream_emitted = 1;
    }
    try self.record_outdegree(total_fresh.*);
    assert(self.outdeg_count == self.head);
    return null;
}

fn expand_por_stubborn(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    cur: []const ValueId,
) BfsError!?Failure {
    assert(self.por_plan.mode == .stubborn);
    assert(sid < level_end);
    const probe = self.por_plan.should_probe_stubborn();
    self.por_plan.stubborn_probes += 1;
    if (!probe) return expand_por_full(self, sid, lvl, cur);
    const sctx = self.por_plan.stubborn_ctx();
    var tried: por.ActSet = .empty;
    var c3_tries: u8 = 0;
    for (self.por_plan.stubborn_seeds) |seed| {
        if (tried.has(seed)) continue;
        const sres = por.compute_stubborn_set(sctx, &self.env.pool, cur, seed) orelse continue;
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        self.por_ords.clearRetainingCapacity();
        var rem = sres.maybe_en;
        var mono_violated = false;
        while (rem.pop_first()) |ai| {
            const before = self.acts.items.len;
            self.expand_one_action(ai, cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
            if (self.acts.items.len == before and self.por_plan.action_has_mono_read[ai]) {
                if (!self.por_plan.read_writers[ai].is_subset_of(sres.t_set)) {
                    mono_violated = true;
                    break;
                }
            }
        }
        tried.union_with(sres.maybe_en);
        if (mono_violated or self.acts.items.len == 0) continue;
        switch (try check_por_c3(self, sid, lvl, level_end, cur)) {
            .pass => {
                self.por_ample_commits += 1;
                self.por_plan.stubborn_hits += 1;
                return commit_por_ample(self, sid, lvl, level_end, cur);
            },
            .fail_c3 => {
                c3_tries += 1;
                if (c3_tries >= 2) break;
            },
            .failure => |f| return f,
        }
    }
    return expand_por_full(self, sid, lvl, cur);
}

fn expand_por_full(
    self: *Checker,
    sid: u32,
    lvl: u32,
    cur: []const ValueId,
) BfsError!?Failure {
    assert(self.por_plan.active());
    assert(cur.len == self.n);
    value.truncate_list(&self.rows, 0);
    value.truncate_list(&self.acts, 0);
    value.truncate_list(&self.por_ords, 0);
    for (self.env.actions.items, 0..) |_, ai| {
        self.expand_one_action(@intCast(ai), cur, true) catch |err| {
            return try self.spec_eval_failure(err, "", sid, null, -1);
        };
    }
    return self.commit_unpacked_succs(sid, lvl, cur, true);
}

pub fn expand_por(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
    assert(self.por_plan.active());
    assert(sid < level_end);
    assert(level_end <= self.count());
    const cur = self.prepare_expand_cur(sid) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return try self.store_failure("Disk row store read failed", err),
    };
    if (self.por_plan.mode == .stubborn) {
        return expand_por_stubborn(self, sid, lvl, level_end, cur);
    }
    if (self.por_plan.use_comp_sleep and !self.por_plan.sleep_aborted and self.init_distinct == 1) {
        return expand_por_components_sleep(self, sid, lvl, level_end, cur);
    }
    for (self.por_plan.ample_order) |comp_idx| {
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        self.por_ords.clearRetainingCapacity();
        for (self.por_plan.component_actions(comp_idx)) |ai| {
            self.expand_one_action(ai, cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
        }
        if (self.acts.items.len == 0) continue;
        switch (try check_por_c3(self, sid, lvl, level_end, cur)) {
            .pass => {
                self.por_ample_commits += 1;
                return commit_por_ample(self, sid, lvl, level_end, cur);
            },
            .fail_c3 => {},
            .failure => |f| return f,
        }
    }
    return expand_por_full(self, sid, lvl, cur);
}
