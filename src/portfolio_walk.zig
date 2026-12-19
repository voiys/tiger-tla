//! Hunter 1: novelty-scored random walks with a frontier-seed ring.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const mem_util = @import("mem_util.zig");
const pc = @import("portfolio_coord.zig");
const pk = @import("portfolio_check.zig");
const pn = @import("portfolio_novelty.zig");
const pt = @import("portfolio_types.zig");
const simulate = @import("simulate.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const PortfolioOptions = pt.PortfolioOptions;
const RaceCoord = pc.RaceCoord;
const NoveltyScorer = pn.NoveltyScorer;
const HitKind = pk.HitKind;
const check_init_preds = pk.check_init_preds;
const check_step_preds = pk.check_step_preds;
const state_admissible = pk.state_admissible;
const verify_and_build_result = pk.verify_and_build_result;
const promote_row = pk.promote_row;
const promote_row_soft = pk.promote_row_soft;
const frontier_ring_cap: usize = 32;

const FrontierSeed = struct {
    rows: []ValueId,
    acts: []i32,
};

pub const WalkHunter = struct {
    gpa: Allocator,
    env: *ModelEnv,
    coord: *RaceCoord,
    opts: PortfolioOptions,
    hunter_id: u32,
    rng: simulate.Rng,
    scorer: *NoveltyScorer,
    starts: std.ArrayList(ValueId) = .empty,
    trace: std.ArrayList(ValueId) = .empty,
    trace_act: std.ArrayList(i32) = .empty,
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    seeds: [frontier_ring_cap]?FrontierSeed = @splat(null),
    seed_cursor: usize = 0,
    seed_count: usize = 0,
    generated: u64 = 0,
    traces_done: u64 = 0,

    pub fn run(
        gpa: Allocator,
        env: *ModelEnv,
        coord: *RaceCoord,
        opts: PortfolioOptions,
        hunter_id: u32,
    ) error{OutOfMemory}!void {
        assert(env.frozen);
        assert(opts.hunter_max_depth >= 1);
        if (env.var_count() == 0 or env.init_preds.items.len == 0 or env.actions.items.len == 0) {
            return;
        }
        const scorer = try NoveltyScorer.init(gpa, env.actions.items.len, hunter_id);
        var h: WalkHunter = .{
            .gpa = gpa,
            .env = env,
            .coord = coord,
            .opts = opts,
            .hunter_id = hunter_id,
            .rng = simulate.Rng.init(
                opts.seed ^ (@as(u64, hunter_id) *% 0xD6E8_FEB8_6659_FD93),
                hunter_id + 1,
            ),
            .scorer = scorer,
        };
        defer h.deinit();
        if (try h.collect_inits()) return;
        const start_cnt = h.starts.items.len / env.var_count();
        if (start_cnt == 0) return;

        while (h.traces_done < opts.hunter_max_traces and
            h.generated < opts.hunter_max_states and !coord.is_done())
        {
            if (try h.run_one_walk(start_cnt)) return;
            h.traces_done += 1;
            _ = coord.hunter_traces.fetchAdd(1, .monotonic);
        }
    }

    fn deinit(self: *WalkHunter) void {
        assert(self.env.frozen);
        assert(self.seed_count <= frontier_ring_cap);
        for (&self.seeds) |*slot| {
            if (slot.*) |fs| {
                self.gpa.free(fs.rows);
                self.gpa.free(fs.acts);
                slot.* = null;
            }
        }
        mem_util.deinit_fields(self, self.gpa);
        self.scorer.deinit(self.gpa);
    }

    fn collect_inits(self: *WalkHunter) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(n > 0);
        self.rows.clearRetainingCapacity();
        self.env.eval_init(&self.rows) catch {
            self.env.reset_scratch();
            return true;
        };
        defer self.env.reset_scratch();
        const total = self.rows.items.len / n;
        for (0..total) |k| {
            if (self.coord.is_done()) return true;
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            _ = self.coord.hunter_states.fetchAdd(1, .monotonic);
            if (try check_init_preds(self.gpa, self.env, r)) |hit| {
                return try self.publish_hit(r, -1, hit);
            }
            if (!try state_admissible(self.env, null, r)) continue;
            try promote_row_soft(self.gpa, self.env, &self.starts, r);
        }
        return false;
    }

    fn run_one_walk(self: *WalkHunter, start_cnt: usize) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(start_cnt >= 1);
        assert(n > 0);
        self.trace.clearRetainingCapacity();
        self.trace_act.clearRetainingCapacity();
        if (self.seed_count > 0 and self.rng.below(100) < 35) {
            const pick = self.rng.below(self.seed_count);
            const fs = self.seeds[pick].?;
            try self.trace.appendSlice(self.gpa, fs.rows);
            try self.trace_act.appendSlice(self.gpa, fs.acts);
        } else {
            const pick = self.rng.below(start_cnt);
            const s0 = self.starts.items[pick * n .. (pick + 1) * n];
            try self.trace.appendSlice(self.gpa, s0);
            try self.trace_act.append(self.gpa, -1);
            self.scorer.insert_seen(NoveltyScorer.row_hash(self.env, s0));
        }
        const max_d = self.opts.hunter_max_depth;
        var steps: u32 = 0;
        while (steps < max_d and self.trace_act.items.len <= max_d and
            self.generated < self.opts.hunter_max_states and !self.coord.is_done()) : (steps += 1)
        {
            const status = try self.step_once();
            self.env.reset_scratch();
            switch (status) {
                .moved => {},
                .ended => break,
                .won => return true,
            }
        }
        return false;
    }

    const WalkStep = enum { moved, ended, won };

    fn step_once(self: *WalkHunter) error{OutOfMemory}!WalkStep {
        const n = self.env.var_count();
        const tlen = self.trace_act.items.len;
        assert(tlen >= 1);
        assert(self.trace.items.len == tlen * n);
        const cur = self.trace.items[(tlen - 1) * n .. tlen * n];
        const prev_act = self.trace_act.items[tlen - 1];
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        self.env.eval_next(cur, &self.rows, &self.acts) catch return .ended;
        const dead = self.opts.check_opts.check_deadlock and self.env.check_deadlock;
        if (self.acts.items.len == 0) {
            if (dead) {
                const msg = try self.gpa.dupe(u8, "Deadlock reached.");
                const hit: HitKind = .{ .status = .deadlock, .msg = msg };
                if (try self.publish_trace_hit(hit)) return .won;
            }
            return .ended;
        }
        var best_idx: ?usize = null;
        var second_idx: ?usize = null;
        var best_score: u32 = 0;
        var second_score: u32 = 0;
        for (self.acts.items, 0..) |ai, k| {
            const nxt = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            _ = self.coord.hunter_states.fetchAdd(1, .monotonic);
            if (try check_step_preds(self.gpa, self.env, cur, nxt)) |hit| {
                if (try self.publish_hit(nxt, @intCast(ai), hit)) return .won;
                return .ended;
            }
            if (!try state_admissible(self.env, cur, nxt)) continue;
            const sc = self.scorer.score(self.env, nxt, @intCast(tlen), prev_act, ai, &self.rng);
            if (best_idx == null or sc > best_score) {
                second_idx = best_idx;
                second_score = best_score;
                best_idx = k;
                best_score = sc;
            } else if (second_idx == null or sc > second_score) {
                second_idx = k;
                second_score = sc;
            }
        }
        const chosen_k = if (second_idx != null and self.rng.below(100) < 15)
            second_idx.?
        else
            (best_idx orelse return .ended);
        const chosen_row = self.rows.items[chosen_k * n .. (chosen_k + 1) * n];
        const chosen_act = self.acts.items[chosen_k];
        self.scorer.record(self.env, chosen_row, @intCast(tlen), prev_act, chosen_act);
        promote_row(self.gpa, self.env, &self.trace, chosen_row) catch return .ended;
        try self.trace_act.append(self.gpa, @intCast(chosen_act));
        if (best_score >= 1200 and self.trace_act.items.len >= 3) {
            try self.save_frontier_seed();
        }
        return .moved;
    }

    fn save_frontier_seed(self: *WalkHunter) error{OutOfMemory}!void {
        assert(self.trace_act.items.len >= 1);
        assert(self.seed_cursor < frontier_ring_cap);
        const rows_copy = try self.gpa.dupe(ValueId, self.trace.items);
        errdefer self.gpa.free(rows_copy);
        const acts_copy = try self.gpa.dupe(i32, self.trace_act.items);
        if (self.seeds[self.seed_cursor]) |old| {
            self.gpa.free(old.rows);
            self.gpa.free(old.acts);
        }
        self.seeds[self.seed_cursor] = .{ .rows = rows_copy, .acts = acts_copy };
        self.seed_cursor = (self.seed_cursor + 1) % frontier_ring_cap;
        if (self.seed_count < frontier_ring_cap) self.seed_count += 1;
    }

    fn publish_hit(self: *WalkHunter, extra: []const ValueId, act: i32, hit: HitKind) !bool {
        assert(extra.len == self.env.var_count());
        assert(hit.status != .ok);
        const saved_len = self.trace.items.len;
        const saved_act = self.trace_act.items.len;
        defer {
            self.trace.shrinkRetainingCapacity(saved_len);
            self.trace_act.shrinkRetainingCapacity(saved_act);
        }
        promote_row(self.gpa, self.env, &self.trace, extra) catch {
            self.gpa.free(hit.msg);
            return false;
        };
        try self.trace_act.append(self.gpa, act);
        return self.publish_trace_hit(hit);
    }

    fn publish_trace_hit(self: *WalkHunter, hit: HitKind) !bool {
        assert(hit.status != .ok);
        assert(self.trace_act.items.len >= 1);
        const res_opt = try verify_and_build_result(
            self.gpa,
            self.env,
            self.trace.items,
            self.trace_act.items,
            hit,
            self.generated,
            self.opts.check_opts.diff_trace,
        );
        var res = res_opt orelse return false;
        return self.coord.try_claim_bug(self.gpa, .hunter_walk, self.hunter_id, &res);
    }
};
