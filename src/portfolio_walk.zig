//! Hunter 1: novelty-scored random walks with a frontier-seed ring on General IR VM.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const mem_util = @import("mem_util.zig");
const pc = @import("portfolio_coord.zig");
const pk = @import("portfolio_check.zig");
const pn = @import("portfolio_novelty.zig");
const pt = @import("portfolio_types.zig");
const sim_comp = @import("simulate_compiled.zig");
const simulate = @import("simulate.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const PortfolioOptions = pt.PortfolioOptions;
const RaceCoord = pc.RaceCoord;
const NoveltyScorer = pn.NoveltyScorer;
const HitKind = pk.HitKind;
const check_step_preds_vm = pk.check_step_preds_vm;
const state_admissible_vm = pk.state_admissible_vm;
const verify_and_build_result = pk.verify_and_build_result;
const promote_row = pk.promote_row;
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
    vm: general_ir.VmExec = .{},
    starts: std.ArrayList(ValueId) = .empty,
    trace: std.ArrayList(ValueId) = .empty,
    trace_act: std.ArrayList(i32) = .empty,
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    seeds: [frontier_ring_cap]?FrontierSeed = @splat(null),
    seed_cursor: usize = 0,
    seed_count: usize = 0,
    generated: u64 = 0,
    pending_states: u64 = 0,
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
        pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
        for (&self.seeds) |*slot| {
            if (slot.*) |fs| {
                self.gpa.free(fs.rows);
                self.gpa.free(fs.acts);
                slot.* = null;
            }
        }
        self.vm.deinit(self.gpa);
        mem_util.deinit_fields(self, self.gpa);
        self.scorer.deinit(self.gpa);
    }

    fn collect_inits(self: *WalkHunter) error{OutOfMemory}!bool {
        assert(self.env.frozen);
        assert(self.env.var_count() > 0);
        defer self.env.reset_scratch();
        defer pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
        var hit_row: []const ValueId = &.{};
        const hit = (try pk.collect_hunter_inits(self, &hit_row)) orelse
            return self.coord.is_done();
        return try self.publish_hit(hit_row, -1, hit);
    }

    fn run_one_walk(self: *WalkHunter, start_cnt: usize) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(start_cnt >= 1);
        assert(n > 0);
        defer pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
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
            try pk.maybe_tier_up_hunter_jit(self.gpa, self.env, &self.vm);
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

    const WalkPick = union(enum) {
        won,
        ended,
        pick: struct { k: usize, fp: u64, best_score: u32 },
    };

    fn select_walk_succ(
        self: *WalkHunter,
        cur: []const ValueId,
        tlen: u32,
        prev_act: i32,
    ) error{OutOfMemory}!WalkPick {
        const n = self.env.var_count();
        assert(cur.len == n);
        assert(self.acts.items.len > 0);
        var best_idx: ?usize = null;
        var second_idx: ?usize = null;
        var best_score: u32 = 0;
        var second_score: u32 = 0;
        var best_fp: u64 = 1;
        var second_fp: u64 = 1;
        for (self.acts.items, 0..) |ai, k| {
            const nxt = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.pending_states += 1;
            if (try check_step_preds_vm(self.gpa, &self.vm, self.env, cur, nxt, ai)) |hit| {
                if (try self.publish_hit(nxt, @intCast(ai), hit)) return .won;
                return .ended;
            }
            if (!try state_admissible_vm(&self.vm, self.env, cur, nxt)) continue;
            const hs = self.scorer.hash_and_score(self.env, nxt, tlen, prev_act, ai, &self.rng);
            if (best_idx == null or hs.score > best_score) {
                second_idx = best_idx;
                second_score = best_score;
                second_fp = best_fp;
                best_idx = k;
                best_score = hs.score;
                best_fp = hs.fp;
            } else if (second_idx == null or hs.score > second_score) {
                second_idx = k;
                second_score = hs.score;
                second_fp = hs.fp;
            }
        }
        const pick_second = second_idx != null and self.rng.below(100) < 15;
        const chosen_k = if (pick_second) second_idx.? else (best_idx orelse return .ended);
        const chosen_fp = if (pick_second) second_fp else best_fp;
        return .{ .pick = .{ .k = chosen_k, .fp = chosen_fp, .best_score = best_score } };
    }

    fn step_once(self: *WalkHunter) error{OutOfMemory}!WalkStep {
        const n = self.env.var_count();
        const tlen = self.trace_act.items.len;
        assert(tlen >= 1);
        assert(self.trace.items.len == tlen * n);
        const cur = self.trace.items[(tlen - 1) * n .. tlen * n];
        const prev_act = self.trace_act.items[tlen - 1];
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        sim_comp.expand_all_unpacked(&self.vm, self.env, cur, &self.rows, &self.acts) catch |e|
            switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    self.env.pool.err_msg.clearRetainingCapacity();
                    return .ended;
                },
            };
        const dead = self.opts.check_opts.check_deadlock and self.env.check_deadlock;
        if (self.acts.items.len == 0) {
            if (dead) {
                const msg = try self.gpa.dupe(u8, "Deadlock reached.");
                const hit: HitKind = .{ .status = .deadlock, .msg = msg };
                if (try self.publish_trace_hit(hit)) return .won;
            }
            return .ended;
        }
        const picked = switch (try self.select_walk_succ(cur, @intCast(tlen), prev_act)) {
            .won => return .won,
            .ended => return .ended,
            .pick => |p| p,
        };
        const chosen_row = self.rows.items[picked.k * n .. (picked.k + 1) * n];
        const chosen_act = self.acts.items[picked.k];
        self.scorer.record_with_fp(
            self.env,
            chosen_row,
            picked.fp,
            @intCast(tlen),
            prev_act,
            chosen_act,
        );
        promote_row(self.gpa, self.env, &self.trace, chosen_row) catch return .ended;
        try self.trace_act.append(self.gpa, @intCast(chosen_act));
        if (picked.best_score >= 1200 and self.trace_act.items.len >= 3) {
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
        pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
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
