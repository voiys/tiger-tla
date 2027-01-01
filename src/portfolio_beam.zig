//! Hunter 2: bounded diversity beam search guided by novelty scorer on General IR VM.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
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
const invalid = intern.invalid_id;
const PortfolioOptions = pt.PortfolioOptions;
const RaceCoord = pc.RaceCoord;
const NoveltyScorer = pn.NoveltyScorer;
const HitKind = pk.HitKind;
const check_step_preds_vm = pk.check_step_preds_vm;
const state_admissible_vm = pk.state_admissible_vm;
const verify_and_build_result = pk.verify_and_build_result;
const promote_row = pk.promote_row;
const promote_row_soft = pk.promote_row_soft;
const beam_width: usize = 16;
const beam_slab_cap: usize = 4096;
const beam_scratch_cap: usize = 131_072;

comptime {
    assert(beam_width >= 4);
    assert(beam_width <= 64);
}

const BeamNode = struct {
    row_off: u32,
    parent: u32,
    act: i32,
    depth: u32,
    score: u32,
};

const BeamCand = struct {
    parent_node: u32,
    row_start: u32,
    act: u32,
    fp: u64,
    score: u32,
};

pub const BeamHunter = struct {
    gpa: Allocator,
    env: *ModelEnv,
    coord: *RaceCoord,
    opts: PortfolioOptions,
    hunter_id: u32,
    rng: simulate.Rng,
    scorer: *NoveltyScorer,
    vm: general_ir.VmExec = .{},
    starts: std.ArrayList(ValueId) = .empty,
    slab_rows: std.ArrayList(ValueId) = .empty,
    slab_nodes: std.ArrayList(BeamNode) = .empty,
    frontier: std.ArrayList(u32) = .empty,
    next_frontier: std.ArrayList(u32) = .empty,
    cand_rows: std.ArrayList(ValueId) = .empty,
    cands: std.ArrayList(BeamCand) = .empty,
    cand_fps: std.AutoHashMapUnmanaged(u64, void) = .empty,
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    generated: u64 = 0,
    pending_states: u64 = 0,
    rounds_done: u64 = 0,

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
        const scorer = try NoveltyScorer.init(gpa, env.actions.items.len, hunter_id + 1);
        var h: BeamHunter = .{
            .gpa = gpa,
            .env = env,
            .coord = coord,
            .opts = opts,
            .hunter_id = hunter_id,
            .rng = simulate.Rng.init(
                opts.seed ^ (@as(u64, hunter_id + 7) *% 0x94D0_49BB_1331_11EB),
                hunter_id + 3,
            ),
            .scorer = scorer,
        };
        defer h.deinit();
        if (try h.collect_inits()) return;
        const start_cnt = h.starts.items.len / env.var_count();
        if (start_cnt == 0) return;

        while (h.rounds_done < opts.hunter_max_traces and
            h.generated < opts.hunter_max_states and !coord.is_done())
        {
            h.scorer.apply_profile(@intCast(h.rounds_done + hunter_id));
            if (try h.run_one_beam(start_cnt)) return;
            h.rounds_done += 1;
            _ = coord.hunter_traces.fetchAdd(1, .monotonic);
        }
    }

    fn deinit(self: *BeamHunter) void {
        assert(self.env.frozen);
        assert(self.scorer.action_visits.len >= 1);
        pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
        self.vm.deinit(self.gpa);
        mem_util.deinit_fields(self, self.gpa);
        self.scorer.deinit(self.gpa);
    }

    fn collect_inits(self: *BeamHunter) error{OutOfMemory}!bool {
        assert(self.env.frozen);
        assert(self.env.var_count() > 0);
        defer pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
        defer self.env.reset_scratch();
        var hit_row: []const ValueId = &.{};
        if (try pk.collect_hunter_inits(self, &hit_row)) |hit| {
            return try self.publish_init_hit(hit_row, hit);
        }
        return self.coord.is_done();
    }

    fn run_one_beam(self: *BeamHunter, start_cnt: usize) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(start_cnt >= 1);
        assert(n > 0);
        self.slab_rows.clearRetainingCapacity();
        self.slab_nodes.clearRetainingCapacity();
        self.frontier.clearRetainingCapacity();
        const seeds = @min(start_cnt, beam_width);
        for (0..seeds) |i| {
            const pick = if (start_cnt <= beam_width) i else self.rng.below(start_cnt);
            const off: u32 = @intCast(self.slab_rows.items.len);
            try self.slab_rows.appendSlice(self.gpa, self.starts.items[pick * n .. (pick + 1) * n]);
            const nid: u32 = @intCast(self.slab_nodes.items.len);
            try self.slab_nodes.append(self.gpa, .{
                .row_off = off,
                .parent = invalid,
                .act = -1,
                .depth = 1,
                .score = 0,
            });
            try self.frontier.append(self.gpa, nid);
        }
        var depth: u32 = 1;
        while (depth < self.opts.hunter_max_depth and self.frontier.items.len > 0 and
            self.slab_nodes.items.len < beam_slab_cap and
            self.generated < self.opts.hunter_max_states and !self.coord.is_done()) : (depth += 1)
        {
            if (try self.expand_beam_level(depth)) return true;
        }
        return false;
    }

    const ExpandStatus = enum { ok, won, abort_level };

    fn process_node_succs(
        self: *BeamHunter,
        fnid: u32,
        node: BeamNode,
        cur: []const ValueId,
        depth: u32,
    ) error{OutOfMemory}!ExpandStatus {
        const n = self.env.var_count();
        assert(cur.len == n);
        assert(fnid < self.slab_nodes.items.len);
        for (self.acts.items, 0..) |ai, k| {
            const nxt = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.pending_states += 1;
            if (try check_step_preds_vm(self.gpa, &self.vm, self.env, cur, nxt, ai)) |hit| {
                if (try self.publish_node_hit(fnid, nxt, @intCast(ai), hit)) return .won;
                return .abort_level;
            }
            if (!try state_admissible_vm(&self.vm, self.env, cur, nxt)) continue;
            const hs = self.scorer.hash_and_score(self.env, nxt, depth, node.act, ai, &self.rng);
            const gop = try self.cand_fps.getOrPut(self.gpa, hs.fp);
            if (gop.found_existing) continue;
            const rstart: u32 = @intCast(self.cand_rows.items.len);
            try self.cand_rows.appendSlice(self.gpa, nxt);
            try self.cands.append(self.gpa, .{
                .parent_node = fnid,
                .row_start = rstart,
                .act = ai,
                .fp = hs.fp,
                .score = hs.score,
            });
        }
        return .ok;
    }

    fn expand_beam_level(self: *BeamHunter, depth: u32) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(self.frontier.items.len > 0);
        assert(n > 0);
        try pk.maybe_tier_up_hunter_jit(self.gpa, self.env, &self.vm);
        self.cand_rows.clearRetainingCapacity();
        self.cands.clearRetainingCapacity();
        self.cand_fps.clearRetainingCapacity();
        defer {
            self.env.reset_scratch();
            pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
        }
        const dead = self.opts.check_opts.check_deadlock and self.env.check_deadlock;

        for (self.frontier.items) |fnid| {
            if (self.coord.is_done() or self.generated >= self.opts.hunter_max_states) return false;
            if (self.env.pool.arenas[1].entries.items.len >= beam_scratch_cap) break;
            const node = self.slab_nodes.items[fnid];
            const cur = self.slab_rows.items[node.row_off .. node.row_off + n];
            self.rows.clearRetainingCapacity();
            self.acts.clearRetainingCapacity();
            sim_comp.expand_all_unpacked(&self.vm, self.env, cur, &self.rows, &self.acts) catch |e|
                switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => {
                        self.env.pool.err_msg.clearRetainingCapacity();
                        continue;
                    },
                };
            if (self.acts.items.len == 0 and dead) {
                const msg = try self.gpa.dupe(u8, "Deadlock reached.");
                const dl_hit: HitKind = .{ .status = .deadlock, .msg = msg };
                if (try self.publish_node_hit(fnid, null, -1, dl_hit)) return true;
                self.frontier.clearRetainingCapacity();
                return false;
            }
            switch (try self.process_node_succs(fnid, node, cur, depth)) {
                .ok => {},
                .won => return true,
                .abort_level => {
                    self.frontier.clearRetainingCapacity();
                    return false;
                },
            }
        }
        try self.select_next_beam(depth);
        return false;
    }

    fn select_next_beam(self: *BeamHunter, depth: u32) error{OutOfMemory}!void {
        const n = self.env.var_count();
        assert(n > 0);
        self.next_frontier.clearRetainingCapacity();
        if (self.cands.items.len == 0) {
            self.frontier.clearRetainingCapacity();
            return;
        }
        std.mem.sort(BeamCand, self.cands.items, {}, struct {
            fn desc(_: void, a: BeamCand, b: BeamCand) bool {
                return a.score > b.score;
            }
        }.desc);
        const per_act_cap: u32 = @max(@as(u32, 2), beam_width / 3);
        var act_picked: [64]u32 = @splat(0);
        var pass: u8 = 0;
        while (pass < 2 and self.next_frontier.items.len < beam_width) : (pass += 1) {
            for (self.cands.items) |*c| {
                if (self.next_frontier.items.len >= beam_width) break;
                if (c.fp == 0) continue;
                if (pass == 0 and c.act < act_picked.len and act_picked[c.act] >= per_act_cap) {
                    continue;
                }
                const raw_row = self.cand_rows.items[c.row_start .. c.row_start + n];
                const off: u32 = @intCast(self.slab_rows.items.len);
                try promote_row_soft(self.gpa, self.env, &self.slab_rows, raw_row);
                if (self.slab_rows.items.len == off) {
                    c.fp = 0;
                    continue;
                }
                const row = self.slab_rows.items[off .. off + n];
                const nid: u32 = @intCast(self.slab_nodes.items.len);
                const p_act = self.slab_nodes.items[c.parent_node].act;
                self.scorer.record_with_fp(self.env, row, c.fp, depth, p_act, c.act);
                try self.slab_nodes.append(self.gpa, .{
                    .row_off = off,
                    .parent = c.parent_node,
                    .act = @intCast(c.act),
                    .depth = depth + 1,
                    .score = c.score,
                });
                try self.next_frontier.append(self.gpa, nid);
                if (c.act < act_picked.len) act_picked[c.act] += 1;
                c.fp = 0;
            }
        }
        self.frontier.clearRetainingCapacity();
        try self.frontier.appendSlice(self.gpa, self.next_frontier.items);
    }

    fn publish_init_hit(self: *BeamHunter, row: []const ValueId, hit: HitKind) !bool {
        assert(row.len == self.env.var_count());
        assert(hit.status != .ok);
        pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
        var t_rows: std.ArrayList(ValueId) = .empty;
        defer t_rows.deinit(self.gpa);
        promote_row(self.gpa, self.env, &t_rows, row) catch {
            self.gpa.free(hit.msg);
            return false;
        };
        const t_acts = [_]i32{-1};
        const res_opt = try verify_and_build_result(
            self.gpa,
            self.env,
            t_rows.items,
            &t_acts,
            hit,
            self.generated,
            self.opts.check_opts.diff_trace,
        );
        var res = res_opt orelse return false;
        return self.coord.try_claim_bug(self.gpa, .hunter_beam, self.hunter_id, &res);
    }

    fn publish_node_hit(
        self: *BeamHunter,
        leaf_id: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
        hit: HitKind,
    ) !bool {
        const n = self.env.var_count();
        assert(leaf_id < self.slab_nodes.items.len);
        assert(hit.status != .ok);
        pk.flush_hunter_stats(self.coord, self.generated, &self.pending_states);
        var chain: std.ArrayList(u32) = .empty;
        defer chain.deinit(self.gpa);
        var cur = leaf_id;
        var guard: u32 = 0;
        while (cur != invalid and guard < beam_slab_cap) : (guard += 1) {
            try chain.append(self.gpa, cur);
            cur = self.slab_nodes.items[cur].parent;
        }
        var t_rows: std.ArrayList(ValueId) = .empty;
        defer t_rows.deinit(self.gpa);
        var t_acts: std.ArrayList(i32) = .empty;
        defer t_acts.deinit(self.gpa);
        var i = chain.items.len;
        while (i > 0) {
            i -= 1;
            const nd = self.slab_nodes.items[chain.items[i]];
            try t_rows.appendSlice(self.gpa, self.slab_rows.items[nd.row_off .. nd.row_off + n]);
            try t_acts.append(self.gpa, nd.act);
        }
        if (extra) |ex| {
            promote_row(self.gpa, self.env, &t_rows, ex) catch {
                self.gpa.free(hit.msg);
                return false;
            };
            try t_acts.append(self.gpa, extra_act);
        }
        const res_opt = try verify_and_build_result(
            self.gpa,
            self.env,
            t_rows.items,
            t_acts.items,
            hit,
            self.generated,
            self.opts.check_opts.diff_trace,
        );
        var res = res_opt orelse return false;
        return self.coord.try_claim_bug(self.gpa, .hunter_beam, self.hunter_id, &res);
    }
};
