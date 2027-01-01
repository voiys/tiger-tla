//! `LiveHooksCtx`: the general-tier BFS temporal hooks (initial-state tableau checks, the
//! online safety monitor on each step, and periodic liveness checks).
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const general_bfs = @import("general_bfs.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const liveness = @import("liveness.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_live_report = @import("pipeline_live_report.zig");
const pipe_live_rows = @import("pipeline_live_rows.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const OomError = pipe_base.OomError;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const SafetyAtomCtx = pipe_live_report.SafetyAtomCtx;
const use_online_safety_mon = pipe_live_report.use_online_safety_mon;
const check_temporal_graph_certified = pipe_live_rows.check_temporal_graph_certified;
const pipe_live_safety_par = @import("pipeline_live_safety_par.zig");
const ParSafetyMonitor = pipe_live_safety_par.ParSafetyMonitor;

const InitAtomCache = struct {
    inner: liveness.SafetyEval,
    last_state: u32,
    seen: u64 = 0,
    vals: u64 = 0,

    fn safety_eval(self: *InitAtomCache) liveness.SafetyEval {
        assert(self.inner.eval_atom_fn != eval_atom);
        assert(self.last_state < std.math.maxInt(u32));
        return .{ .ctx = self, .eval_atom_fn = eval_atom };
    }

    fn eval_atom(raw: *const anyopaque, state_id: u32, atom_id: u32) liveness.EvalError!bool {
        const self: *InitAtomCache = @ptrCast(@alignCast(@constCast(raw)));
        assert(self.last_state == state_id);
        assert(atom_id < liveness.invalid_id);
        if (atom_id < 64) {
            const bit = @as(u64, 1) << @intCast(atom_id);
            if ((self.seen & bit) != 0) return (self.vals & bit) != 0;
            const v = try self.inner.eval_atom(state_id, atom_id);
            self.seen |= bit;
            if (v) self.vals |= bit;
            return v;
        }
        return self.inner.eval_atom(state_id, atom_id);
    }
};

pub const LiveHooksCtx = struct {
    run: Run,
    low: *Lowered,
    vm: general_ir.VmExec = .{},
    pending_hit: ?liveness.SafetyHit = null,
    pending_state: u32 = invalid,
    pending_error: ?general_bfs.TemporalHit = null,
    ordered: bool = false,
    stutter_seen: bool = false,
    par_safety: ?ParSafetyMonitor = null,

    pub fn init_par_safety(self: *LiveHooksCtx) OomError!void {
        assert(self.run.env.frozen);
        assert(self.par_safety == null);
        self.par_safety = try ParSafetyMonitor.init(self.run, self.low);
    }

    pub fn safety_mon_done(self: *const LiveHooksCtx) bool {
        const ps = if (self.par_safety) |*p| p else return false;
        return ps.done and !ps.fallback;
    }

    pub fn par_safety_active(self: *const LiveHooksCtx) bool {
        const ps = if (self.par_safety) |*p| p else return false;
        return !ps.fallback;
    }

    pub fn pending_hit_state(self: *const LiveHooksCtx) u32 {
        if (self.pending_hit != null) return self.pending_state;
        if (self.par_safety) |*ps| if (ps.pending_hit != null) return ps.pending_state;
        return invalid;
    }

    pub fn take_raw_pending_hit(self: *LiveHooksCtx) ?liveness.SafetyHit {
        if (self.pending_hit) |hit| {
            self.pending_hit = null;
            self.pending_state = invalid;
            return hit;
        }
        if (self.par_safety) |*ps| return ps.take_pending_raw();
        return null;
    }

    fn clear_pending_hit(self: *LiveHooksCtx) void {
        assert(self.run.env.frozen);
        assert((self.pending_hit == null) == (self.pending_state == invalid));
        if (self.pending_error) |err| err.deinit(self.run.gpa);
        self.pending_error = null;
        self.stutter_seen = false;
        if (self.pending_hit) |*h| h.deinit(self.run.gpa);
        self.pending_hit = null;
        self.pending_state = invalid;
    }

    pub fn deinit(self: *LiveHooksCtx) void {
        assert(self.run.env.frozen);
        if (self.par_safety) |*ps| ps.deinit();
        self.par_safety = null;
        self.clear_pending_hit();
        self.vm.deinit(self.run.gpa);
        assert(self.pending_hit == null);
    }

    pub fn hooks(self: *LiveHooksCtx) general_bfs.TemporalHooks {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        const check_init = self.low.safety_mon != null or self.has_init_tableau_preds();
        const use_on_step = self.low.safety_mon != null and
            (self.par_safety == null or use_online_safety_mon(self.run, self.low));
        self.ordered = use_on_step;
        const use_par_lvl = !use_on_step and self.par_safety != null;
        const has_periodic = self.low.norm.branch_count() > 0 or
            (self.low.safety_mon != null and !use_on_step and !use_par_lvl);
        return .{
            .ctx = self,
            .replay_init_fn = if (check_init) replay_init else null,
            .on_init_fn = if (check_init) on_init else null,
            .on_init_done_fn = if (use_par_lvl) on_init_done else null,
            .on_step_fn = if (use_on_step) on_step else null,
            .on_source_done_fn = if (use_on_step or use_par_lvl) on_source_done else null,
            .on_level_commit_fn = if (use_par_lvl) on_level_commit else null,
            .periodic_live_fn = if (has_periodic) periodic_live else null,
            .periodic_live_packed_fn = if (has_periodic) periodic_live_packed else null,
        };
    }

    // The initial tableau can already have an accepting particle. Commit those
    // sources in order before enabling packed or speculative level expansion.
    fn on_init_done(h: *general_bfs.TemporalHooks) void {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(h.ctx));
        assert(self.par_safety != null);
        assert(h.on_level_commit_fn != null);
        const ps = &self.par_safety.?;
        const dst = ps.pending_state;
        const hit = ps.take_pending_raw() orelse return;
        ps.deinit();
        self.par_safety = null;
        self.defer_hit(hit, dst);
        h.* = self.hooks();
    }

    fn on_source_done(
        raw: *anyopaque,
        src_id: u32,
        level_end: u32,
        state_count: u32,
    ) OomError!?general_bfs.TemporalHit {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(src_id < level_end);
        assert(self.run.env.frozen);
        self.stutter_seen = false;
        if (self.pending_error) |err| {
            self.pending_error = null;
            self.clear_pending_hit();
            return err;
        }
        const target = self.pending_hit_state();
        if (src_id < target) return null;
        // Preserve the same-level precedence of the next parent's first ordinary
        // check for a witness reached via an edge (including a partial Next).
        if (self.pending_hit) |hit| {
            if (hit.states.len > 1 and src_id == target and src_id + 1 < level_end) return null;
            // Keep the first deadlock check on the next frontier ahead of an initial
            // conditional safety obligation. The ordinary monitor has no such guard.
            if (hit.states.len == 1 and src_id == target and src_id + 1 == level_end and
                level_end < state_count and self.run.opts.check_deadlock and
                self.run.env.check_deadlock and self.low.lw.guarded_safety.contains(hit.prop_idx))
            {
                return null;
            }
        }
        const hit = self.take_raw_pending_hit() orelse return null;
        return try self.convert_hit(hit);
    }

    fn convert_hit(
        self: *LiveHooksCtx,
        hit: liveness.SafetyHit,
    ) OomError!general_bfs.TemporalHit {
        assert(hit.prop_idx < self.run.env.live_props.items.len);
        var hm = hit;
        errdefer hm.deinit(self.run.gpa);
        const pname = try self.run.gpa.dupe(
            u8,
            self.run.env.name_text(self.run.env.live_props.items[hm.prop_idx].name),
        );
        return .{ .violated = .{
            .prop_name = pname,
            .states = hm.states,
            .actions = hm.actions,
        } };
    }

    fn defer_hit(self: *LiveHooksCtx, hit: liveness.SafetyHit, target_state: u32) void {
        assert(hit.states.len > 0);
        assert(self.pending_hit == null);
        self.pending_hit = hit;
        self.pending_state = target_state;
    }

    fn record_hit(self: *LiveHooksCtx, hit: liveness.SafetyHit, state_id: u32) void {
        assert(hit.states.len > 0);
        assert(self.run.env.frozen);
        if (self.run.opts.continue_on_error) {
            var hm = hit;
            hm.deinit(self.run.gpa);
            return;
        }
        if (self.par_safety) |*ps| {
            ps.record_pending(hit, state_id);
            return;
        }
        if (self.pending_hit == null) {
            self.defer_hit(hit, state_id);
        } else {
            var hm = hit;
            hm.deinit(self.run.gpa);
        }
    }

    fn is_immediate_init_viol_group(norm: *const liveness.Normalized, grp_idx: usize) bool {
        const grp = &norm.groups.items[grp_idx];
        if (grp.tableau.promises.items.len > 0) return false;
        for (norm.pems.items) |pem| {
            if (pem.group != grp_idx) continue;
            if (pem.ae_state.len == 0 and pem.ae_action.len == 0 and
                pem.ea.len == 0 and pem.streett.len == 0)
            {
                return true;
            }
        }
        return false;
    }

    fn has_init_tableau_preds(self: *const LiveHooksCtx) bool {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        for (self.low.norm.groups.items, 0..) |*grp, gi| {
            const imm = is_immediate_init_viol_group(&self.low.norm, gi);
            for (grp.tableau.init.items) |pi| {
                if (grp.tableau.preds_of(pi).len > 0) return true;
                if (imm and grp.tableau.particles.items[pi].next.len == 0) return true;
            }
        }
        return false;
    }

    fn make_atom_ctx(
        self: *LiveHooksCtx,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
        err_text: *std.ArrayList(u8),
    ) SafetyAtomCtx {
        assert(self.run.env.frozen);
        assert(row.len == n);
        return .{
            .env = self.run.env,
            .atoms = self.low.lw.atoms.items,
            .all_rows = all_rows,
            .extra_row = row,
            .extra_state_id = state_id,
            .n = n,
            .err_text = err_text,
            .gpa = self.run.gpa,
            .live_ir = &self.low.live_ir,
            .vm = &self.vm,
        };
    }

    fn replay_init(raw: *anyopaque, row: []const ValueId) value.Error!void {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(row.len == self.run.env.var_count());
        assert(self.low.lw.pool == &self.low.pool);
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(self.run.gpa);
        const ctx = self.make_atom_ctx(0, row, row, @intCast(row.len), &text);
        var cache: InitAtomCache = .{ .inner = ctx.safety_eval(), .last_state = 0 };
        const ev = cache.safety_eval();
        if (self.low.safety_mon) |*mon| {
            for (mon.trackers.items) |*tracker| {
                try self.probe_initial_particles(&tracker.tab, ev);
            }
        }
        for (self.low.norm.groups.items) |*group| {
            try self.probe_initial_particles(&group.tableau, ev);
        }
    }

    fn probe_initial_particles(
        self: *LiveHooksCtx,
        tab: *const liveness.Tableau,
        ev: liveness.SafetyEval,
    ) value.Error!void {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        for (tab.init.items) |pi| {
            for (tab.preds_of(pi)) |pred| {
                const holds = liveness.eval_state_temp(&self.low.pool, pred, 0, ev) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    return error.EvalFailed;
                };
                if (!holds) break;
            }
        }
    }

    fn temporal_error(self: *LiveHooksCtx, msg: []const u8) general_bfs.TemporalHit {
        assert(self.run.env.frozen);
        assert(msg.len > 0);
        return .{ .eval_error = .{
            .message = msg,
            .fault = self.run.env.pool.fault(.succ_monitor),
        } };
    }

    fn on_init(
        raw: *anyopaque,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
    ) OomError!?general_bfs.TemporalHit {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(self.run.env.frozen);
        assert(row.len == n);
        if (state_id == 0) {
            if (self.low.safety_mon) |*mon| mon.reset();
            if (self.par_safety) |*ps| ps.reset();
            self.clear_pending_hit();
        }
        if (state_id >= 512 and !self.low.live_ir.jit_tried and
            self.low.live_ir.model.code.len > 0)
        {
            try self.low.live_ir.ensure_jit(self.run.gpa, &self.run.env.pool, null);
        }
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(self.run.gpa);
        const actx = self.make_atom_ctx(state_id, row, all_rows, n, &err_text);
        var cache: InitAtomCache = .{ .inner = actx.safety_eval(), .last_state = state_id };
        const ev = cache.safety_eval();
        if (self.low.safety_mon) |*mon| {
            const hit = mon.on_init(state_id, ev) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const msg = try pipe_live_report.format_eval_err(self.run.gpa, err_text.items);
                return temporal_error(self, msg);
            };
            if (hit) |h| self.record_hit(h, state_id);
        }
        if (try self.eval_init_tableau(&ev, state_id, &err_text)) |hit| return hit;
        return null;
    }

    fn eval_init_tableau(
        self: *LiveHooksCtx,
        ev: *const liveness.SafetyEval,
        state_id: u32,
        err_text: *const std.ArrayList(u8),
    ) OomError!?general_bfs.TemporalHit {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        var viol_hit = false;
        for (self.low.norm.groups.items, 0..) |*grp, gi| {
            const imm = !self.run.opts.continue_on_error and
                is_immediate_init_viol_group(&self.low.norm, gi);
            for (grp.tableau.init.items) |pi| {
                var ok_all = true;
                for (grp.tableau.preds_of(pi)) |pred| {
                    const ok = liveness.eval_state_temp(
                        &self.low.pool,
                        pred,
                        state_id,
                        ev.*,
                    ) catch |e| {
                        if (e == error.OutOfMemory) return error.OutOfMemory;
                        const msg = try pipe_live_report.format_eval_err(
                            self.run.gpa,
                            err_text.items,
                        );
                        return temporal_error(self, msg);
                    };
                    if (!ok) {
                        ok_all = false;
                        break;
                    }
                }
                if (ok_all and imm and grp.tableau.particles.items[pi].next.len == 0) {
                    viol_hit = true;
                }
            }
        }
        if (viol_hit) {
            const states = try self.run.gpa.alloc(u32, 1);
            errdefer self.run.gpa.free(states);
            states[0] = state_id;
            const actions = try self.run.gpa.alloc(i32, 1);
            errdefer self.run.gpa.free(actions);
            actions[0] = -1;
            const p0 = self.run.env.live_props.items[0].name;
            const pname = try self.run.gpa.dupe(u8, self.run.env.name_text(p0));
            return .{ .violated = .{
                .prop_name = pname,
                .states = states,
                .actions = actions,
            } };
        }
        return null;
    }

    fn on_step(
        raw: *anyopaque,
        src_id: u32,
        dst_id: u32,
        dst_row: []const ValueId,
        act: i32,
        all_rows: []const ValueId,
        n: u32,
    ) OomError!?general_bfs.TemporalHit {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(self.run.env.frozen);
        assert(dst_row.len == n);
        if (self.pending_error != null) return null;
        if (src_id == dst_id) {
            if (self.stutter_seen) return null;
            self.stutter_seen = true;
        }
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(self.run.gpa);
        const actx = self.make_atom_ctx(dst_id, dst_row, all_rows, n, &err_text);
        const ev = actx.safety_eval();
        const hit = self.low.safety_mon.?.on_step(src_id, dst_id, act, ev) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try pipe_live_report.format_eval_err(self.run.gpa, err_text.items);
            self.pending_error = temporal_error(self, msg);
            return null;
        };
        if (hit) |h| self.record_hit(h, dst_id);
        return null;
    }

    fn on_level_commit(
        raw: *anyopaque,
        view: general_bfs.LevelView,
    ) OomError!general_bfs.LevelCommitOutcome {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(self.run.env.frozen);
        assert(self.par_safety != null);
        return self.par_safety.?.on_level_commit(view, .{
            .ctx = self,
            .on_source_done_fn = on_source_done,
        });
    }

    fn periodic_live(
        raw: *anyopaque,
        graph: *const types.CsrGraph,
        all_rows: []const ValueId,
        result: *types.CheckResult,
    ) OomError!bool {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(result.status == .ok);
        assert(self.run.env.frozen);
        const skip_safety = self.par_safety != null and !self.par_safety.?.fallback;
        try check_temporal_graph_certified(
            self.run,
            self.low,
            graph,
            all_rows,
            null,
            skip_safety,
            false,
            result,
        );
        return result.status != .ok;
    }

    fn periodic_live_packed(
        raw: *anyopaque,
        graph: *const types.CsrGraph,
        packed_graph: *const general_bfs.PackedGraph,
        result: *types.CheckResult,
    ) OomError!bool {
        const self: *LiveHooksCtx = @ptrCast(@alignCast(raw));
        assert(result.status == .ok);
        assert(packed_graph.active());
        const skip_safety = self.par_safety != null and !self.par_safety.?.fallback;
        try check_temporal_graph_certified(
            self.run,
            self.low,
            graph,
            &.{},
            packed_graph,
            skip_safety,
            false,
            result,
        );
        return result.status != .ok;
    }
};
