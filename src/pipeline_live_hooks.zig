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
const report_safety_hit = pipe_live_report.report_safety_hit;
const check_temporal_graph_ext = pipe_live_rows.check_temporal_graph_ext;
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
        const use_on_step = use_online_safety_mon(self.run, self.low);
        const use_par_lvl = !use_on_step and self.par_safety != null;
        const has_periodic = self.low.norm.branch_count() > 0 or
            (self.low.safety_mon != null and !use_on_step and !use_par_lvl);
        return .{
            .ctx = self,
            .on_init_fn = if (check_init) on_init else null,
            .on_step_fn = if (use_on_step) on_step else null,
            .on_level_commit_fn = if (use_par_lvl) on_level_commit else null,
            .periodic_live_fn = if (has_periodic) periodic_live else null,
            .periodic_live_packed_fn = if (has_periodic) periodic_live_packed else null,
        };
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

    fn take_pending_hit(self: *LiveHooksCtx) OomError!?general_bfs.TemporalHit {
        assert(self.run.env.frozen);
        const hit = self.pending_hit orelse return null;
        self.pending_hit = null;
        self.pending_state = invalid;
        assert(self.pending_hit == null);
        return try self.convert_hit(hit);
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
            .n = n,
            .err_text = err_text,
            .gpa = self.run.gpa,
            .live_ir = &self.low.live_ir,
            .vm = &self.vm,
        };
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
        const actx = self.make_atom_ctx(row, all_rows, n, &err_text);
        var cache: InitAtomCache = .{ .inner = actx.safety_eval(), .last_state = state_id };
        const ev = cache.safety_eval();
        if (self.low.safety_mon) |*mon| {
            const hit = mon.on_init(state_id, ev) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const msg = try pipe_live_report.format_eval_err(self.run.gpa, err_text.items);
                return .{ .eval_error = msg };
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
                        return .{ .eval_error = msg };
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
        if (self.pending_hit != null and src_id > self.pending_state) {
            return try self.take_pending_hit();
        }
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(self.run.gpa);
        const actx = self.make_atom_ctx(dst_row, all_rows, n, &err_text);
        const ev = actx.safety_eval();
        const hit = self.low.safety_mon.?.on_step(src_id, dst_id, act, ev) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try pipe_live_report.format_eval_err(self.run.gpa, err_text.items);
            return .{ .eval_error = msg };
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
        return self.par_safety.?.on_level_commit(view);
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
        const ps = self.pending_hit_state();
        if (ps != invalid and @as(u64, ps) + 1 < result.completed_expands) {
            if (self.take_raw_pending_hit()) |hit| {
                try report_safety_hit(
                    self.run,
                    all_rows,
                    null,
                    self.run.env.var_count(),
                    hit,
                    result,
                    true,
                );
                return result.status != .ok;
            }
        }
        const skip_safety = self.par_safety != null and !self.par_safety.?.fallback;
        try check_temporal_graph_ext(
            self.run,
            self.low,
            graph,
            all_rows,
            null,
            skip_safety,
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
        const ps = self.pending_hit_state();
        if (ps != invalid and @as(u64, ps) + 1 < result.completed_expands) {
            if (self.take_raw_pending_hit()) |hit| {
                try report_safety_hit(
                    self.run,
                    &.{},
                    packed_graph,
                    self.run.env.var_count(),
                    hit,
                    result,
                    true,
                );
                return result.status != .ok;
            }
        }
        const skip_safety = self.par_safety != null and !self.par_safety.?.fallback;
        try check_temporal_graph_ext(
            self.run,
            self.low,
            graph,
            &.{},
            packed_graph,
            skip_safety,
            result,
        );
        return result.status != .ok;
    }
};
