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

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const OomError = pipe_base.OomError;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const SafetyAtomCtx = pipe_live_report.SafetyAtomCtx;
const use_online_safety_mon = pipe_live_report.use_online_safety_mon;
const report_safety_hit = pipe_live_report.report_safety_hit;
const check_temporal_graph = pipe_live_rows.check_temporal_graph;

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

    pub fn deinit(self: *LiveHooksCtx) void {
        assert(self.run.env.frozen);
        if (self.pending_hit) |*h| h.deinit(self.run.gpa);
        self.pending_hit = null;
        self.vm.deinit(self.run.gpa);
        assert(self.pending_hit == null);
    }

    pub fn hooks(self: *LiveHooksCtx) general_bfs.TemporalHooks {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        const check_init = self.low.safety_mon != null or self.has_init_tableau_preds();
        const use_on_step = use_online_safety_mon(self.run, self.low);
        const has_periodic = self.low.norm.branch_count() > 0 or
            (self.low.safety_mon != null and !use_on_step);
        return .{
            .ctx = self,
            .on_init_fn = if (check_init) on_init else null,
            .on_step_fn = if (use_on_step) on_step else null,
            .periodic_live_fn = if (has_periodic) periodic_live else null,
            .periodic_live_packed_fn = if (has_periodic) periodic_live_packed else null,
        };
    }

    fn convert_hit(
        self: *LiveHooksCtx,
        hit: liveness.SafetyHit,
    ) OomError!general_bfs.TemporalHit {
        assert(hit.prop_idx < self.run.env.live_props.items.len);
        const pname = try self.run.gpa.dupe(
            u8,
            self.run.env.name_text(self.run.env.live_props.items[hit.prop_idx].name),
        );
        return .{ .violated = .{
            .prop_name = pname,
            .states = hit.states,
            .actions = hit.actions,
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

    fn has_init_tableau_preds(self: *const LiveHooksCtx) bool {
        assert(self.run.env.frozen);
        assert(self.low.lw.pool == &self.low.pool);
        for (self.low.norm.groups.items) |*grp| {
            for (grp.tableau.init.items) |pi| {
                if (grp.tableau.preds_of(pi).len > 0) return true;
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
                return .{ .eval_error = try format_live_init_err(self.run.gpa, err_text.items) };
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
        for (self.low.norm.groups.items) |*grp| {
            for (grp.tableau.init.items) |pi| {
                for (grp.tableau.preds_of(pi)) |pred| {
                    const ok = liveness.eval_state_temp(
                        &self.low.pool,
                        pred,
                        state_id,
                        ev.*,
                    ) catch |e| {
                        if (e == error.OutOfMemory) return error.OutOfMemory;
                        return .{
                            .eval_error = try format_live_init_err(self.run.gpa, err_text.items),
                        };
                    };
                    if (!ok) break;
                }
            }
        }
        return null;
    }

    fn format_live_init_err(gpa: Allocator, text: []const u8) OomError![]u8 {
        assert(text.len < std.math.maxInt(u32));
        if (std.mem.indexOf(u8, text, "is either undefined or not an operator.") != null) {
            const dup = try gpa.dupe(u8, text);
            assert(dup.len == text.len);
            return dup;
        }
        const msg = try std.fmt.allocPrint(
            gpa,
            "Evaluating a temporal property failed:\n{s}",
            .{text},
        );
        assert(msg.len >= text.len);
        return msg;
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
            const msg = try std.fmt.allocPrint(
                self.run.gpa,
                "Evaluating a temporal property failed:\n{s}",
                .{err_text.items},
            );
            return .{ .eval_error = msg };
        };
        if (hit) |h| self.record_hit(h, dst_id);
        return null;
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
        if (self.pending_state < result.completed_expands) {
            if (self.pending_hit) |hit| {
                self.pending_hit = null;
                self.pending_state = invalid;
                try report_safety_hit(
                    self.run,
                    all_rows,
                    null,
                    self.run.env.var_count(),
                    hit,
                    result,
                );
                return result.status != .ok;
            }
        }
        try check_temporal_graph(self.run, self.low, graph, all_rows, null, result);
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
        if (self.pending_state < result.completed_expands) {
            if (self.pending_hit) |hit| {
                self.pending_hit = null;
                self.pending_state = invalid;
                try report_safety_hit(
                    self.run,
                    &.{},
                    packed_graph,
                    self.run.env.var_count(),
                    hit,
                    result,
                );
                return result.status != .ok;
            }
        }
        try check_temporal_graph(self.run, self.low, graph, &.{}, packed_graph, result);
        return result.status != .ok;
    }
};
