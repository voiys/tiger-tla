//! Checker worker-state storage, edges, failures and initial states.
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const intern = @import("intern.zig");
const plan = @import("plan.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Pred = eval.Pred;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;

const gb_checker = @import("general_bfs_checker.zig");
const recovery = @import("general_bfs_recovery.zig");
const gb_ck_par_init = @import("general_bfs_ck_par_init.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const PendingSucc = gb_common.PendingSucc;
const BfsError = general_bfs.BfsError;
const PackedGraph = general_bfs.PackedGraph;
const Failure = gb_sym_util.Failure;
const GeneralWorker = gb_worker.GeneralWorker;

const rows_equal = Checker.rows_equal;
const Succ = Checker.Succ;

pub fn find_existing_exact_worker(
    self: *Checker,
    w: *GeneralWorker,
    cand: []const ValueId,
    ps: PendingSucc,
) BfsError!?u32 {
    assert(self.exact_keys_active());
    assert(cand.len == self.n);
    var it = self.fps.probe(ps.fp);
    while (it.next()) |stored_id| {
        const matched = (if (self.env.view != null)
            w.env.pool.value_eq(ps.view_val, self.view_keys.items[stored_id])
        else if (self.has_symmetry())
            rows_equal(
                &w.env.pool,
                w.staged_rows.items[ps.canon_start..][0..self.n],
                self.canon_keys.items[@as(usize, stored_id) * self.n ..][0..self.n],
            )
        else
            rows_equal(&w.env.pool, cand, self.row(stored_id))) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        if (matched) return stored_id;
    }
    return null;
}

pub fn store_state_from_worker(
    self: *Checker,
    w: *GeneralWorker,
    cand: []const ValueId,
    parent: u32,
    lvl: u32,
    ps: PendingSucc,
    bulk_base: ?u32,
) disk_store.StoreError!u32 {
    const id = self.count();
    assert(cand.len == self.n);
    assert(parent < id);
    const save_acc = self.can_delta_fp();
    if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, 1);
    if (self.perms.items.len > 0) try self.state_perm.ensureUnusedCapacity(self.gpa, 1);
    if (self.exact_keys_active()) try self.store_exact_key_from_worker(w, ps);
    if (self.frontier) |*front| {
        const eb = bulk_base.?;
        if (self.trace_log == null) {
            try self.step.ensureUnusedCapacity(self.gpa, 1);
            if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
        }
        if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
        try front.next_rows.ensureUnusedCapacity(self.gpa, cand.len);
        for (cand) |vid| {
            front.next_rows.appendAssumeCapacity(
                if (value.ValuePool.is_scratch(vid)) vid + eb else vid,
            );
        }
        if (save_acc) front.next_accs.appendAssumeCapacity(ps.acc);
    } else {
        try self.level.ensureUnusedCapacity(self.gpa, 1);
        try self.act.ensureUnusedCapacity(self.gpa, 1);
        if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
        try self.store_permanent_row_from_worker(w, cand);
        self.level.appendAssumeCapacity(lvl);
        self.act.appendAssumeCapacity(ps.ai);
        if (save_acc) self.state_accs.appendAssumeCapacity(ps.acc);
    }
    try self.append_trace_rec(parent, ps.ordinal, ps.ai);
    if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(ps.best_perm);
    self.depth = @max(self.depth, lvl);
    assert(self.count() == id + 1);
    return id;
}

pub fn store_exact_key_from_worker(
    self: *Checker,
    w: *GeneralWorker,
    ps: PendingSucc,
) BfsError!void {
    assert(self.exact_keys_active());
    if (self.env.view != null) {
        try self.view_keys.ensureUnusedCapacity(self.gpa, 1);
        const pv = self.env.pool.promote_from(
            &w.env.pool,
            ps.view_val,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        self.view_keys.appendAssumeCapacity(pv);
        return;
    }
    if (self.has_symmetry()) {
        const canon = w.staged_rows.items[ps.canon_start..][0..self.n];
        try self.canon_keys.ensureUnusedCapacity(self.gpa, self.n);
        for (canon) |v| {
            const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            self.canon_keys.appendAssumeCapacity(pv);
        }
    }
}

pub fn store_permanent_row_from_worker(
    self: *Checker,
    w: *GeneralWorker,
    cand: []const ValueId,
) BfsError!void {
    assert(cand.len == self.n);
    const before = self.states.items.len;
    errdefer self.states.shrinkRetainingCapacity(before);
    try self.states.ensureUnusedCapacity(self.gpa, cand.len);
    for (cand) |v| {
        const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        self.states.appendAssumeCapacity(pv);
    }
}

pub fn append_edge_meta(self: *Checker, from: u32, to: u32, ai: i32) BfsError!bool {
    assert(from < self.count());
    assert(to < self.count());
    if (self.opts.capture_graph_max > 0 and self.opts.dump_path == null and
        self.env.live_props.items.len == 0 and self.count() > self.opts.capture_graph_max)
    {
        if (self.edge_to.items.len > 0) {
            self.edge_to.clearAndFree(self.gpa);
            self.edge_act.clearAndFree(self.gpa);
            self.edge_deg.clearAndFree(self.gpa);
            self.edge_raw_rows.clearAndFree(self.gpa);
        }
        return false;
    }
    if (from != self.last_edge_from) {
        assert(self.last_edge_from == no_parent or from > self.last_edge_from);
        self.last_edge_from = from;
        self.last_edge_start = self.edge_to.items.len;
    }
    if (!self.has_symmetry() and !self.opts.wants_exact_graph()) {
        const existing = self.edge_to.items[self.last_edge_start..];
        if (existing.len <= 64) {
            for (existing) |prev_to| {
                if (prev_to == to) return false;
            }
        }
    }
    if (from >= self.edge_deg.items.len) {
        try self.edge_deg.appendNTimes(self.gpa, 0, from + 1 - self.edge_deg.items.len);
    }
    try self.edge_to.append(self.gpa, to);
    try self.edge_act.append(self.gpa, ai);
    self.edge_deg.items[from] += 1;
    return true;
}

pub fn add_edge_from_worker(
    self: *Checker,
    from: u32,
    to: u32,
    ai: i32,
    w: *GeneralWorker,
    row_start: u32,
) BfsError!void {
    assert(from < self.count());
    assert(to < self.count());
    if (!try self.append_edge_meta(from, to, ai)) return;
    if (self.has_symmetry()) {
        const raw_t = w.staged_rows.items[row_start..][0..self.n];
        for (raw_t) |v| {
            const kept = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            try self.edge_raw_rows.append(self.gpa, kept);
        }
    }
}

pub fn maybe_periodic_live(self: *Checker) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.live_interval_ms >= plan.GeneralThresholds.live_interval_ms);
    const h = self.hooks orelse return null;
    const cb = h.periodic_live_fn orelse return null;
    const hit_distinct = self.count() >= self.next_live_check;
    const hit_gen = self.count() >= 1024 and self.generated >= self.next_live_gen;
    if (!hit_distinct and !hit_gen) return null;
    const gate_time = h.on_step_fn == null and !(comptime disk_store.is_wasm) and
        self.env.ctx.io != null;
    if (gate_time) {
        const now = self.now_ms();
        if (now >= self.last_live_ms and now - self.last_live_ms < self.live_interval_ms) {
            return null;
        }
    }
    if (hit_distinct) {
        self.next_live_check = @max(self.next_live_check * 4, @as(u64, self.count()) * 2);
    }
    if (hit_gen) {
        self.next_live_gen = @max(self.next_live_gen * 4, self.generated * 2);
    }
    var graph = types.CsrGraph.init_empty();
    defer graph.deinit(self.gpa);
    try self.build_graph(&graph);
    var res: types.CheckResult = .{
        .status = .ok,
        .generated = self.generated,
        .distinct = self.count(),
        .queue = self.count() - @min(self.head, self.count()),
        .completed_expands = self.outdeg_count,
        .depth = self.depth,
        .init_generated = self.init_generated,
        .init_distinct = self.init_distinct,
        .outdegree = self.outdegree(),
    };
    errdefer res.deinit(self.gpa);
    const tripped = if (self.packed_active or self.disk_rows != null) blk: {
        const pcb = h.periodic_live_packed_fn orelse break :blk false;
        const pg: PackedGraph = if (self.packed_active) .{
            .schema = self.packed_schema,
            .leaves = self.packed_leaves,
            .store = self.packed_all,
        } else .{
            .disk_rows = self.disk_rows,
            .disk_gpa = self.gpa,
        };
        break :blk try pcb(h.ctx, &graph, &pg, &res);
    } else try cb(h.ctx, &graph, self.states.items, &res);
    if (tripped) {
        return .{ .status = res.status, .periodic_result = res };
    }
    res.deinit(self.gpa);
    if (gate_time) {
        self.last_live_ms = self.now_ms();
        self.live_interval_ms = @min(
            self.live_interval_ms * 2,
            plan.GeneralThresholds.live_interval_max_ms,
        );
    }
    return null;
}

pub fn maybe_level_commit_hook(self: *Checker, lvl: u32, level_end: u32) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.head == level_end);
    const h = &(self.hooks orelse return null);
    const cb = h.on_level_commit_fn orelse return null;
    assert(self.record);
    assert(self.frontier == null);
    assert(self.hook_lvl_start <= level_end);
    assert(self.hook_lvl_edge_start <= self.edge_to.items.len);
    const has_pg = self.packed_active or self.disk_rows != null;
    const pg: PackedGraph = if (self.packed_active) .{
        .schema = self.packed_schema,
        .leaves = self.packed_leaves,
        .store = self.packed_all,
    } else if (self.disk_rows != null) .{
        .disk_rows = self.disk_rows,
        .disk_gpa = self.gpa,
    } else .empty;
    const view: general_bfs.LevelView = .{
        .lvl = lvl,
        .lvl_start = self.hook_lvl_start,
        .lvl_end = level_end,
        .state_count = self.count(),
        .edge_count = self.edge_to.items.len,
        .edge_deg = self.edge_deg.items,
        .edge_to = self.edge_to.items,
        .edge_act = self.edge_act.items,
        .lvl_edge_start = self.hook_lvl_edge_start,
        .all_rows = if (has_pg) &.{} else self.states.items,
        .packed_graph = if (has_pg) &pg else null,
        .n = self.n,
    };
    self.hook_lvl_start = level_end;
    self.hook_lvl_edge_start = self.edge_to.items.len;
    switch (try cb(h.ctx, view)) {
        .ok => return null,
        .fallback => {
            h.on_level_commit_fn = null;
            return null;
        },
        .hit => |hit| {
            if (!self.opts.continue_on_error) {
                return try self.temporal_hit_failure(hit, &.{}, -1, false);
            }
            hit.deinit(self.gpa);
            return null;
        },
    }
}

pub fn finish_ok(self: *Checker) BfsError!Failure {
    assert(self.metadata_valid());
    assert(self.env.possible.items.len == self.possible_hits.items.len);
    if (self.env.possible.items.len > 0) try self.publish_possible();
    if (self.env.live_props.items.len == 0) {
        if (try self.check_postconditions()) |f| return f;
    }
    for (self.env.possible.items, self.possible_hits.items) |p, hits| {
        if (hits > 0) continue;
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "The _POSSIBLE predicate {s} was never satisfied.",
            .{self.env.name_text(p.name)},
        );
        return .{ .status = .assumption, .message = msg };
    }
    return .{ .status = .ok };
}

pub fn publish_possible(self: *Checker) BfsError!void {
    assert(self.env.possible.items.len == self.possible_hits.items.len);
    assert(self.env.possible.items.len > 0);
    const env = self.env;
    const p = &env.pool;
    var names: std.ArrayList(intern.StrId) = .empty;
    defer names.deinit(self.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(self.gpa);
    for (env.possible.items, self.possible_hits.items) |pred, hits| {
        try names.append(self.gpa, pred.name);
        const iv = p.mk_int(@intCast(@min(hits, std.math.maxInt(i64)))) catch {
            return error.OutOfMemory;
        };
        try vals.append(self.gpa, iv);
    }
    const rec = p.mk_record(names.items, vals.items) catch return error.OutOfMemory;
    const kept = p.promote(rec) catch return error.OutOfMemory;
    const key = p.mk_str_text("s:_possible") catch return error.OutOfMemory;
    const kept_key = p.promote(key) catch return error.OutOfMemory;
    const ctx = &env.ctx;
    for (ctx.reg_keys.items, 0..) |rk, i| {
        if (rk == kept_key) {
            ctx.reg_vals.items[i] = kept;
            return;
        }
    }
    try ctx.reg_keys.append(ctx.gpa, kept_key);
    try ctx.reg_vals.append(ctx.gpa, kept);
}

pub fn check_postconditions(self: *Checker) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.env.postconditions.items.len < std.math.maxInt(u32));
    const r = try simulate.check_postconditions(self.gpa, self.env) orelse return null;
    return .{ .status = r.status, .message = r.message };
}

pub fn check_possible(
    self: *Checker,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    sid: u32,
    ai: i32,
) BfsError!?Failure {
    assert(self.env.possible.items.len == self.possible_hits.items.len);
    const env = self.env;
    if (env.possible.items.len == 0) return null;
    for (env.possible.items, env.possible_is_action.items, 0..) |p, is_act, i| {
        if (is_act and nxt == null) continue;
        const ok = if (is_act)
            env.eval_pred(p, cur, nxt)
        else
            env.eval_pred(p, nxt orelse cur, null);
        const hit = ok catch |err| {
            const target = nxt orelse cur;
            return try self.spec_eval_failure(err, "", sid, target, ai);
        };
        if (hit) self.possible_hits.items[i] += 1;
    }
    return null;
}

pub fn assumptions(self: *Checker) BfsError!?Failure {
    assert(self.metadata_valid());
    const r = self.env.check_assumptions() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => unreachable,
    };
    const fa = r orelse return null;
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(self.gpa);
    try self.location_text(fa.node, &at);
    if (fa.errored) {
        const prefix = try std.fmt.allocPrint(
            self.gpa,
            "Evaluating assumption {s} failed.\n",
            .{at.items},
        );
        defer self.gpa.free(prefix);
        var f = try self.eval_failure(error.EvalFailed, prefix, no_parent, null, -1);
        if (f.status == .runtime_error) f.status = .assumption;
        return f;
    }
    assert(!fa.errored);
    const msg = try std.fmt.allocPrint(self.gpa, "Assumption {s} is false.", .{at.items});
    return .{ .status = .assumption, .message = msg };
}

pub fn spec_eval_failure(
    self: *Checker,
    err: value.Error,
    prefix: []const u8,
    trace_to: u32,
    extra: ?[]const ValueId,
    extra_act: i32,
) BfsError!Failure {
    assert(prefix.len <= std.math.maxInt(u32));
    assert(self.env.frozen);
    var f = try self.eval_failure(err, prefix, trace_to, extra, extra_act);
    if (trace_to == no_parent) {
        f.fault.phase = .init_enum;
        if (self.env.pool.fault_wrapper == .format) {
            f.fault.recovery = .format;
            f.extra_row = null;
        }
    } else if (extra == null) {
        f.fault.phase = .next_eval;
        if (self.env.pool.fault_wrapper == .fingerprint) f.fault.recovery = .fingerprint;
    }
    if (f.status == .runtime_error) {
        const txt = self.env.error_text();
        const keep_255 = std.mem.startsWith(u8, txt, "Stack overflow") or
            std.mem.startsWith(u8, txt, "Attempted to compare the differently-typed model ") or
            std.mem.startsWith(u8, txt, "current state is not a legal state");
        if (!keep_255) {
            f.eval_code = types.eval_code_spec;
        }
    }
    return f;
}

/// A failure for an evaluation error (TLC's Assert reports as an assertion failure).
pub fn eval_failure(
    self: *Checker,
    err: value.Error,
    prefix: []const u8,
    trace_to: u32,
    extra: ?[]const ValueId,
    extra_act: i32,
) BfsError!Failure {
    assert(prefix.len <= std.math.maxInt(u32));
    if (err == error.OutOfMemory) return error.OutOfMemory;
    const env = self.env;
    var msg: std.ArrayList(u8) = .empty;
    errdefer msg.deinit(self.gpa);
    try msg.appendSlice(self.gpa, prefix);
    try msg.appendSlice(self.gpa, env.error_text());
    if (env.err_node != intern.invalid_id) {
        try msg.appendSlice(self.gpa, "\n(evaluating the expression at ");
        try self.location_text(env.err_node, &msg);
        try msg.append(self.gpa, ')');
    }
    const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .runtime_error;
    assert(msg.items.len >= prefix.len);
    return .{
        .status = status,
        .fault = .{ .origin = env.pool.fault_origin, .operator = env.pool.fault_operator },
        .message = try msg.toOwnedSlice(self.gpa),
        .trace_to = trace_to,
        .extra_row = extra,
        .extra_act = extra_act,
    };
}

/// TLC's EC 2111 for an invariant whose evaluation failed on state `at.t`: exit 76, or 75
/// (with the nested expressions) when the state is outside the model.
pub fn invariant_failure(
    self: *Checker,
    err: value.Error,
    p: Pred,
    at: Succ,
    in_model: bool,
) BfsError!Failure {
    assert(p.node != invalid);
    assert(at.t.len == self.n);
    if (err == error.OutOfMemory) return error.OutOfMemory;
    const prefix = try std.fmt.allocPrint(
        self.gpa,
        "Evaluating invariant {s} failed.\n",
        .{self.env.name_text(p.name)},
    );
    defer self.gpa.free(prefix);
    var f = try self.eval_failure(err, prefix, at.sid, at.t, at.ai);
    if (f.status != .runtime_error) return f;
    f.eval_code = types.eval_code_invariant;
    f.fault.phase = if (at.sid == no_parent) .init_inv else .succ_inv;
    const err_txt = self.env.error_text();
    const is_cmp_or_eq = std.mem.startsWith(u8, err_txt, "Attempted to compare ") or
        std.mem.startsWith(u8, err_txt, "Attempted to check equality of ");
    const is_override = std.mem.startsWith(
        u8,
        err_txt,
        "Attempted to apply the operator overridden ",
    );
    f.eval_nested = !in_model or (at.sid == no_parent and !is_override) or is_cmp_or_eq;
    // A successor in the model was stored but is not on the queue yet.
    if (f.fault.phase == .succ_inv and !f.eval_nested) {
        errdefer if (f.message) |msg| self.gpa.free(msg);
        f.fault.recovery = try recovery.invariant(self, at);
    }
    f.queue_adjust = @intFromBool(in_model and at.ai >= 0);
    return f;
}

pub fn initial(self: *Checker) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.head == 0);
    const env = self.env;
    if (self.seed_rows) |sr| {
        assert(sr.len % @max(self.n, 1) == 0);
        const total = if (self.n == 0) 0 else sr.len / self.n;
        if (gb_ck_par_init.can_parallel_init(self, total)) {
            self.rows.clearRetainingCapacity();
            try self.rows.appendSlice(env.gpa, sr);
            return gb_ck_par_init.parallel_initial(self, total);
        }
        for (0..total) |k| {
            if (try accept_initial(self, sr[k * self.n ..][0..self.n])) |f| return f;
        }
    } else if (env.init_preds.items.len != 0) {
        try self.rows.resize(env.gpa, self.n);
        env.start_init() catch |err| return try init_failure(self, err);
        // Keep the row in checker storage for failure.extra_row even after abort.
        defer if (env.drivers.items.len != 0) env.abort();
        while (env.next_init(self.rows.items) catch |err| return try init_failure(self, err)) {
            if (self.n == 0) continue;
            if (try accept_initial(self, self.rows.items)) |f| return f;
            if (env.ctx.stop_requested) break;
            // A choice point can recycle scratch IDs on the next step.
            if (self.has_symmetry()) self.perm_memo.clear();
        }
    }
    if (env.view != null and env.lazy_fns.items.len > env.lazy_frozen) {
        env.end_persistent() catch |err| return try init_failure(self, err);
    }
    self.perm_memo.clear();
    self.env.reset_scratch();
    return null;
}

pub fn init_failure(self: *Checker, err: value.Error) BfsError!Failure {
    assert(self.head == 0);
    assert(self.env.frozen);
    var f = try self.spec_eval_failure(err, "", no_parent, null, -1);
    if (f.status == .runtime_error and
        std.mem.startsWith(u8, self.env.error_text(), "Stack overflow"))
    {
        f.eval_code = types.eval_code_spec;
    }
    return f;
}

fn accept_initial(self: *Checker, row: []const ValueId) BfsError!?Failure {
    assert(row.len == self.n);
    assert(self.head == 0);
    self.generated += 1;
    self.init_generated += 1;
    self.depth = 1;
    self.sync_stats(1);
    return self.initial_one(row);
}

pub fn maybe_compile_init_jit(self: *Checker) BfsError!void {
    assert(self.metadata_valid());
    assert(self.head == 0);
    if (comptime !@import("build_options").enable_jit) return;
    if (self.live_obs != null or self.env.compiled.jit_tried) return;
    if (self.vm.interp_steps < plan.GeneralThresholds.init_jit_step_thresh) return;
    try self.env.compiled.ensure_jit(self.env.gpa, &self.env.pool);
}

pub fn initial_one(self: *Checker, r: []const ValueId) BfsError!?Failure {
    assert(r.len <= std.math.maxInt(u32));
    assert(self.metadata_valid());
    try maybe_compile_init_jit(self);
    const env = self.env;
    var unseen = true;
    var id: u32 = no_parent;
    var in_model = self.all_hold_compiled(
        env.constraints.items,
        env.compiled.constraints,
        r,
        null,
        null,
    ) catch |err| return try self.spec_eval_failure(err, "", no_parent, r, -1);
    if (in_model and env.loaded_trace_len > 0) {
        in_model = env.loaded_trace_matches(1, r) catch |err| {
            return try self.spec_eval_failure(err, "", no_parent, r, -1);
        };
    }
    if (in_model) {
        const key = self.fingerprint_full(r, 0) catch |err| {
            return try self.spec_eval_failure(err, "", no_parent, r, -1);
        };
        const existing = if (self.exact_keys_active())
            self.find_existing_exact(r, key) catch |err| {
                return try self.spec_eval_failure(err, "", no_parent, r, -1);
            }
        else
            self.put_fp(key.fp, self.count(), true) catch |err| {
                return try self.store_failure("Disk fingerprint store failed", err);
            };
        if (existing) |eid| {
            unseen = false;
            id = eid;
        } else {
            id = self.store_state(r, no_parent, 1, -1, 0, key) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return try self.spec_eval_failure(
                    error.EvalFailed,
                    "",
                    no_parent,
                    r,
                    -1,
                ),
                else => |se| return try self.store_failure("Disk store write failed", se),
            };
            if (self.exact_keys_active()) {
                try self.fps.insert_new(self.gpa, key.fp, id);
                if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
                    self.spill_hot_fps() catch |err| {
                        return try self.store_failure("Disk fingerprint store failed", err);
                    };
                }
            }
            if (self.record) try self.inits.append(self.gpa, id);
        }
        if (try self.check_possible(r, null, no_parent, -1)) |f| return f;
    }
    if (!unseen) return null;
    return self.initial_checks(id, r);
}

pub fn initial_checks(self: *Checker, id: u32, r: []const ValueId) BfsError!?Failure {
    assert(r.len == self.n);
    assert(self.metadata_valid());
    const env = self.env;
    self.sync_stats(1);
    if (id != no_parent) {
        if (self.hooks) |h| {
            if (h.on_init_fn) |cb| {
                if (try cb(h.ctx, id, r, self.states.items, self.n)) |hit| {
                    return try initial_temporal_failure(self, hit, id, r);
                }
            }
        }
    }
    var which: usize = 0;
    const bad = self.first_false_compiled(
        env.invariants.items,
        env.compiled.invariants,
        r,
        null,
        &which,
        null,
        null,
    ) catch |err| {
        const p = env.invariants.items[which];
        const at: Succ = .{ .sid = no_parent, .lvl = 1, .s = r, .t = r, .ai = -1 };
        return try self.invariant_failure(err, p, at, true);
    };
    if (bad and !self.opts.continue_on_error) {
        var f = try self.violation(.invariant, env.invariants.items[which], id, r, -1, 0);
        f.initial_violation = true;
        f.violated_inv_idx = @intCast(which);
        return f;
    }
    const bad_p = self.first_false(env.implied_inits.items, r, null, &which) catch |err| {
        return try self.spec_eval_failure(
            err,
            "Evaluating a property failed.\n",
            no_parent,
            r,
            -1,
        );
    };
    if (bad_p and !self.opts.continue_on_error) {
        var f = try self.violation(.property, env.implied_inits.items[which], id, r, -1, 0);
        f.initial_violation = true;
        return f;
    }
    return null;
}

pub fn initial_temporal_failure(
    self: *Checker,
    hit: general_bfs.TemporalHit,
    id: u32,
    r: []const ValueId,
) BfsError!Failure {
    assert(id != no_parent);
    assert(r.len == self.n);
    if (hit == .violated) return self.temporal_hit_failure(hit, r, -1, true);
    errdefer hit.deinit(self.gpa);
    var failure = try self.temporal_hit_failure(hit, &.{}, -1, true);
    try recovery.initial(self, &failure);
    return failure;
}
