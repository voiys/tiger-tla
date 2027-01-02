//! Liveness atom evaluation over a stored state graph: `LiveCtx` (the CSR graph evaluator),
//! `ViewSteps` (successor rows under VIEW), and the compiled-IR atom plan helpers.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const opt = @import("pipeline_live_enabled_opt.zig");
const disk_store_rows = @import("disk_store_rows.zig");
const eval = @import("eval.zig");
const general_bfs = @import("general_bfs.zig");
const general_bfs_dispatch = @import("general_bfs_dispatch.zig");
const general_ir = @import("general_ir.zig");
const ir_mask = @import("general_ir_mask.zig");
const intern = @import("intern.zig");
const live_lower = @import("pipeline_live_lower.zig");
const liveness = @import("liveness.zig");
const packed_row = @import("packed_row.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const pipe_base = @import("pipeline_base.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const Atom = live_lower.Atom;
const record_eval_error = live_lower.record_eval_error;
const OomError = pipe_base.OomError;

const UnchFpEntry = struct {
    /// 0 = empty, 1 = cached finite fingerprint, 2 = non-hashable (fallback to exact eval)
    tag: u8 = 0,
    fp: value.Fp128 = value.Fp128.zero,
};

/// Lazy per-state 128-bit fingerprint cache for non-variable `UNCHANGED` expressions.
pub const UnchFpCache = struct {
    enabled: opt.Projection = .{},
    slots: [][]UnchFpEntry = &.{},

    pub fn deinit(self: *UnchFpCache, gpa: Allocator) void {
        assert(self.slots.len < std.math.maxInt(u32));
        self.enabled.deinit(gpa);
        for (self.slots) |sl| if (sl.len > 0) gpa.free(sl);
        if (self.slots.len > 0) gpa.free(self.slots);
        self.* = .{};
    }

    fn ensure_atom(
        self: *UnchFpCache,
        gpa: Allocator,
        n_atoms: usize,
        atom_id: u32,
        n_states: u32,
    ) OomError![]UnchFpEntry {
        assert(atom_id < n_atoms);
        assert(n_states > 0);
        if (self.slots.len == 0) {
            self.slots = try gpa.alloc([]UnchFpEntry, n_atoms);
            @memset(self.slots, &.{});
        }
        if (self.slots[atom_id].len == 0) {
            const arr = try gpa.alloc(UnchFpEntry, n_states);
            @memset(arr, .{});
            self.slots[atom_id] = arr;
        }
        return self.slots[atom_id];
    }
};

/// `liveness.GraphEvaluator` over permanent state rows and the model's evaluator.
const LivePlan = struct {
    lc: *const general_ir.LiveCompiled,
    vm: *general_ir.VmExec,
    plan: general_ir.LiveAtomPlan,
};

pub fn live_atom_plan(
    live_ir: ?*const general_ir.LiveCompiled,
    vm_opt: ?*general_ir.VmExec,
    atom_id: u32,
) ?LivePlan {
    const lc = live_ir orelse return null;
    const vm = vm_opt orelse return null;
    if (atom_id >= lc.atoms.len) return null;
    const plan = lc.atoms[atom_id];
    if (plan.entry == general_ir.invalid_pc) return null;
    assert(plan.entry < lc.model.code.len);
    assert(plan.changed_len <= plan.changed_vars.len);
    return .{ .lc = lc, .vm = vm, .plan = plan };
}

pub fn eval_live_plan_bool_packed(
    env: *eval.ModelEnv,
    lc: *const general_ir.LiveCompiled,
    vm: *general_ir.VmExec,
    pg: *const general_bfs.PackedGraph,
    entry: u32,
    src: u32,
    dst: ?u32,
    reset_after: bool,
) OomError!?bool {
    return eval_live_plan_bool_packed_raw(env, lc, vm, pg, entry, src, dst, null, reset_after);
}

pub fn eval_live_plan_bool_packed_raw(
    env: *eval.ModelEnv,
    lc: *const general_ir.LiveCompiled,
    vm: *general_ir.VmExec,
    pg: *const general_bfs.PackedGraph,
    entry: u32,
    src: u32,
    dst: ?u32,
    raw_nxt_slots: ?[]const packed_row.LeafId,
    reset_after: bool,
) OomError!?bool {
    assert(pg.active());
    assert(entry != general_ir.invalid_pc);
    var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    var t_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    var pctx: general_ir.PackedExecCtx = .{
        .schema = &pg.schema,
        .leaves = &pg.leaves,
        .cur_slots = pg.read_row(src, &s_buf),
        .nxt_slots = if (raw_nxt_slots) |rs|
            rs
        else if (dst) |d|
            pg.read_row(d, &t_buf)
        else
            null,
        .live_jit = if (lc.packed_jit.buf.code_ptr != null) &lc.packed_jit else null,
    };
    const res = vm.eval_bool_packed(&lc.model, entry, env, &pctx) catch return error.OutOfMemory;
    if (res == .ok) {
        if (reset_after) env.pool.reset_scratch();
        return res.ok;
    }
    env.pool.err_msg.clearRetainingCapacity();
    if (reset_after) env.pool.reset_scratch();
    return null;
}

pub fn exec_live_plan_row(
    vm: *general_ir.VmExec,
    lc: *const general_ir.LiveCompiled,
    plan: general_ir.LiveAtomPlan,
    env: *eval.ModelEnv,
    row: []const ValueId,
    n_vars: u32,
    nxt: ?[]const ValueId,
) OomError!?bool {
    assert(plan.entry != general_ir.invalid_pc);
    assert(row.len == n_vars);
    const vr = if (plan.is_enabled)
        vm.exec_enabled(
            &lc.model,
            plan.entry,
            env,
            row,
            n_vars,
            plan.changed_vars[0..plan.changed_len],
            plan.enabled_plain,
        )
    else
        vm.eval_bool(&lc.model, plan.entry, env, row, nxt);
    const res = vr catch return error.OutOfMemory;
    if (res == .ok) return res.ok;
    env.pool.err_msg.clearRetainingCapacity();
    return null;
}

pub fn materialize_state_or_row(
    env: *eval.ModelEnv,
    rows: []const ValueId,
    packed_graph: ?*const general_bfs.PackedGraph,
    n: u32,
    state_id: u32,
    buf: *[packed_row.max_vars]ValueId,
) eval.Error![]const ValueId {
    assert(n == env.var_count());
    assert(packed_graph != null or (@as(usize, state_id) + 1) * n <= rows.len);
    if (packed_graph) |pg| return pg.materialize_state(&env.pool, state_id, buf);
    return rows[@as(usize, state_id) * n ..][0..n];
}

const LiveInternCtx = struct {
    gpa: Allocator,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: *packed_row.WorkerLeafBuf,
};

fn intern_leaf_live_cb(
    ctx_ptr: *anyopaque,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!packed_row.LeafId {
    const ctx: *LiveInternCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(vid != value.none);
    assert(ctx.leaves.val_ids.items.len == ctx.leaves.val_fps.items.len);
    if (try ctx.leaves.lookup_frozen(pool, vid)) |lid| return lid;
    const ev = pool.get(vid);
    if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
        return error.ShapeMismatch;
    }
    const vfp = try pool.value_fp(vid);
    if (try ctx.wbuf.find_ephem(pool, vid, vfp)) |lid| return lid;
    if (ctx.wbuf.ephem_fps.items.len >= 256) return error.ShapeMismatch;
    return ctx.wbuf.append_ephem(ctx.gpa, vid, vfp);
}

pub fn eval_live_enabled_packed(
    gpa: Allocator,
    lc: *const general_ir.LiveCompiled,
    vm: *general_ir.VmExec,
    pg: *const general_bfs.PackedGraph,
    w_env: *eval.ModelEnv,
    wbuf: *packed_row.WorkerLeafBuf,
    plan: general_ir.LiveAtomPlan,
    n_vars: u32,
    s: u32,
) OomError!?bool {
    assert(plan.is_enabled);
    assert(plan.entry != general_ir.invalid_pc);
    assert(pg.active());
    var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
    const ljit = if (lc.packed_jit.buf.code_ptr != null) &lc.packed_jit else null;
    defer wbuf.clear_ephem();
    var ictx: LiveInternCtx = .{ .gpa = gpa, .leaves = &pg.leaves, .wbuf = wbuf };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&ictx),
        .leaves = &pg.leaves,
        .intern_fn = intern_leaf_live_cb,
    };
    var pctx: general_ir.PackedExecCtx = .{
        .schema = &pg.schema,
        .leaves = &pg.leaves,
        .wbuf = wbuf,
        .interner = interner,
        .cur_slots = pg.read_row(s, &s_buf),
        .live_jit = ljit,
    };
    const res = try vm.exec_enabled_packed(
        &lc.model,
        plan.entry,
        w_env,
        &pctx,
        n_vars,
        plan.changed_vars[0..plan.changed_len],
        plan.enabled_plain,
    );
    if (res == .ok and !pctx.shape_mismatch) return res.ok;
    w_env.pool.err_msg.clearRetainingCapacity();
    return null;
}

pub fn eval_live_plan_one(
    cache: ?*opt.Projection,
    id: u32,
    gpa: Allocator,
    lc: *const general_ir.LiveCompiled,
    vm: *general_ir.VmExec,
    pg_opt: ?*const general_bfs.PackedGraph,
    rows: []const ValueId,
    w_env: *eval.ModelEnv,
    wbuf: *packed_row.WorkerLeafBuf,
    plan: general_ir.LiveAtomPlan,
    n_vars: u32,
    src: u32,
    dst: ?u32,
) OomError!?bool {
    assert(plan.entry != general_ir.invalid_pc);
    assert(n_vars == w_env.var_count());
    var s_buf: [packed_row.max_vars]ValueId = undefined;
    var t_buf: [packed_row.max_vars]ValueId = undefined;
    if (pg_opt) |pg| {
        var probe: opt.Probe = if (pg.has_packed() and plan.is_enabled and cache != null)
            try cache.?.probe(gpa, pg, id, plan.read_cur_mask, src)
        else
            .{};
        if (probe.hit) |hit| return hit;
        if (pg.has_packed()) {
            const p_ok = if (plan.is_enabled)
                try eval_live_enabled_packed(gpa, lc, vm, pg, w_env, wbuf, plan, n_vars, src)
            else
                try eval_live_plan_bool_packed(w_env, lc, vm, pg, plan.entry, src, dst, false);
            if (p_ok) |ok| {
                probe.store(ok);
                return ok;
            }
        }
        const sr = pg.materialize_state(&w_env.pool, src, &s_buf) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const tr: ?[]const ValueId = if (dst) |d| blk: {
            if (d == src) break :blk sr;
            break :blk pg.materialize_state(&w_env.pool, d, &t_buf) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
        } else null;
        const result = try exec_live_plan_row(vm, lc, plan, w_env, sr, n_vars, tr);
        if (result) |ok| probe.store(ok);
        return result;
    }
    const sr = rows[@as(usize, src) * n_vars ..][0..n_vars];
    const tr = if (dst) |d| rows[@as(usize, d) * n_vars ..][0..n_vars] else null;
    return exec_live_plan_row(vm, lc, plan, w_env, sr, n_vars, tr);
}

pub const LiveCtx = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const ValueId,
    n: u32,
    atoms: []const Atom,
    err_text: *std.ArrayList(u8),
    /// with VIEW: the actual successor states that the steps between classes stand for
    steps: ?*ViewSteps = null,
    /// graph levels for syncing `TLCGet("level")`/`"distinct"`/`"diameter"` during liveness (K4)
    graph: ?*const types.CsrGraph = null,
    diameter: i64 = 0,
    live_ir: ?*const general_ir.LiveCompiled = null,
    vm: ?*general_ir.VmExec = null,
    atom_bits: liveness.BitTable = .{},
    enabled_bits: ?liveness.BitTable = null,
    action_bits: liveness.BitTable = .{},
    packed_graph: ?*const general_bfs.PackedGraph = null,
    disk_ring: ?*disk_store_rows.DiskPageRing = null,
    unch_cache: ?*UnchFpCache = null,
    force_stutter_subscript: bool = false,

    fn materialize_pg(
        self: *const LiveCtx,
        pg: *const general_bfs.PackedGraph,
        s: u32,
        buf: *[packed_row.max_vars]ValueId,
    ) liveness.EvalError![]const ValueId {
        assert(pg.active());
        assert(self.n == self.env.var_count());
        if (pg.disk_rows) |dr| {
            if (self.disk_ring) |ring| {
                ring.read_row(self.gpa, dr, &self.env.pool, s, buf[0..dr.n_vars]) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    const pe = self.env.pool.fail(
                        "External state store read failed ({s}).",
                        .{@errorName(err)},
                    );
                    return self.failed(pe);
                };
                return buf[0..dr.n_vars];
            }
        }
        return pg.materialize_state(&self.env.pool, s, buf) catch |err| self.failed(err);
    }

    pub fn evaluator(self: *const LiveCtx) liveness.GraphEvaluator {
        assert(self.packed_graph != null or self.rows.len % @max(self.n, 1) == 0);
        assert(self.n == self.env.var_count());
        return .{
            .ctx = self,
            .state_atom_fn = state_atom,
            .action_atom_fn = action_atom,
            .enabled_angle_fn = state_atom,
            .state_bits = self.atom_bits,
            .enabled_bits = self.enabled_bits orelse self.atom_bits,
            .action_bits = self.action_bits,
        };
    }

    fn row(self: *const LiveCtx, s: u32) []const ValueId {
        const start = @as(usize, s) * self.n;
        assert(start + self.n <= self.rows.len);
        assert(self.rows.len % @max(self.n, 1) == 0);
        return self.rows[start..][0..self.n];
    }

    fn eval_compiled_packed(
        self: *const LiveCtx,
        pg: *const general_bfs.PackedGraph,
        atom_id: u32,
        src: u32,
        dst: ?u32,
        raw_nxt_slots: ?[]const packed_row.LeafId,
    ) liveness.EvalError!?bool {
        assert(pg.active());
        assert(atom_id < self.atoms.len);
        const lp = live_atom_plan(self.live_ir, self.vm, atom_id) orelse return null;
        if (lp.plan.is_enabled or lp.plan.is_value) return null;
        return eval_live_plan_bool_packed_raw(
            self.env,
            lp.lc,
            lp.vm,
            pg,
            lp.plan.entry,
            src,
            dst,
            raw_nxt_slots,
            true,
        );
    }

    fn packed_unchanged(
        pg: *const general_bfs.PackedGraph,
        a: Atom,
        src: u32,
        dst: u32,
        raw_nxt_slots: ?[]const packed_row.LeafId,
    ) bool {
        assert(pg.active());
        assert(a.has_unchanged_vars);
        if (raw_nxt_slots == null and src == dst) return true;
        var s_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        var t_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const ss = pg.read_row(src, &s_buf);
        const ts = raw_nxt_slots orelse pg.read_row(dst, &t_buf);
        for (a.unchanged_vars[0..a.unchanged_len]) |vi| {
            const st = pg.schema.var_slot_start[vi];
            const cnt = pg.schema.var_slot_count[vi];
            if (!std.mem.eql(packed_row.LeafId, ss[st..][0..cnt], ts[st..][0..cnt])) {
                return false;
            }
        }
        return true;
    }

    fn state_atom(ctx: *const anyopaque, s: u32, atom_id: u32) liveness.EvalError!bool {
        const self: *const LiveCtx = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.atoms.len);
        assert(self.atoms[atom_id].what != .unchanged);
        const bits = if (self.atoms[atom_id].kind == .enabled_angle)
            (self.enabled_bits orelse self.atom_bits)
        else
            self.atom_bits;
        if (bits.lookup(atom_id, s)) |hit| return hit;
        if (self.graph) |g| {
            if (s < g.level.len) self.env.ctx.stats.level = g.level[s];
            self.env.ctx.stats.distinct = @as(i64, s) + 1;
            self.env.ctx.stats.diameter = self.diameter;
        }
        if (self.packed_graph) |pg| {
            if (pg.has_packed()) {
                if (try self.eval_compiled_packed(pg, atom_id, s, null, null)) |ok| return ok;
            }
            var probe: opt.Probe = .{};
            if (pg.has_packed() and self.atoms[atom_id].what == .enabled and
                self.unch_cache != null)
            {
                if (self.live_ir) |lc| if (atom_id < lc.atoms.len) {
                    const mask = lc.atoms[atom_id].read_cur_mask;
                    probe = try self.unch_cache.?.enabled.probe(self.gpa, pg, atom_id, mask, s);
                    if (probe.hit) |hit| return hit;
                };
            }
            var s_buf: [packed_row.max_vars]ValueId = undefined;
            const sr = try self.materialize_pg(pg, s, &s_buf);
            const answer = try self.holds(atom_id, sr, null);
            probe.store(answer);
            return answer;
        }
        return self.holds(atom_id, self.row(s), null);
    }

    fn action_atom(
        ctx: *const anyopaque,
        src: u32,
        dst: u32,
        act_id: i32,
        edge_csr: u32,
        atom_id: u32,
    ) liveness.EvalError!bool {
        const self: *const LiveCtx = @ptrCast(@alignCast(ctx));
        assert(atom_id < self.atoms.len);
        if (act_id < 0) assert(src == dst);
        if (self.graph) |g| {
            if (src < g.level.len) self.env.ctx.stats.level = g.level[src];
            self.env.ctx.stats.distinct = @as(i64, src) + 1;
            self.env.ctx.stats.diameter = self.diameter;
        }
        const a = self.atoms[atom_id];
        if (a.what == .unchanged and !a.has_unchanged_vars) {
            if (try self.unchanged_cached_fp(atom_id, src, dst, act_id)) |same| return same;
        }
        if (self.packed_graph) |pg| {
            const raw_slots: ?[]const packed_row.LeafId = if (pg.has_packed() and
                act_id >= 0 and self.graph != null and
                self.graph.?.sym_succ_rows.len > 0 and edge_csr != invalid)
            blk: {
                const stride: usize = pg.schema.total_slots;
                const off = @as(usize, edge_csr) * stride;
                assert(off + stride <= self.graph.?.sym_succ_rows.len);
                break :blk self.graph.?.sym_succ_rows[off..][0..stride];
            } else null;
            if (pg.has_packed() and a.what == .unchanged and a.has_unchanged_vars) {
                return packed_unchanged(pg, a, src, dst, raw_slots);
            }
            if (pg.has_packed() and a.what != .unchanged) {
                if (try self.eval_compiled_packed(pg, atom_id, src, dst, raw_slots)) |ok| {
                    return ok;
                }
            }
            var s_buf: [packed_row.max_vars]ValueId = undefined;
            var t_buf: [packed_row.max_vars]ValueId = undefined;
            const sr = try self.materialize_pg(pg, src, &s_buf);
            const tr = if (raw_slots) |rs|
                general_bfs_dispatch.materialize_row_buf(
                    &pg.schema,
                    &pg.leaves,
                    null,
                    &self.env.pool,
                    rs,
                    &t_buf,
                ) catch |err| return self.failed(err)
            else if (act_id >= 0 and self.graph != null and
                self.graph.?.sym_succ_rows.len > 0 and edge_csr != invalid)
                self.graph.?.sym_succ_rows[@as(usize, edge_csr) * self.n ..][0..self.n]
            else if (src == dst)
                sr
            else
                try self.materialize_pg(pg, dst, &t_buf);
            if (a.what == .unchanged) {
                const ok = try self.unchanged(a, sr, tr);
                self.env.reset_scratch();
                return ok;
            }
            return self.holds(atom_id, sr, tr);
        }
        const nxt = try self.next_row(src, dst, act_id, edge_csr);
        if (a.what == .unchanged) return self.unchanged(a, self.row(src), nxt);
        return self.holds(atom_id, self.row(src), nxt);
    }

    fn eval_unch_state_fp(
        self: *const LiveCtx,
        atom_id: u32,
        s: u32,
    ) liveness.EvalError!?value.Fp128 {
        assert(atom_id < self.atoms.len);
        assert(self.atoms[atom_id].what == .unchanged);
        assert(self.n == self.env.var_count());
        var v: ValueId = value.none;
        if (live_atom_plan(self.live_ir, self.vm, atom_id)) |lp| {
            if (lp.plan.is_value) {
                v = try self.eval_unch_compiled(lp.lc, lp.vm, lp.plan.entry, s);
            }
        }
        if (v == value.none) {
            const a = self.atoms[atom_id];
            const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
            if (self.packed_graph) |pg| {
                var s_buf: [packed_row.max_vars]ValueId = undefined;
                const sr = try self.materialize_pg(pg, s, &s_buf);
                v = self.env.eval_value(p, sr, null) catch |err| return self.failed(err);
            } else {
                v = self.env.eval_value(p, self.row(s), null) catch |err| return self.failed(err);
            }
        }
        if (!self.env.pool.get(v).fin or self.env.pool.has_lazy_above(v, 0)) {
            self.env.reset_scratch();
            return null;
        }
        const fp = self.env.pool.value_fp(v) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.pool.err_msg.clearRetainingCapacity();
            self.env.reset_scratch();
            return null;
        };
        self.env.reset_scratch();
        return fp;
    }

    fn eval_unch_compiled(
        self: *const LiveCtx,
        lc: *const general_ir.LiveCompiled,
        vm: *general_ir.VmExec,
        entry: u32,
        s: u32,
    ) liveness.EvalError!ValueId {
        assert(entry < lc.model.code.len);
        assert(self.n == self.env.var_count());
        const res = if (self.packed_graph) |pg| blk: {
            if (pg.has_packed()) {
                var s_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
                var pctx: general_ir.PackedExecCtx = .{
                    .schema = &pg.schema,
                    .leaves = &pg.leaves,
                    .cur_slots = pg.read_row(s, &s_slots_buf),
                    .live_jit = if (lc.packed_jit.buf.code_ptr != null) &lc.packed_jit else null,
                };
                break :blk vm.eval_val_packed(&lc.model, entry, self.env, &pctx) catch
                    return error.OutOfMemory;
            }
            var s_buf: [packed_row.max_vars]ValueId = undefined;
            const sr = try self.materialize_pg(pg, s, &s_buf);
            break :blk vm.eval_val(&lc.model, entry, self.env, sr, null) catch
                return error.OutOfMemory;
        } else vm.eval_val(&lc.model, entry, self.env, self.row(s), null) catch
            return error.OutOfMemory;
        if (res == .ok) return res.ok;
        self.env.pool.err_msg.clearRetainingCapacity();
        self.env.reset_scratch();
        return value.none;
    }

    fn unchanged_cached_fp(
        self: *const LiveCtx,
        atom_id: u32,
        src: u32,
        dst: u32,
        act_id: i32,
    ) liveness.EvalError!?bool {
        assert(atom_id < self.atoms.len);
        assert(self.atoms[atom_id].what == .unchanged);
        if (self.steps != null) return null;
        const g = self.graph orelse return null;
        if (g.sym_succ_rows.len > 0 and act_id >= 0) return null;
        const uc = self.unch_cache orelse return null;
        const arr = try uc.ensure_atom(self.gpa, self.atoms.len, atom_id, g.state_count);
        const sfp = try self.fetch_unch_fp(arr, atom_id, src) orelse return null;
        const dfp = try self.fetch_unch_fp(arr, atom_id, dst) orelse return null;
        return sfp.eql(dfp);
    }

    fn fetch_unch_fp(
        self: *const LiveCtx,
        arr: []UnchFpEntry,
        atom_id: u32,
        s: u32,
    ) liveness.EvalError!?value.Fp128 {
        assert(atom_id < self.atoms.len);
        assert(s < arr.len);
        if (arr[s].tag == 0) {
            if (try self.eval_unch_state_fp(atom_id, s)) |fp| {
                arr[s] = .{ .tag = 1, .fp = fp };
            } else {
                arr[s].tag = 2;
            }
        }
        return if (arr[s].tag == 1) arr[s].fp else null;
    }

    /// The state a step from `src` to `dst` goes to: under SYMMETRY the pre-canonicalized raw
    /// successor of `edge_csr`; under VIEW the successor TLC kept for `dst`'s class; else `dst`.
    fn next_row(
        self: *const LiveCtx,
        src: u32,
        dst: u32,
        act_id: i32,
        edge_csr: u32,
    ) liveness.EvalError![]const ValueId {
        assert(src < self.rows.len / @max(self.n, 1));
        assert(dst < self.rows.len / @max(self.n, 1));
        if (act_id < 0) return self.row(dst);
        if (self.graph) |g| {
            if (g.sym_succ_rows.len > 0 and edge_csr != invalid) {
                const off = @as(usize, edge_csr) * self.n;
                assert(off + self.n <= g.sym_succ_rows.len);
                return g.sym_succ_rows[off..][0..self.n];
            }
        }
        const steps = self.steps orelse return self.row(dst);
        return steps.successor(src, dst) catch |err| self.failed(err);
    }

    fn eval_compiled_atom(
        self: *const LiveCtx,
        atom_id: u32,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) liveness.EvalError!?bool {
        assert(cur.len == self.n);
        assert(atom_id < self.atoms.len);
        const lp = live_atom_plan(self.live_ir, self.vm, atom_id) orelse return null;
        if (lp.plan.is_value) return null;
        if (try exec_live_plan_row(lp.vm, lp.lc, lp.plan, self.env, cur, self.n, nxt)) |ok| {
            self.env.pool.reset_scratch();
            return ok;
        }
        if (self.packed_graph == null) self.env.pool.reset_scratch();
        return null;
    }

    fn holds(
        self: *const LiveCtx,
        atom_id: u32,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) liveness.EvalError!bool {
        const a = self.atoms[atom_id];
        assert(a.what != .unchanged);
        assert(cur.len == self.n);
        if (try self.eval_compiled_atom(atom_id, cur, nxt)) |ok| return ok;
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const ok = self.env.eval_pred(p, cur, nxt) catch |err| return self.failed(err);
        self.env.reset_scratch();
        return ok;
    }

    /// `v' = v` on the step from `cur` to `nxt`.
    fn unchanged(
        self: *const LiveCtx,
        a: Atom,
        cur: []const ValueId,
        nxt: []const ValueId,
    ) liveness.EvalError!bool {
        assert(a.what == .unchanged);
        assert(a.node != invalid);
        if (cur.ptr == nxt.ptr and !self.force_stutter_subscript) return true;
        if (a.has_unchanged_vars) {
            for (a.unchanged_vars[0..a.unchanged_len]) |vi| {
                const cv = cur[vi];
                const nv = nxt[vi];
                if (cv == nv) continue;
                const same = self.env.pool.value_eq(cv, nv) catch |e| return self.failed(e);
                if (!same) return false;
            }
            return true;
        }
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const before = self.env.eval_value(p, cur, null) catch |e| return self.failed(e);
        const after = self.env.eval_value(p, nxt, null) catch |e| return self.failed(e);
        const same = self.env.pool.value_eq(before, after) catch |e| return self.failed(e);
        self.env.reset_scratch();
        return same;
    }

    fn failed(self: *const LiveCtx, err: eval.Error) liveness.EvalError {
        assert(self.n == self.env.var_count());
        return record_eval_error(self.gpa, self.env, self.err_text, err);
    }
};

/// With VIEW, the state graph has one node per view class, stored as the state that first
/// reached it. TLC evaluates state atoms on that state and action atoms on the step from it to
/// the first successor it generates in the target class (`SetOfStates` keeps one state per
/// fingerprint), so the steps are recomputed here, once per source state.
pub const ViewSteps = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    n: u32,
    /// the view value of each state (none until computed)
    views: []ValueId,
    /// per edge: where in `succ` its successor row starts (invalid until expanded)
    edge_row: []u32,
    expanded: []bool,
    succ: std.ArrayList(ValueId) = .empty,

    pub fn init(
        self: *ViewSteps,
        gpa: Allocator,
        env: *eval.ModelEnv,
        graph: *const types.CsrGraph,
        rows: []const ValueId,
    ) OomError!void {
        assert(env.view != null);
        assert(rows.len == @as(usize, env.var_count()) * graph.state_count);
        const views = try gpa.alloc(ValueId, graph.state_count);
        errdefer gpa.free(views);
        @memset(views, value.none);
        const edge_row = try gpa.alloc(u32, graph.edges.len);
        errdefer gpa.free(edge_row);
        @memset(edge_row, invalid);
        const expanded = try gpa.alloc(bool, graph.state_count);
        @memset(expanded, false);
        self.* = .{
            .gpa = gpa,
            .env = env,
            .graph = graph,
            .rows = rows,
            .n = env.var_count(),
            .views = views,
            .edge_row = edge_row,
            .expanded = expanded,
        };
    }

    pub fn deinit(self: *ViewSteps) void {
        assert(self.views.len == self.graph.state_count);
        assert(self.edge_row.len == self.graph.edges.len);
        self.gpa.free(self.views);
        self.gpa.free(self.edge_row);
        self.gpa.free(self.expanded);
        self.succ.deinit(self.gpa);
    }

    fn row(self: *const ViewSteps, s: u32) []const ValueId {
        assert(s < self.graph.state_count);
        const start = @as(usize, s) * self.n;
        assert(start + self.n <= self.rows.len);
        return self.rows[start..][0..self.n];
    }

    fn view_of(self: *ViewSteps, s: u32) eval.Error!ValueId {
        assert(s < self.graph.state_count);
        assert(self.env.view != null);
        if (self.views[s] == value.none) {
            const v = try self.env.eval_value(self.env.view.?, self.row(s), null);
            self.views[s] = try self.env.pool.promote(v);
        }
        return self.views[s];
    }

    /// The successor row the step `src -> dst` stands for.
    fn successor(self: *ViewSteps, src: u32, dst: u32) eval.Error![]const ValueId {
        assert(src < self.graph.state_count);
        assert(dst < self.graph.state_count);
        if (!self.expanded[src]) try self.expand(src);
        const lo = self.graph.offsets[src];
        const hi = self.graph.offsets[src + 1];
        for (self.graph.edges[lo..hi], lo..) |to, e| {
            if (to != dst or self.edge_row[e] == invalid) continue;
            return self.succ.items[self.edge_row[e]..][0..self.n];
        }
        return self.env.pool.fail("Internal error: no successor of state {d} lies in the " ++
            "VIEW class of state {d}.", .{ src, dst });
    }

    /// Generates the successors of `src` in TLC's order and gives each edge the first one whose
    /// view is that of the edge's target.
    fn expand(self: *ViewSteps, src: u32) eval.Error!void {
        assert(!self.expanded[src]);
        const lo = self.graph.offsets[src];
        const hi = self.graph.offsets[src + 1];
        for (self.graph.edges[lo..hi]) |to| _ = try self.view_of(to);
        var next: std.ArrayList(ValueId) = .empty;
        defer next.deinit(self.gpa);
        var acts: std.ArrayList(u32) = .empty;
        defer acts.deinit(self.gpa);
        try self.env.eval_next(self.row(src), &next, &acts);
        assert(next.items.len == acts.items.len * self.n);
        const pool = &self.env.pool;
        var k: usize = 0;
        while (k < acts.items.len) : (k += 1) {
            const t = next.items[k * self.n ..][0..self.n];
            const vv = try self.env.eval_value(self.env.view.?, t, null);
            var at: u32 = invalid;
            for (self.graph.edges[lo..hi], lo..) |to, e| {
                if (self.edge_row[e] != invalid) continue;
                if (!try pool.value_eq(vv, self.views[to])) continue;
                if (at == invalid) {
                    at = @intCast(self.succ.items.len);
                    for (t) |x| try self.succ.append(self.gpa, try pool.promote(x));
                }
                self.edge_row[e] = at;
            }
        }
        self.env.reset_scratch();
        self.expanded[src] = true;
    }
};

/// Returns a per-`ext_id` eligibility mask for sharing completed ENABLED rows, or `null`
/// when no incomplete `enabled_angle` atom exists (so fully-valid runs allocate zero bytes).
pub fn build_enabled_share_mask(
    gpa: Allocator,
    env: *eval.ModelEnv,
    pool_atoms: []const liveness.AtomInfo,
    atoms: []const Atom,
    enabled_bits: liveness.BitTable,
) OomError!?[]bool {
    assert(env.frozen);
    assert(pool_atoms.len < invalid);
    var any_incomplete = false;
    for (pool_atoms) |info| {
        if (info.kind == .enabled_angle and !enabled_bits.all_valid(info.ext_id)) {
            any_incomplete = true;
            break;
        }
    }
    if (!any_incomplete) return null;
    const mask = try gpa.alloc(bool, atoms.len);
    @memset(mask, false);
    for (pool_atoms) |info| {
        if (info.kind != .enabled_angle or enabled_bits.all_valid(info.ext_id)) continue;
        if (info.ext_id >= atoms.len) continue;
        const a = atoms[info.ext_id];
        if (a.what != .enabled) continue;
        const mi = ir_mask.MaskAnalyzer.analyze(env, a.node, a.env, false);
        if (mi.oom or !mi.parallel_safe) continue;
        const mod = env.scopes.items[env.scope_of(a.env)].module;
        const li = env.eval_level(a.node, a.env, mod, &.{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => continue,
        };
        if (!li.impure) mask[info.ext_id] = true;
    }
    return mask;
}

/// Runs ordered atom precheck on `chk` while publishing shared 1-bit ENABLED rows into
/// `shared_en` for pure incomplete `enabled_angle` atoms.
pub fn precheck_with_shared_enabled(
    gpa: Allocator,
    env: *eval.ModelEnv,
    pool_atoms: []const liveness.AtomInfo,
    atoms: []const Atom,
    norm: *const liveness.Normalized,
    chk: *liveness.Checker,
    shared_en: *liveness.SharedEnabledBits,
) liveness.Error!void {
    assert(env.frozen);
    assert(shared_en.slices.len == 0);
    const share_mask = try build_enabled_share_mask(
        gpa,
        env,
        pool_atoms,
        atoms,
        chk.evaluator.enabled_bits,
    );
    defer if (share_mask) |m| gpa.free(m);
    try chk.precheck_atoms_shared(norm, share_mask, shared_en);
}
