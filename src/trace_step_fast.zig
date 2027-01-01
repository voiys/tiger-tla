//! VM-accelerated stepping, action-hint pre-filtering, and single-pass fused hidden-step BFS
//! for `trace.zig` and `trace_observe_dag.zig`.

const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const trace_engine = @import("trace_engine.zig");
const trace_eval = @import("trace_eval.zig");
const trace_match = @import("trace_match.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const VmExec = general_ir.VmExec;
const Error = trace_types.Error;
const exit_runtime_error = trace_types.exit_runtime_error;
const TraceResult = trace_types.TraceResult;
const StepNode = trace_types.StepNode;
const Observation = trace_types.Observation;
const make_error = trace_types.make_error;
const none_u32 = trace_types.none_u32;
const act_init = trace_types.act_init;
const act_stutter = trace_types.act_stutter;
const Engine = trace_engine.Engine;

pub const StepScratch = struct {
    obs_plan: std.ArrayList(trace_eval.ObsItem) = .empty,
    allowed_acts: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *StepScratch, gpa: std.mem.Allocator) void {
        assert(self.obs_plan.items.len <= self.obs_plan.capacity);
        assert(self.allowed_acts.items.len <= self.allowed_acts.capacity);
        self.obs_plan.deinit(gpa);
        self.allowed_acts.deinit(gpa);
        self.* = .{};
    }
};

pub const InitScratchCapture = struct {
    pool: *value.ValuePool,
    rows: *std.ArrayList(ValueId),
    ok: bool = true,
};

/// Optional callback hook invoked on clean hidden transitions and clean observation matches
/// so `trace_observe_dag.zig` records exact layered DAG edges during base-schema replay
/// with zero duplicate stepping logic.
pub const DagHook = struct {
    ctx: *anyopaque,
    on_hidden_edge: *const fn (*anyopaque, u32, u32) Error!void,
    on_match_slot: *const fn (*anyopaque, u32, u32) Error!void,
    on_before_filter: *const fn (*anyopaque, *const Engine) Error!void,
};

const ActionFilter = struct {
    acts: ?[]const u32 = null,
    dynamic_args: bool = false,
    mask64: u64 = 0,
    use_mask64: bool = false,
};

/// VM-accelerated initial-state loader with optional scratch capture for `Session` caching.
pub fn load_initial_vm(
    self: *Engine,
    vm: *VmExec,
    capture: ?*InitScratchCapture,
) Error!?TraceResult {
    assert(self.frontier.items.len == 0);
    assert(self.obs.items.len > 0);
    self.succ_rows.clearRetainingCapacity();
    const pre_perm = self.env.pool.perm_count();
    self.env.eval_init(&self.succ_rows) catch |err| {
        return try self.eval_error(err, self.obs.items[0].line, "Evaluating Init failed: ");
    };
    if (capture) |cap| {
        if (self.env.pool.perm_count() != pre_perm) cap.ok = false;
    }
    const total = if (self.n == 0) 0 else self.succ_rows.items.len / self.n;
    self.next.clearRetainingCapacity();
    self.matched.clearRetainingCapacity();
    var k: usize = 0;
    while (k < total) : (k += 1) {
        const r = self.succ_rows.items[k * self.n ..][0..self.n];
        if (try ingest_initial_vm(self, vm, r, capture)) |err_res| return err_res;
    }
    std.mem.swap(std.ArrayList(u32), &self.frontier, &self.next);
    self.env.reset_scratch();
    return null;
}

fn ingest_initial_vm(
    self: *Engine,
    vm: *VmExec,
    r: []const ValueId,
    capture: ?*InitScratchCapture,
) Error!?TraceResult {
    assert(r.len == self.n);
    assert(self.obs.items.len > 0);
    const line0 = self.obs.items[0].line;
    const key = self.find_matched_key(r) catch |err| {
        return try self.eval_error(err, line0, "Init state error: ");
    };
    if (self.matched.contains(key)) return null;
    const ok = trace_match.in_model_vm(self, vm, null, r) catch |err| {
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
    const inv = trace_match.first_violated_inv_vm(self, vm, r) catch |err| {
        return try self.eval_error(err, line0, "Invariant evaluation failed: ");
    };
    if (capture) |cap| capture_init_row(self, cap, r);
    return commit_initial_node(self, r, inv, line0, key);
}

pub fn commit_initial_node(
    self: *Engine,
    r: []const ValueId,
    inv: u32,
    line0: u32,
    key: u64,
) Error!?TraceResult {
    assert(r.len == self.n);
    assert(line0 >= 1);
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

fn capture_init_row(self: *Engine, cap: *InitScratchCapture, r: []const ValueId) void {
    assert(r.len == self.n);
    assert(self.env.pool.consistent());
    if (!cap.ok) return;
    const before = cap.rows.items.len;
    for (r) |v| {
        if (self.env.pool.has_lazy_above(v, 0)) {
            cap.ok = false;
            cap.rows.shrinkRetainingCapacity(before);
            return;
        }
        const cloned = cap.pool.clone_to_scratch_from(&self.env.pool, v) catch {
            cap.ok = false;
            cap.rows.shrinkRetainingCapacity(before);
            return;
        };
        cap.rows.append(self.gpa, cloned) catch {
            cap.ok = false;
            cap.rows.shrinkRetainingCapacity(before);
            return;
        };
    }
}

pub fn step_obs_vm(
    self: *Engine,
    vm: *VmExec,
    scratch: *StepScratch,
    oi: u32,
) Error!?TraceResult {
    assert(oi < self.obs.items.len);
    assert(self.frontier.items.len > 0 or oi == 0);
    return step_obs_vm_hook(self, vm, scratch, oi, null);
}

/// VM-accelerated observation step with pre-indexed scalar-first matching, action-hint
/// pre-filtering, single-pass fused hidden-step BFS, and optional DAG edge recording.
pub fn step_obs_vm_hook(
    self: *Engine,
    vm: *VmExec,
    scratch: *StepScratch,
    oi: u32,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(oi < self.obs.items.len);
    assert(self.frontier.items.len > 0 or oi == 0);
    const o = self.obs.items[oi];
    self.next.clearRetainingCapacity();
    self.matched.clearRetainingCapacity();
    const obs_slice = self.obs_vals.items[o.vals .. o.vals + self.n];
    try trace_eval.build_obs_plan(self.gpa, self.doc, obs_slice, true, &scratch.obs_plan);
    const plan = scratch.obs_plan.items;
    if (oi == 0 and o.action == none_u32 and o.args == none_u32) {
        if (try match_initial_plan(self, oi, self.frontier.items, plan, false)) |err_res|
            return err_res;
        if (self.opts.max_hidden_steps > 0) {
            if (try bridge_initial_hidden_vm(self, vm, oi, plan)) |err_res| return err_res;
        }
    } else {
        const filter = build_action_filter(self, o, &scratch.allowed_acts) catch |err| {
            return try self.eval_error(err, o.line, "Action hint evaluation failed: ");
        };
        if (self.opts.max_hidden_steps == 0) {
            if (try match_direct_vm(self, vm, oi, plan, filter, hook)) |err_res| return err_res;
        } else {
            if (try step_fused_hidden_vm(self, vm, oi, plan, filter, hook)) |err_res| {
                return err_res;
            }
        }
    }
    self.env.reset_scratch();
    if (self.next.items.len == 0) return try self.build_divergence(oi);
    if (hook) |hk| try hk.on_before_filter(hk.ctx, self);
    if (try self.filter_invariants(oi)) |err_res| return err_res;
    std.mem.swap(std.ArrayList(u32), &self.frontier, &self.next);
    assert(self.frontier.items.len > 0);
    return null;
}

fn build_action_filter(
    self: *Engine,
    o: Observation,
    allowed_acts: *std.ArrayList(u32),
) value.Error!ActionFilter {
    assert(o.line >= 1);
    assert(self.env.frozen);
    var dyn = false;
    const filtered = try trace_match.prepare_action_filter(self, o, allowed_acts, &dyn);
    if (!filtered) return .{};
    var mask64: u64 = 0;
    const use_mask64 = self.env.actions.items.len <= 64;
    if (use_mask64) {
        for (allowed_acts.items) |ai| mask64 |= (@as(u64, 1) << @intCast(ai));
    }
    return .{
        .acts = allowed_acts.items,
        .dynamic_args = dyn,
        .mask64 = mask64,
        .use_mask64 = use_mask64,
    };
}

fn check_action_filter(
    self: *Engine,
    ai: u32,
    o: Observation,
    filter: ActionFilter,
) value.Error!bool {
    assert(ai < self.env.actions.items.len);
    assert(o.line >= 1);
    if (filter.acts) |subset| {
        const in_set = if (filter.use_mask64)
            (filter.mask64 & (@as(u64, 1) << @intCast(ai))) != 0
        else
            std.mem.indexOfScalar(u32, subset, ai) != null;
        if (!in_set) return false;
    }
    if (filter.dynamic_args and o.args != none_u32) {
        return self.action_args_match(self.env.actions.items[ai], o.args);
    }
    return true;
}

fn match_initial_plan(
    self: *Engine,
    oi: u32,
    s: []const u32,
    plan: []const trace_eval.ObsItem,
    hid: bool,
) Error!?TraceResult {
    assert(oi == 0);
    assert(s.len <= self.nodes.items.len);
    const err_prefix = if (hid) "Hidden initial match error: " else "Value matching error: ";
    const line = self.obs.items[oi].line;
    for (s) |nid| {
        const ok = trace_match.obs_match_plan(self, plan, self.row(nid)) catch |err| {
            return try self.eval_error(err, line, err_prefix);
        };
        if (!ok) continue;
        if (try self.record_direct_initial_match(nid, oi)) |err_res| return err_res;
    }
    return null;
}

fn match_direct_vm(
    self: *Engine,
    vm: *VmExec,
    oi: u32,
    plan: []const trace_eval.ObsItem,
    filter: ActionFilter,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(oi < self.obs.items.len);
    assert(self.next.items.len == 0);
    const o = self.obs.items[oi];
    if (filter.acts == null or filter.acts.?.len > 0) {
        for (self.frontier.items) |fid| {
            if (try expand_match_only_vm(self, vm, fid, oi, plan, filter, hook)) |err_res| {
                return err_res;
            }
            self.env.reset_scratch();
        }
    }
    if (oi > 0 and o.action == none_u32 and o.args == none_u32) {
        for (self.frontier.items) |fid| {
            if (try try_stutter_match_vm(self, vm, fid, oi, plan, hook)) |err_res| return err_res;
            self.env.reset_scratch();
        }
    }
    return null;
}

fn try_stutter_match_vm(
    self: *Engine,
    vm: *VmExec,
    fid: u32,
    oi: u32,
    plan: []const trace_eval.ObsItem,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(fid < self.nodes.items.len);
    assert(oi < self.obs.items.len);
    const line = self.obs.items[oi].line;
    self.cur.clearRetainingCapacity();
    try self.cur.appendSlice(self.gpa, self.row(fid));
    const ok = trace_match.obs_match_plan(self, plan, self.cur.items) catch |err| {
        return try self.eval_error(err, line, "Stutter matching error: ");
    };
    if (!ok) return null;
    const pnode = self.nodes.items[fid];
    var inv = pnode.violated_inv;
    var inv_line = pnode.violated_line;
    if (inv == none_u32 and !self.env.compiled.parallel_safe) {
        inv = trace_match.first_violated_inv_vm(self, vm, self.cur.items) catch |err| {
            return try self.eval_error(err, line, "Invariant evaluation failed: ");
        };
        if (inv != none_u32) inv_line = line;
    }
    return record_matched_checked(
        self,
        fid,
        pnode,
        self.cur.items,
        act_stutter,
        oi,
        inv,
        inv_line,
        true,
        hook,
    );
}

fn eval_succs_vm(
    self: *Engine,
    vm: *VmExec,
    nid: u32,
    allowed_acts: ?[]const u32,
    req_write_mask: u64,
    line: u32,
    err_prefix: []const u8,
) Error!?TraceResult {
    assert(nid < self.nodes.items.len);
    assert(line >= 1);
    self.cur.clearRetainingCapacity();
    try self.cur.appendSlice(self.gpa, self.row(nid));
    self.succ_rows.clearRetainingCapacity();
    self.succ_acts.clearRetainingCapacity();
    trace_eval.expand_actions_vm(
        vm,
        self.env,
        allowed_acts,
        req_write_mask,
        self.cur.items,
        &self.succ_rows,
        &self.succ_acts,
    ) catch |err| {
        return try self.eval_error(err, line, err_prefix);
    };
    return null;
}

fn expand_match_only_vm(
    self: *Engine,
    vm: *VmExec,
    fid: u32,
    oi: u32,
    plan: []const trace_eval.ObsItem,
    filter: ActionFilter,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(fid < self.nodes.items.len);
    assert(oi < self.obs.items.len);
    const o = self.obs.items[oi];
    const req_mask = trace_eval.scalar_mismatch_mask(
        self.doc,
        &self.env.pool,
        plan,
        self.row(fid),
    );
    if (try eval_succs_vm(
        self,
        vm,
        fid,
        filter.acts,
        req_mask,
        o.line,
        "Evaluating Next failed: ",
    )) |res| return res;
    const pnode = self.nodes.items[fid];
    const s = self.cur.items;
    for (self.succ_acts.items, 0..) |ai, k| {
        if (filter.dynamic_args and o.args != none_u32) {
            const act_ok = self.action_args_match(self.env.actions.items[ai], o.args) catch |err| {
                return try self.eval_error(err, o.line, "Action hint evaluation failed: ");
            };
            if (!act_ok) continue;
        }
        const t = self.succ_rows.items[k * self.n ..][0..self.n];
        const ok = trace_match.obs_match_plan(self, plan, t) catch |err| {
            return try self.eval_error(err, o.line, "Observation match failed: ");
        };
        if (!ok) continue;
        const allowed = trace_match.in_model_vm(self, vm, s, t) catch |err| {
            return try self.eval_error(err, o.line, "Constraint check failed: ");
        };
        if (!allowed) continue;
        if (try admit_match_only_succ(self, vm, fid, pnode, s, t, ai, oi, hook)) |err_res| {
            return err_res;
        }
    }
    return null;
}

fn admit_match_only_succ(
    self: *Engine,
    vm: *VmExec,
    fid: u32,
    pnode: StepNode,
    s: []const ValueId,
    t: []const ValueId,
    ai: u32,
    oi: u32,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(fid < self.nodes.items.len);
    assert(t.len == self.n);
    const line = self.obs.items[oi].line;
    const key = self.find_matched_key(t) catch |err| {
        return try self.eval_error(err, line, "Fingerprint error: ");
    };
    const slot_opt = self.matched.get(key);
    const existing_clean = if (slot_opt) |ex| ex.clean else false;
    const dominated = if (slot_opt) |ex|
        ex.clean and (pnode.hidden_total > ex.hidden or
            (pnode.hidden_total == ex.hidden and pnode.stutter_total >= ex.stutters))
    else
        false;
    if (dominated and (!self.opts.check_invariants or self.env.compiled.parallel_safe)) {
        if (hook) |hk| {
            if (pnode.violated_inv == none_u32) try hk.on_match_slot(hk.ctx, fid, slot_opt.?.pos);
        }
        return null;
    }
    var inv = pnode.violated_inv;
    var inv_line = pnode.violated_line;
    if (inv == none_u32 and !(existing_clean and self.env.compiled.parallel_safe)) {
        inv = trace_match.first_violated_inv_vm_dirty(self, vm, t, ai) catch |err| {
            return try self.eval_error(err, line, "Invariant evaluation failed: ");
        };
        if (inv != none_u32) inv_line = line;
    }
    const is_stut = self.same_row(s, t) catch |err| {
        return try self.eval_error(err, line, "State comparison failed: ");
    };
    return record_matched_with_key(
        self,
        fid,
        pnode,
        t,
        @intCast(ai),
        oi,
        inv,
        inv_line,
        is_stut,
        key,
        slot_opt,
        hook,
    );
}

fn record_matched_checked(
    self: *Engine,
    parent: u32,
    pnode: StepNode,
    t: []const ValueId,
    act: i32,
    oi: u32,
    inv: u32,
    inv_line: u32,
    is_stutter: bool,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(parent < self.nodes.items.len);
    assert(t.len == self.n);
    const line = self.obs.items[oi].line;
    const key = self.find_matched_key(t) catch |err| {
        return try self.eval_error(err, line, "Fingerprint error: ");
    };
    const slot_opt = self.matched.get(key);
    return record_matched_with_key(
        self,
        parent,
        pnode,
        t,
        act,
        oi,
        inv,
        inv_line,
        is_stutter,
        key,
        slot_opt,
        hook,
    );
}

fn record_matched_with_key(
    self: *Engine,
    parent: u32,
    pnode: StepNode,
    t: []const ValueId,
    act: i32,
    oi: u32,
    inv: u32,
    inv_line: u32,
    is_stutter: bool,
    key: u64,
    slot_opt: ?trace_types.Slot,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(parent < self.nodes.items.len);
    assert(t.len == self.n);
    const line = self.obs.items[oi].line;
    const clean = inv == none_u32;
    const new_hidden = pnode.hidden_total;
    const new_stut = pnode.stutter_total + @intFromBool(is_stutter);
    const adm = self.check_slot_admission(slot_opt, clean, new_hidden, new_stut);
    if (adm == .limit) return try self.state_limit_error(line);
    const slot_pos: u32 = if (slot_opt) |ex| ex.pos else @intCast(self.next.items.len);
    if (adm == .accept) {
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
    }
    if (hook) |hk| {
        if (pnode.violated_inv == none_u32 and clean) {
            try hk.on_match_slot(hk.ctx, parent, slot_pos);
        }
    }
    return null;
}

fn seed_hidden_frontier(self: *Engine, line: u32) Error!?TraceResult {
    assert(line >= 1);
    assert(self.frontier.items.len <= self.nodes.items.len);
    self.layer_a.clearRetainingCapacity();
    self.layer_b.clearRetainingCapacity();
    self.visited.clearRetainingCapacity();
    for (self.frontier.items) |fid| {
        const clean = self.nodes.items[fid].violated_inv == none_u32;
        const k = self.find_visited_key(self.row(fid), clean) catch |err| {
            return try self.eval_error(err, line, "Hidden BFS fingerprint error: ");
        };
        if (!self.visited.contains(k)) {
            try self.visited.put(self.gpa, k, fid);
            try self.layer_a.append(self.gpa, fid);
        }
    }
    return null;
}

fn bridge_initial_hidden_vm(
    self: *Engine,
    vm: *VmExec,
    oi: u32,
    plan: []const trace_eval.ObsItem,
) Error!?TraceResult {
    assert(oi == 0);
    assert(self.opts.max_hidden_steps > 0);
    const line = self.obs.items[oi].line;
    if (try seed_hidden_frontier(self, line)) |err_res| return err_res;
    var hidden: u32 = 1;
    while (hidden <= self.opts.max_hidden_steps) : (hidden += 1) {
        self.layer_b.clearRetainingCapacity();
        for (self.layer_a.items) |uid| {
            if (try expand_hidden_only_vm(self, vm, uid, line)) |err_res| return err_res;
            self.env.reset_scratch();
        }
        if (self.layer_b.items.len == 0) break;
        if (try match_initial_plan(self, oi, self.layer_b.items, plan, true)) |err_res| {
            return err_res;
        }
        std.mem.swap(std.ArrayList(u32), &self.layer_a, &self.layer_b);
    }
    return null;
}

fn expand_hidden_only_vm(
    self: *Engine,
    vm: *VmExec,
    uid: u32,
    line: u32,
) Error!?TraceResult {
    assert(uid < self.nodes.items.len);
    assert(line >= 1);
    if (try eval_succs_vm(self, vm, uid, null, 0, line, "Hidden step Next failed: ")) |res| {
        return res;
    }
    const pnode = self.nodes.items[uid];
    const s = self.cur.items;
    const can_skip_clean = (!self.opts.check_invariants or self.env.compiled.parallel_safe) and
        pnode.violated_inv == none_u32;
    for (self.succ_acts.items, 0..) |ai, k| {
        const t = self.succ_rows.items[k * self.n ..][0..self.n];
        const allowed = trace_match.in_model_vm(self, vm, s, t) catch |err| {
            return try self.eval_error(err, line, "Hidden constraint check failed: ");
        };
        if (!allowed) continue;
        const ckey = self.find_visited_key(t, true) catch |err| {
            return try self.eval_error(err, line, "Hidden visited fingerprint failed: ");
        };
        const seen_clean_nid = self.visited.get(ckey);
        if (seen_clean_nid != null and (can_skip_clean or pnode.violated_inv != none_u32)) continue;
        var inv = pnode.violated_inv;
        var inv_line = pnode.violated_line;
        if (inv == none_u32) {
            inv = trace_match.first_violated_inv_vm_dirty(self, vm, t, ai) catch |err| {
                return try self.eval_error(err, line, "Hidden invariant check failed: ");
            };
            if (inv != none_u32) inv_line = line;
        }
        const is_stut = self.same_row(s, t) catch |err| {
            return try self.eval_error(err, line, "Hidden stutter comparison failed: ");
        };
        const hi: HiddenInfo = .{
            .ai = ai,
            .line = line,
            .inv = inv,
            .inv_line = inv_line,
            .is_stut = is_stut,
            .ckey = ckey,
            .seen_clean_nid = seen_clean_nid,
        };
        if (try push_hidden_checked(self, uid, pnode, t, hi, null)) |err_res| return err_res;
    }
    return null;
}

/// Single-pass fused direct + hidden BFS: each layer `0..max_hidden_steps-1` expands `Next`
/// once for both observation matching and hidden-frontier discovery; the final layer
/// `max_hidden_steps` runs action-hint pre-filtered matching only.
fn step_fused_hidden_vm(
    self: *Engine,
    vm: *VmExec,
    oi: u32,
    plan: []const trace_eval.ObsItem,
    filter: ActionFilter,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(self.opts.max_hidden_steps > 0);
    assert(oi < self.obs.items.len);
    const o = self.obs.items[oi];
    if (try seed_hidden_frontier(self, o.line)) |err_res| return err_res;
    var depth: u32 = 0;
    while (depth <= self.opts.max_hidden_steps) : (depth += 1) {
        if (depth < self.opts.max_hidden_steps) {
            self.layer_b.clearRetainingCapacity();
            for (self.layer_a.items) |uid| {
                if (try expand_fused_node_vm(self, vm, uid, oi, plan, filter, hook)) |err_res| {
                    return err_res;
                }
                self.env.reset_scratch();
            }
            if (depth == 0 and oi > 0 and o.action == none_u32 and o.args == none_u32) {
                if (try match_stutters_vm(self, vm, oi, plan, hook)) |err_res| return err_res;
            }
            if (self.layer_b.items.len == 0) break;
            std.mem.swap(std.ArrayList(u32), &self.layer_a, &self.layer_b);
        } else if (filter.acts == null or filter.acts.?.len > 0) {
            for (self.layer_a.items) |uid| {
                if (try expand_match_only_vm(self, vm, uid, oi, plan, filter, hook)) |err_res| {
                    return err_res;
                }
                self.env.reset_scratch();
            }
        }
    }
    return null;
}

fn match_stutters_vm(
    self: *Engine,
    vm: *VmExec,
    oi: u32,
    plan: []const trace_eval.ObsItem,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(oi > 0);
    assert(oi < self.obs.items.len);
    for (self.frontier.items) |fid| {
        if (try try_stutter_match_vm(self, vm, fid, oi, plan, hook)) |err_res| return err_res;
        self.env.reset_scratch();
    }
    return null;
}

const FusedStep = struct {
    uid: u32,
    pnode: StepNode,
    s: []const ValueId,
    t: []const ValueId,
    ai: u32,
    oi: u32,
    plan: []const trace_eval.ObsItem,
    filter: ActionFilter,
    hook: ?*const DagHook,
};

fn expand_fused_node_vm(
    self: *Engine,
    vm: *VmExec,
    uid: u32,
    oi: u32,
    plan: []const trace_eval.ObsItem,
    filter: ActionFilter,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(uid < self.nodes.items.len);
    assert(oi < self.obs.items.len);
    const o = self.obs.items[oi];
    if (try eval_succs_vm(self, vm, uid, null, 0, o.line, "Evaluating Next failed: ")) |res| {
        return res;
    }
    const pnode = self.nodes.items[uid];
    const s = self.cur.items;
    for (self.succ_acts.items, 0..) |ai, k| {
        const st: FusedStep = .{
            .uid = uid,
            .pnode = pnode,
            .s = s,
            .t = self.succ_rows.items[k * self.n ..][0..self.n],
            .ai = ai,
            .oi = oi,
            .plan = plan,
            .filter = filter,
            .hook = hook,
        };
        if (try process_fused_succ_vm(self, vm, st)) |res| return res;
    }
    return null;
}

fn fused_obs_matches(
    self: *Engine,
    ai: u32,
    o: Observation,
    plan: []const trace_eval.ObsItem,
    filter: ActionFilter,
    t: []const ValueId,
    matched_out: *bool,
) Error!?TraceResult {
    assert(ai < self.env.actions.items.len);
    assert(t.len == self.n);
    const act_ok = check_action_filter(self, ai, o, filter) catch |err| {
        return try self.eval_error(err, o.line, "Action hint evaluation failed: ");
    };
    if (!act_ok) {
        matched_out.* = false;
        return null;
    }
    matched_out.* = trace_match.obs_match_plan(self, plan, t) catch |err| {
        return try self.eval_error(err, o.line, "Observation match failed: ");
    };
    return null;
}

fn process_fused_succ_vm(self: *Engine, vm: *VmExec, st: FusedStep) Error!?TraceResult {
    assert(st.uid < self.nodes.items.len);
    assert(st.t.len == self.n);
    const o = self.obs.items[st.oi];
    const line = o.line;
    var obs_ok = false;
    if (try fused_obs_matches(self, st.ai, o, st.plan, st.filter, st.t, &obs_ok)) |res| return res;
    const allowed = trace_match.in_model_vm(self, vm, st.s, st.t) catch |err| {
        return try self.eval_error(err, line, "Constraint check failed: ");
    };
    if (!allowed) return null;
    const skip_ok = (!self.opts.check_invariants or self.env.compiled.parallel_safe) and
        st.pnode.violated_inv == none_u32;
    const ckey = self.find_visited_key(st.t, true) catch |err| {
        return try self.eval_error(err, line, "Hidden visited fingerprint failed: ");
    };
    const seen_clean = self.visited.get(ckey);
    if (!obs_ok and seen_clean != null and (skip_ok or st.pnode.violated_inv != none_u32)) {
        if (st.hook) |hk| {
            if (st.pnode.violated_inv == none_u32) {
                try hk.on_hidden_edge(hk.ctx, st.uid, seen_clean.?);
            }
        }
        return null;
    }
    var inv = st.pnode.violated_inv;
    var inv_line = st.pnode.violated_line;
    if (inv == none_u32 and !(seen_clean != null and skip_ok)) {
        inv = trace_match.first_violated_inv_vm_dirty(self, vm, st.t, st.ai) catch |err| {
            return try self.eval_error(err, line, "Invariant evaluation failed: ");
        };
        if (inv != none_u32) inv_line = line;
    }
    const is_stut = self.same_row(st.s, st.t) catch |err| {
        return try self.eval_error(err, line, "State comparison failed: ");
    };
    if (obs_ok) {
        if (try record_matched_checked(
            self,
            st.uid,
            st.pnode,
            st.t,
            @intCast(st.ai),
            st.oi,
            inv,
            inv_line,
            is_stut,
            st.hook,
        )) |err_res| return err_res;
    }
    const hi: HiddenInfo = .{
        .ai = st.ai,
        .line = line,
        .inv = inv,
        .inv_line = inv_line,
        .is_stut = is_stut,
        .ckey = ckey,
        .seen_clean_nid = seen_clean,
    };
    return push_hidden_checked(self, st.uid, st.pnode, st.t, hi, st.hook);
}

const HiddenInfo = struct {
    ai: u32,
    line: u32,
    inv: u32,
    inv_line: u32,
    is_stut: bool,
    ckey: u64,
    seen_clean_nid: ?u32,
};

fn push_hidden_checked(
    self: *Engine,
    uid: u32,
    pnode: StepNode,
    t: []const ValueId,
    hi: HiddenInfo,
    hook: ?*const DagHook,
) Error!?TraceResult {
    assert(uid < self.nodes.items.len);
    assert(t.len == self.n);
    const clean = hi.inv == none_u32;
    if (hi.seen_clean_nid) |existing_nid| {
        if (hook) |hk| {
            if (pnode.violated_inv == none_u32 and clean) {
                try hk.on_hidden_edge(hk.ctx, uid, existing_nid);
            }
        }
        return null;
    }
    const vkey = if (clean) hi.ckey else self.find_visited_key(t, false) catch |err| {
        return try self.eval_error(err, hi.line, "Hidden visited fingerprint failed: ");
    };
    if (!clean and self.visited.contains(vkey)) return null;
    if (self.visited.count() >= self.opts.hidden_state_limit) {
        return try make_error(
            self.gpa,
            .runtime_error,
            exit_runtime_error,
            hi.line,
            "Hidden-step BFS exceeded hidden_state_limit ({d}) at line {d}.",
            .{ self.opts.hidden_state_limit, hi.line },
        );
    }
    const nd: StepNode = .{
        .parent = uid,
        .act = @intCast(hi.ai),
        .obs_idx = none_u32,
        .hidden_total = pnode.hidden_total + 1,
        .stutter_total = pnode.stutter_total + @intFromBool(hi.is_stut),
        .is_stutter = hi.is_stut,
        .violated_inv = hi.inv,
        .violated_line = hi.inv_line,
    };
    const nid = self.add_node(t, nd) catch |err| {
        return try self.eval_error(err, hi.line, "Hidden state promotion failed: ");
    };
    try self.visited.put(self.gpa, vkey, nid);
    try self.layer_b.append(self.gpa, nid);
    if (hook) |hk| {
        if (pnode.violated_inv == none_u32 and clean) {
            try hk.on_hidden_edge(hk.ctx, uid, nid);
        }
    }
    return null;
}
