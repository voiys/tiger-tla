//! Shared compiled `general_ir.VmExec` helpers, pre-indexed observation plans,
//! and action-hint pre-filtering for `trace`, `conform`, and `observe`.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const json_doc = @import("json_doc.zig");
const json_match = @import("json_match.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const JsonDoc = json_doc.JsonDoc;
const ModelEnv = eval.ModelEnv;
const ValueId = value.ValueId;
const VmExec = general_ir.VmExec;
const none_u32: u32 = std.math.maxInt(u32);

pub const ObsItem = struct {
    var_idx: u32,
    node: u32,
    is_model_str: bool = false,
};

/// Returns the inner string node id when `j` is `{"$model": "..."}`, else null.
pub inline fn model_str_node(doc: *const JsonDoc, j: u32) ?u32 {
    assert(j < doc.nodes.items.len);
    const jn = doc.node(j);
    assert(jn.end >= jn.start);
    if (jn.kind != .obj or doc.entry_count(j) != 1) return null;
    const m = doc.get(j, "$model") orelse return null;
    return if (doc.node(m).kind == .str) m else null;
}

/// Returns true if JSON node `j` can be matched cheaply without container traversal.
pub fn is_fast_scalar_node(doc: *const JsonDoc, j: u32, allow_model_tag: bool) bool {
    assert(j < doc.nodes.items.len);
    const jn = doc.node(j);
    assert(jn.end >= jn.start);
    return switch (jn.kind) {
        .bool, .int, .str, .null, .num => true,
        .arr => false,
        .obj => allow_model_tag and model_str_node(doc, j) != null,
    };
}

/// Builds a compact observed-variable list for one observation, placing cheap scalars
/// before compound containers so mismatches reject on the first scalar comparison.
pub fn build_obs_plan(
    gpa: Allocator,
    doc: *const JsonDoc,
    obs_vals: []const u32,
    allow_model_tag: bool,
    out: *std.ArrayList(ObsItem),
) error{OutOfMemory}!void {
    assert(obs_vals.len <= std.math.maxInt(u16));
    assert(doc.nodes.items.len < none_u32);
    out.clearRetainingCapacity();
    for (obs_vals, 0..) |j, vi| {
        if (j == none_u32) continue;
        if (allow_model_tag) {
            if (model_str_node(doc, j)) |ms| {
                try out.append(gpa, .{ .var_idx = @intCast(vi), .node = ms, .is_model_str = true });
                continue;
            }
        }
        if (is_fast_scalar_node(doc, j, allow_model_tag)) {
            try out.append(gpa, .{ .var_idx = @intCast(vi), .node = j });
        }
    }
    for (obs_vals, 0..) |j, vi| {
        if (j == none_u32) continue;
        if (!is_fast_scalar_node(doc, j, allow_model_tag)) {
            try out.append(gpa, .{ .var_idx = @intCast(vi), .node = j });
        }
    }
    assert(out.items.len <= obs_vals.len);
}

/// Matches a single `ObsItem` against value `v` with zero container/stack overhead for
/// primitives and `{"$model": "..."}` tags.
pub inline fn match_obs_item(
    core: *json_match.Core,
    item: ObsItem,
    v: ValueId,
    obj_ctx: anytype,
) value.Error!bool {
    assert(v != value.none);
    assert(item.node < core.doc.nodes.items.len);
    if (item.is_model_str) {
        return core.pool.tag(v) == .model_v and
            std.mem.eql(u8, core.pool.text_of(v), core.doc.str(item.node));
    }
    return core.matches_inline(item.node, v, obj_ctx);
}

/// Computes the bitmask of observed scalar variables (`vi < 64`) in `plan` that currently
/// mismatch `cur`. Any pure-total closed action whose `(write_mask | read_nxt_mask)` omits
/// a bit in this mask cannot possibly produce a state matching `plan`.
pub fn scalar_mismatch_mask(
    doc: *const JsonDoc,
    pool: *const value.ValuePool,
    plan: []const ObsItem,
    cur: []const ValueId,
) u64 {
    assert(pool.consistent());
    assert(plan.len <= cur.len);
    var mask: u64 = 0;
    for (plan) |item| {
        if (item.var_idx >= 64) continue;
        const v = cur[item.var_idx];
        const ok: bool = if (item.is_model_str)
            pool.tag(v) == .model_v and std.mem.eql(u8, pool.text_of(v), doc.str(item.node))
        else
            (json_match.Core.matches_scalar(doc, pool, item.node, v) orelse break);
        if (!ok) mask |= (@as(u64, 1) << @intCast(item.var_idx));
    }
    return mask;
}

/// Collects every action index whose interned name equals `action_name` in O(|actions|).
pub fn collect_name_filtered_acts(
    gpa: Allocator,
    env: *const ModelEnv,
    action_name: []const u8,
    out: *std.ArrayList(u32),
) error{OutOfMemory}!void {
    assert(env.frozen);
    assert(action_name.len <= std.math.maxInt(u32));
    out.clearRetainingCapacity();
    const want_sid = env.strings.lookup(action_name) orelse return;
    for (env.actions.items, 0..) |a, ai| {
        if (a.name == want_sid) try out.append(gpa, @intCast(ai));
    }
    assert(out.items.len <= env.actions.items.len);
}

/// Evaluates one action `ai` on `cur` using `general_ir.VmExec` (with dispatch filter and
/// guard short-circuit), falling back cleanly to `env.eval_next_one` on uncompiled ops or
/// VM errors so exact TLC error diagnostics are preserved.
pub fn expand_action_vm(
    vm: *VmExec,
    env: *ModelEnv,
    ai: u32,
    cur: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    assert(env.frozen);
    assert(ai < env.actions.items.len);
    const n = env.var_count();
    assert(cur.len == n);
    const cm = &env.compiled;
    if (n <= general_ir.max_mask_vars and cm.actions.len == env.actions.items.len) {
        const ca = cm.actions[ai];
        if (ca.index_var != general_ir.invalid_u16) {
            if (try VmExec.dispatch_skip(ca, &env.pool, cur)) return;
        }
        const err_len = env.pool.err_msg.items.len;
        if (ca.fast_body_entry != general_ir.invalid_pc) {
            const ar = try vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                cur,
                n,
                rows,
                acts,
                ai,
            );
            if (ar == .done) return;
            env.pool.restore_err_len(err_len);
        } else if (ca.guard_entry != general_ir.invalid_pc) {
            const gr = try vm.eval_bool(cm, ca.guard_entry, env, cur, null);
            if (gr == .ok and !gr.ok) return;
            if (gr != .ok) env.pool.restore_err_len(err_len);
        }
    }
    return env.eval_next_one(ai, cur, rows, acts);
}

/// Evaluates either all spec actions (`allowed_acts == null`) or only the pre-filtered
/// subset `allowed_acts.?` from `cur`, skipping any pure-total closed action that cannot
/// modify all variables in `req_write_mask` (when non-zero).
pub fn expand_actions_vm(
    vm: *VmExec,
    env: *ModelEnv,
    allowed_acts: ?[]const u32,
    req_write_mask: u64,
    cur: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    assert(env.frozen);
    assert(cur.len == env.var_count());
    const cm = &env.compiled;
    const can_prune = req_write_mask != 0 and
        cm.parallel_safe and
        cm.actions.len == env.actions.items.len and
        cur.len <= general_ir.max_mask_vars;
    if (allowed_acts) |subset| {
        for (subset) |ai| {
            if (can_prune and action_cannot_fix(cm.actions[ai], req_write_mask)) continue;
            try expand_action_vm(vm, env, ai, cur, rows, acts);
        }
        return;
    }
    for (0..env.actions.items.len) |ai| {
        if (can_prune and action_cannot_fix(cm.actions[ai], req_write_mask)) continue;
        try expand_action_vm(vm, env, @intCast(ai), cur, rows, acts);
    }
}

inline fn action_cannot_fix(ca: general_ir.CompiledAction, req_write_mask: u64) bool {
    assert(req_write_mask != 0);
    if (!ca.masks_closed or !ca.is_pure_total) return false;
    const mod = ca.write_mask | ca.read_nxt_mask;
    assert(ca.action_id <= std.math.maxInt(u32));
    return (req_write_mask & ~mod) != 0;
}

/// Evaluates predicate `p` via compiled bytecode when available, falling back to the AST
/// evaluator on uncompiled constructs or errors (preserving exact TLC error text).
pub fn eval_pred_vm(
    vm: *VmExec,
    env: *ModelEnv,
    p: eval.Pred,
    compiled: []const general_ir.CompiledPred,
    idx: usize,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(env.frozen);
    assert(cur.len == env.var_count());
    if (cur.len <= general_ir.max_mask_vars and idx < compiled.len) {
        const cp = compiled[idx];
        if (cp.entry != general_ir.invalid_pc and cp.source_node == p.node) {
            const err_len = env.pool.err_msg.items.len;
            const res = try vm.eval_bool(&env.compiled, cp.entry, env, cur, nxt);
            switch (res) {
                .ok => |b| return b,
                .fallback, .eval_failed => env.pool.restore_err_len(err_len),
            }
        }
    }
    return env.eval_pred(p, cur, nxt);
}

/// Returns `true` iff every predicate in `preds` holds on `(cur, nxt)`.
pub fn all_preds_vm(
    vm: *VmExec,
    env: *ModelEnv,
    preds: []const eval.Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(env.frozen);
    assert(cur.len == env.var_count());
    for (preds, 0..) |p, idx| {
        if (!try eval_pred_vm(vm, env, p, compiled, idx, cur, nxt)) return false;
    }
    return true;
}

/// Returns the 0-based index of the first predicate in `preds` that evaluates to false,
/// or `std.math.maxInt(u32)` when all hold. When `dirty_mask != maxInt(u64)`, skips pure
/// closed state invariants whose `read_cur_mask` is disjoint from `dirty_mask`.
pub fn first_false_pred_vm(
    vm: *VmExec,
    env: *ModelEnv,
    preds: []const eval.Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    dirty_mask: u64,
) value.Error!u32 {
    assert(env.frozen);
    assert(cur.len == env.var_count());
    const skip_clean = nxt == null and dirty_mask != std.math.maxInt(u64);
    for (preds, 0..) |p, idx| {
        if (skip_clean and idx < compiled.len) {
            const cp = compiled[idx];
            if (cp.source_node == p.node and cp.masks_closed and cp.is_pure_total and
                (dirty_mask & cp.read_cur_mask) == 0) continue;
        }
        if (!try eval_pred_vm(vm, env, p, compiled, idx, cur, nxt)) return @intCast(idx);
    }
    return none_u32;
}

/// Returns the conservative modified-variable bitmask of action `ai` (or all-ones if unclosed).
pub inline fn action_dirty_mask(env: *const ModelEnv, ai: u32) u64 {
    assert(env.frozen);
    assert(ai < env.actions.items.len);
    const cm = &env.compiled;
    if (!cm.parallel_safe or cm.actions.len != env.actions.items.len or
        env.var_count() > general_ir.max_mask_vars)
    {
        return std.math.maxInt(u64);
    }
    const ca = cm.actions[ai];
    if (!ca.masks_closed) return std.math.maxInt(u64);
    return ca.write_mask | ca.read_nxt_mask;
}

/// Invalidates VM memo tables safely after an evaluator snapshot restore / session reset.
pub fn reset_vm_memos(vm: *VmExec) void {
    assert(vm.nxt_buf[0] == value.none);
    vm.rec_memo_model = null;
    vm.inv_memo_model = null;
    vm.rec_memo_perm = null;
    vm.inv_memo_perm = null;
    @memset(&vm.rec0_mru, .{ .{}, .{} });
    assert(vm.rec_memo_model == null);
}

/// Allocates and zero-initializes a heap-resident `VmExec` (WASM-stack safe).
pub fn create_vm(gpa: Allocator) error{OutOfMemory}!*VmExec {
    const vm = try gpa.create(VmExec);
    vm.* = .{};
    assert(vm.nxt_buf[0] == value.none);
    assert(vm.rec_memo_model == null);
    return vm;
}

/// Releases all internal VM memos and frees `vm`.
pub fn destroy_vm(gpa: Allocator, pool_gpa: Allocator, vm: *VmExec) void {
    assert(vm.nxt_buf[0] == value.none);
    vm.deinit(pool_gpa);
    assert(vm.rec_memo.len == 0);
    gpa.destroy(vm);
}

/// Reusable VM + pre-indexed observation scratch state owned by `conform.Engine`.
pub const ConformFast = struct {
    vm: *VmExec,
    obs_plan: std.ArrayList(ObsItem) = .empty,
    allowed_acts: std.ArrayList(u32) = .empty,
    fast_obj: json_match.FastConformObj = .{},

    pub fn init(gpa: Allocator) error{OutOfMemory}!ConformFast {
        const vm = try create_vm(gpa);
        assert(vm.nxt_buf[0] == value.none);
        assert(vm.inv_memo_model == null);
        return .{ .vm = vm };
    }

    pub fn deinit(self: *ConformFast, gpa: Allocator, pool_gpa: Allocator) void {
        assert(self.obs_plan.items.len <= self.obs_plan.capacity);
        assert(self.allowed_acts.items.len <= self.allowed_acts.capacity);
        self.obs_plan.deinit(gpa);
        self.allowed_acts.deinit(gpa);
        self.fast_obj.deinit(gpa);
        destroy_vm(gpa, pool_gpa, self.vm);
    }

    pub fn prepare_obs(
        self: *ConformFast,
        gpa: Allocator,
        env: *const ModelEnv,
        doc: *const JsonDoc,
        obs_vals: []const u32,
        action_node: u32,
    ) error{OutOfMemory}!void {
        assert(env.frozen);
        assert(obs_vals.len == env.var_count());
        try build_obs_plan(gpa, doc, obs_vals, false, &self.obs_plan);
        if (action_node != none_u32) {
            try collect_name_filtered_acts(gpa, env, doc.str(action_node), &self.allowed_acts);
        }
    }

    pub fn match_obs(
        self: *ConformFast,
        core: *json_match.Core,
        r: []const ValueId,
    ) value.Error!bool {
        assert(core.stack.items.len == 0);
        assert(self.obs_plan.items.len <= r.len);
        for (self.obs_plan.items) |item| {
            if (!try match_obs_item(core, item, r[item.var_idx], &self.fast_obj)) return false;
        }
        return true;
    }

    pub fn expand_obs(
        self: *ConformFast,
        env: *ModelEnv,
        doc: *const JsonDoc,
        action_node: u32,
        cur: []const ValueId,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
    ) value.Error!void {
        assert(env.frozen);
        assert(cur.len == env.var_count());
        const flt: ?[]const u32 = if (action_node != none_u32) self.allowed_acts.items else null;
        if (flt != null and flt.?.len == 0) return;
        const req_mask = scalar_mismatch_mask(doc, &env.pool, self.obs_plan.items, cur);
        return expand_actions_vm(self.vm, env, flt, req_mask, cur, rows, acts);
    }
};
