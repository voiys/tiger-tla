//! Iterative read/write-mask AST analyzer driving the POR dependence graph.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

const action_ops = @import("por_analyzer_action.zig");
const expr_ops = @import("por_analyzer_expr.zig");
const por_scope = @import("por_scope.zig");
const por_types = @import("por_types.zig");

const ActionMask = por_types.ActionMask;
const BranchFrame = por_types.BranchFrame;
const ScopeOps = por_scope.ScopeOps;
const SlotTable = por_types.SlotTable;
const VarDomain = por_types.VarDomain;
const WorkItem = por_types.WorkItem;
const empty_var_domains = por_types.empty_var_domains;
const max_bound_names = por_types.max_bound_names;
const max_branch_depth = por_types.max_branch_depth;
const max_por_vars = por_types.max_por_vars;
const max_walk_steps = por_types.max_walk_steps;
const max_work_items = por_types.max_work_items;

pub const Analyzer = struct {
    env: *ModelEnv,
    slots: *SlotTable,
    discover_only: bool,
    var_domains: *const [max_por_vars]VarDomain = &empty_var_domains,
    work: [max_work_items]WorkItem = undefined,
    wsp: usize = 0,
    bound: [max_bound_names]StrId = undefined,
    bound_is_thunk: [max_bound_names]bool = undefined,
    bound_dom: [max_bound_names]ValueId = undefined,
    bsp: usize = 0,
    branches: [max_branch_depth]BranchFrame = undefined,
    brsp: usize = 0,
    conj_touched: u64 = 0,
    conj_unchanged: u64 = 0,
    depth: u8 = 0,
    read_cur: u128 = 0,
    read_nxt: u128 = 0,
    write: u128 = 0,
    closed: bool = true,
    has_enabled: bool = false,
    has_fallible_op: bool = false,
    /// Set when a step that cannot return an error (shared `ScopeOps`) hit
    /// `error.OutOfMemory`; `run` turns it into the error on the next step boundary.
    oom_pending: bool = false,

    pub const bound_thunk = ScopeOps.bound_thunk;
    pub const is_bound = ScopeOps.is_bound;
    pub const resolve_var = ScopeOps.resolve_var;
    pub const as_primed_var = ScopeOps.as_primed_var;
    pub const step_except = ScopeOps.step_except;
    pub const push_bound_names = ScopeOps.push_bound_names;
    pub const step_quant = ScopeOps.step_quant;
    pub const step_single_bound = ScopeOps.step_single_bound;

    pub fn push(self: *Analyzer, w: WorkItem) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        if (self.wsp >= self.work.len) return self.mark_opaque();
        self.work[self.wsp] = w;
        self.wsp += 1;
    }

    pub fn mark_opaque(self: *Analyzer) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        self.closed = false;
    }

    pub fn run(
        env: *ModelEnv,
        slots: *SlotTable,
        root: NodeId,
        root_env: u32,
        is_action: bool,
        discover_only: bool,
        var_domains: *const [max_por_vars]VarDomain,
    ) error{OutOfMemory}!ActionMask {
        assert(root != invalid);
        assert(root_env < env.cells.items.len);
        var a: Analyzer = .{
            .env = env,
            .slots = slots,
            .discover_only = discover_only,
            .var_domains = var_domains,
        };
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.restore_err_len(err_len);
        a.push(.{
            .kind = if (is_action) .action else .expr,
            .node = root,
            .env = root_env,
        });
        var steps: u32 = 0;
        while (a.wsp > 0 and steps < max_walk_steps) : (steps += 1) {
            a.wsp -= 1;
            const w = a.work[a.wsp];
            switch (w.kind) {
                .pop_bound => a.bsp -= w.count,
                .pop_depth => a.depth -= 1,
                .branch_next => a.step_branch_next(),
                .branch_end => a.step_branch_end(),
                .unchanged => try a.step_unchanged(w.node, w.env),
                .action => try a.step_action(w.node, w.env),
                .expr => try a.step_expr(w.node, w.env, w.primed),
            }
            if (a.oom_pending) return error.OutOfMemory;
        }
        if (a.wsp > 0 or a.brsp > 0) a.closed = false;
        const all_vars: u64 = if (slots.n_vars == max_por_vars)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(slots.n_vars)) - 1;
        const total_write = a.write | a.read_nxt;
        const pure_stutter = is_action and a.closed and total_write == 0 and
            !a.has_fallible_op and a.conj_unchanged == all_vars;
        return .{
            .read = a.read_cur | a.read_nxt,
            .write = total_write,
            .closed = a.closed,
            .has_enabled = a.has_enabled,
            .pure_stutter = pure_stutter,
        };
    }

    pub fn begin_branch(self: *Analyzer) bool {
        assert(self.brsp <= self.branches.len);
        assert(self.wsp <= self.work.len);
        if (self.brsp >= self.branches.len or self.wsp + 1 >= self.work.len) {
            self.closed = false;
            return false;
        }
        self.branches[self.brsp] = .{
            .base = self.conj_touched,
            .merged = self.conj_touched,
            .unch_base = self.conj_unchanged,
            .unch_inter = std.math.maxInt(u64),
            .unch_first = true,
        };
        self.brsp += 1;
        self.push(.{ .kind = .branch_end });
        return true;
    }

    pub fn step_branch_next(self: *Analyzer) void {
        assert(self.brsp > 0);
        assert(self.brsp <= self.branches.len);
        const top = &self.branches[self.brsp - 1];
        top.merged |= self.conj_touched;
        self.conj_touched = top.base;
        if (top.unch_first) {
            top.unch_inter = self.conj_unchanged;
            top.unch_first = false;
        } else {
            top.unch_inter &= self.conj_unchanged;
        }
        self.conj_unchanged = top.unch_base;
    }

    pub fn step_branch_end(self: *Analyzer) void {
        assert(self.brsp > 0);
        assert(self.brsp <= self.branches.len);
        self.brsp -= 1;
        const top = self.branches[self.brsp];
        self.conj_touched = top.merged | self.conj_touched;
        self.conj_unchanged = if (top.unch_first)
            self.conj_unchanged
        else
            top.unch_inter & self.conj_unchanged;
    }

    pub fn bound_dom_of(self: *const Analyzer, name: StrId) ValueId {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return self.bound_dom[k];
        }
        return none;
    }

    pub fn bound_arg_domain(self: *const Analyzer, node: NodeId, env_id: u32) ValueId {
        assert(node != invalid);
        assert(env_id < self.env.cells.items.len);
        const e = self.env.node(node);
        if (e == .ident and e.ident.module_alias == invalid) {
            return self.bound_dom_of(e.ident.name);
        }
        return none;
    }

    pub fn push_bound_names_doms(
        self: *Analyzer,
        names: []const StrId,
        doms: []const ValueId,
    ) bool {
        assert(names.len == doms.len);
        assert(self.bsp <= self.bound.len);
        if (self.bsp + names.len > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.closed = false;
            return false;
        }
        for (names, doms) |nm, d| {
            self.bound[self.bsp] = nm;
            self.bound_is_thunk[self.bsp] = false;
            self.bound_dom[self.bsp] = d;
            self.bsp += 1;
        }
        self.push(.{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    pub fn mark_var_read(self: *Analyzer, vi: u32, primed: bool) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        const mask = self.slots.var_all_mask[vi];
        if (primed) self.read_nxt |= mask else self.read_cur |= mask;
    }

    pub fn mark_var_write(self: *Analyzer, vi: u32) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        self.write |= self.slots.var_all_mask[vi];
    }

    pub fn mark_var_full_rw(self: *Analyzer, vi: u32) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        const mask = self.slots.var_all_mask[vi];
        self.read_cur |= mask;
        self.write |= mask;
    }

    pub fn touch_nxt_var(self: *Analyzer, vi: u32) bool {
        assert(vi < self.slots.n_vars);
        assert(vi < max_por_vars);
        const bit = @as(u64, 1) << @intCast(vi);
        const overlap = (self.conj_touched & bit) != 0;
        self.conj_touched |= bit;
        return overlap;
    }

    pub fn read_key_slot(self: *Analyzer, vi: u32, kv: ValueId, primed: bool) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        if (self.discover_only) {
            self.slots.register_key(&self.env.pool, vi, kv);
            return;
        }
        const mask = self.slots.key_mask(&self.env.pool, vi, kv);
        if (primed) self.read_nxt |= mask else self.read_cur |= mask;
    }

    pub const step_unchanged = action_ops.step_unchanged;
    pub const step_action = action_ops.step_action;
    pub const step_action_case = action_ops.step_action_case;
    pub const step_action_op = action_ops.step_action_op;
    pub const step_action_eq = action_ops.step_action_eq;
    pub const step_var_except_write = action_ops.step_var_except_write;
    pub const record_except_head = action_ops.record_except_head;
    pub const try_expand_call = action_ops.try_expand_call;
    pub const step_expr = expr_ops.step_expr;
    pub const is_key_in_var_domain = expr_ops.is_key_in_var_domain;
    pub const is_fcn_apply_total = expr_ops.is_fcn_apply_total;
    pub const is_field_access_total = expr_ops.is_field_access_total;
    pub const step_fcn_apply = expr_ops.step_fcn_apply;
    pub const step_var_key_read = expr_ops.step_var_key_read;
    pub const step_field_access = expr_ops.step_field_access;
    pub const step_expr_op = expr_ops.step_expr_op;
    pub const step_let = expr_ops.step_let;
    pub const bound_dom_for_node = expr_ops.bound_dom_for_node;
    pub const step_ref = expr_ops.step_ref;
    pub const step_sym = expr_ops.step_sym;
    pub const step_def_sym = expr_ops.step_def_sym;
    pub const eval_const_key = expr_ops.eval_const_key;
    pub const expr_uses_bound = expr_ops.expr_uses_bound;
};
