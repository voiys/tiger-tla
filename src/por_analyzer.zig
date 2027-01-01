//! Iterative read/write-mask CoreIR analyzer driving the POR dependence graph.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const value = @import("value.zig");

const action_ops = @import("por_analyzer_action.zig");
const expr_ops = @import("por_analyzer_expr.zig");
const por_domains = @import("por_domains.zig");
const por_types = @import("por_types.zig");

const ActionMask = por_types.ActionMask;
const BoundEntry = por_types.BoundEntry;
const BranchFrame = por_types.BranchFrame;
const CoreModel = core_ir.CoreModel;
const EvalCtx = por_domains.EvalCtx;
const ExprId = core_ir.ExprId;
const SlotTable = por_types.SlotTable;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const VarDomain = por_types.VarDomain;
const WorkItem = por_types.WorkItem;
const empty_var_domains = por_types.empty_var_domains;
const invalid = core_ir.invalid_id;
const max_bound_names = por_types.max_bound_names;
const max_branch_depth = por_types.max_branch_depth;
const max_por_vars = por_types.max_por_vars;
const max_walk_steps = por_types.max_walk_steps;
const max_work_items = por_types.max_work_items;
const none = value.none;

pub const Analyzer = struct {
    ec: EvalCtx,
    slots: *SlotTable,
    analyzing_action: bool,
    discover_only: bool,
    var_domains: *const [max_por_vars]VarDomain = &empty_var_domains,
    work: [max_work_items]WorkItem = undefined,
    wsp: usize = 0,
    bound: [max_bound_names]BoundEntry = undefined,
    bsp: usize = 0,
    branches: [max_branch_depth]BranchFrame = undefined,
    brsp: usize = 0,
    conj_touched: u64 = 0,
    conj_unchanged: u64 = 0,
    depth: u8 = 0,
    read_cur: u128 = 0,
    read_nxt: u128 = 0,
    write: u128 = 0,
    append_write_vars: u64 = 0,
    write_other_vars: u64 = 0,
    mono_read_vars: u64 = 0,
    read_non_mono_vars: u64 = 0,
    append_const_count: u8 = 0,
    append_const_overflow: u64 = 0,
    append_consts: [por_types.max_append_consts]por_types.AppendConst = undefined,
    closed: bool = true,
    has_enabled: bool = false,
    has_fallible_op: bool = false,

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
        ec: EvalCtx,
        slots: *SlotTable,
        root: ExprId,
        is_action: bool,
        discover_only: bool,
        var_domains: *const [max_por_vars]VarDomain,
    ) error{OutOfMemory}!ActionMask {
        assert(root < ec.model.ir.tags.len);
        assert(ec.pool.consistent());
        var a: Analyzer = .{
            .ec = ec,
            .slots = slots,
            .analyzing_action = is_action,
            .discover_only = discover_only,
            .var_domains = var_domains,
        };
        const err_len = ec.pool.err_msg.items.len;
        defer ec.pool.restore_err_len(err_len);
        a.push(.{ .kind = if (is_action) .action else .expr, .expr = root });
        var steps: u32 = 0;
        while (a.wsp > 0 and steps < max_walk_steps) : (steps += 1) {
            a.wsp -= 1;
            const w = a.work[a.wsp];
            switch (w.kind) {
                .pop_bound => a.bsp -= w.count,
                .pop_depth => a.depth -= 1,
                .branch_next => a.step_branch_next(),
                .branch_end => a.step_branch_end(),
                .action => try a.step_action(w.expr),
                .expr => try a.step_expr(w.expr),
            }
        }
        if (a.wsp > 0 or a.brsp > 0) a.closed = false;
        const all_vars: u64 = if (slots.n_vars == max_por_vars)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(slots.n_vars)) - 1;
        const total_write = a.write | a.read_nxt;
        const pure_stutter = is_action and a.closed and total_write == 0 and
            !a.has_fallible_op and a.conj_unchanged == all_vars;
        const aw_vars = if (is_action and a.closed)
            a.append_write_vars & ~a.write_other_vars & ~a.read_non_mono_vars
        else
            0;
        const mr_vars = if (is_action and a.closed)
            a.mono_read_vars & ~a.read_non_mono_vars
        else
            0;
        const out: ActionMask = .{
            .read = a.read_cur | a.read_nxt,
            .write = total_write,
            .append_write = vars_bits_to_slot_mask(slots, aw_vars),
            .mono_read = vars_bits_to_slot_mask(slots, mr_vars),
            .unchanged = a.conj_unchanged,
            .closed = a.closed,
            .has_enabled = a.has_enabled,
            .pure_stutter = pure_stutter,
            .append_const_count = a.append_const_count,
            .append_const_overflow = a.append_const_overflow,
            .append_consts = a.append_consts,
        };
        return out;
    }

    fn vars_bits_to_slot_mask(slots: *const SlotTable, vbits: u64) u128 {
        assert(slots.n_vars >= 1);
        assert(slots.n_vars <= max_por_vars);
        var mask: u128 = 0;
        var vi: u32 = 0;
        while (vi < slots.n_vars) : (vi += 1) {
            if (((vbits >> @intCast(vi)) & 1) != 0) mask |= slots.var_all_mask[vi];
        }
        return mask;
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

    pub fn bound_entry_of(self: *const Analyzer, sym: SymId) ?BoundEntry {
        assert(sym != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k].sym == sym) return self.bound[k];
        }
        return null;
    }

    pub fn is_bound(self: *const Analyzer, sym: SymId) bool {
        assert(sym != invalid);
        assert(self.bsp <= self.bound.len);
        return self.bound_entry_of(sym) != null;
    }

    pub fn bound_dom_of(self: *const Analyzer, sym: SymId) ValueId {
        assert(sym != invalid);
        assert(self.bsp <= self.bound.len);
        if (self.bound_entry_of(sym)) |be| return be.dom;
        return none;
    }

    pub fn bound_arg_domain(self: *const Analyzer, id: ExprId) ValueId {
        const ir = &self.ec.model.ir;
        assert(id < ir.tags.len);
        assert(self.bsp <= self.bound.len);
        if (ir.tags[id] == .local_ref) return self.bound_dom_of(ir.a[id]);
        return none;
    }

    pub fn push_bound_one(self: *Analyzer, sym: SymId, dom: ValueId) bool {
        return self.push_bound_val(sym, dom, none);
    }

    pub fn push_bound_val(self: *Analyzer, sym: SymId, dom: ValueId, val: ValueId) bool {
        assert(sym != invalid);
        assert(self.bsp <= self.bound.len);
        if (self.bsp + 1 > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.closed = false;
            return false;
        }
        self.bound[self.bsp] = .{ .sym = sym, .dom = dom, .val = val };
        self.bsp += 1;
        self.push(.{ .kind = .pop_bound, .count = 1 });
        return true;
    }

    pub fn push_bound_many(
        self: *Analyzer,
        syms: []const SymId,
        doms: []const ValueId,
        vals: []const ValueId,
    ) bool {
        assert(syms.len == doms.len);
        assert(syms.len == vals.len);
        if (self.bsp + syms.len > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.closed = false;
            return false;
        }
        for (syms, doms, vals) |s, d, v| {
            self.bound[self.bsp] = .{ .sym = s, .dom = d, .val = v };
            self.bsp += 1;
        }
        self.push(.{ .kind = .pop_bound, .count = @intCast(syms.len) });
        return true;
    }

    pub fn mark_var_read(self: *Analyzer, vi: u32, primed: bool) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        const mask = self.slots.var_all_mask[vi];
        self.read_non_mono_vars |= @as(u64, 1) << @intCast(vi);
        if (primed) self.read_nxt |= mask else self.read_cur |= mask;
    }

    pub fn mark_var_mono_read(self: *Analyzer, vi: u32) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        self.read_cur |= self.slots.var_all_mask[vi];
        self.mono_read_vars |= @as(u64, 1) << @intCast(vi);
    }

    pub fn mark_var_write(self: *Analyzer, vi: u32) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        self.write |= self.slots.var_all_mask[vi];
        self.write_other_vars |= @as(u64, 1) << @intCast(vi);
    }

    pub fn mark_var_append_write(self: *Analyzer, vi: u32, const_set: ?ValueId) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        const mask = self.slots.var_all_mask[vi];
        const bit = @as(u64, 1) << @intCast(vi);
        self.write |= mask;
        self.read_cur |= mask;
        self.append_write_vars |= bit;
        if (const_set) |sv| {
            if (self.append_const_count < por_types.max_append_consts) {
                self.append_consts[self.append_const_count] = .{
                    .var_idx = @intCast(vi),
                    .elem_set = sv,
                };
                self.append_const_count += 1;
            } else {
                self.append_const_overflow |= bit;
            }
        } else {
            self.append_const_overflow |= bit;
        }
    }

    pub fn mark_var_full_rw(self: *Analyzer, vi: u32) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        const mask = self.slots.var_all_mask[vi];
        const bit = @as(u64, 1) << @intCast(vi);
        self.read_cur |= mask;
        self.write |= mask;
        self.write_other_vars |= bit;
        self.read_non_mono_vars |= bit;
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
        self.read_non_mono_vars |= @as(u64, 1) << @intCast(vi);
        if (self.discover_only) {
            self.slots.register_key(self.ec.pool, vi, kv);
            return;
        }
        const mask = self.slots.key_mask(self.ec.pool, vi, kv);
        if (primed) self.read_nxt |= mask else self.read_cur |= mask;
    }

    pub fn model_ptr(self: *const Analyzer) *const CoreModel {
        assert(self.ec.model.var_count >= 1);
        assert(self.ec.pool.consistent());
        return self.ec.model;
    }

    pub const step_action = action_ops.step_action;
    pub const step_action_op = action_ops.step_action_op;
    pub const step_action_eq = action_ops.step_action_eq;
    pub const step_var_except_write = action_ops.step_var_except_write;
    pub const record_except_head = action_ops.record_except_head;
    pub const step_expr = expr_ops.step_expr;
    pub const is_key_in_var_domain = expr_ops.is_key_in_var_domain;
    pub const is_fcn_apply_total = expr_ops.is_fcn_apply_total;
    pub const is_field_access_total = expr_ops.is_field_access_total;
    pub const step_fcn_apply = expr_ops.step_fcn_apply;
    pub const step_var_key_read = expr_ops.step_var_key_read;
    pub const step_field_access = expr_ops.step_field_access;
    pub const step_expr_op = expr_ops.step_expr_op;
    pub const step_let = expr_ops.step_let;
    pub const step_op_call = expr_ops.step_op_call;
    pub const eval_const_key = expr_ops.eval_const_key;
    pub const expr_uses_bound = expr_ops.expr_uses_bound;
};
