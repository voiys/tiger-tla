//! Action roots, flat branch compilation and predicate lists for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const value = @import("value.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const assign_mod = @import("gpu_lower_assign.zig");
const ctx_mod = @import("gpu_lower_ctx.zig");
const rules = @import("gpu_lower_rules.zig");
const split_mod = @import("gpu_lower_split.zig");
const static_mod = @import("gpu_lower_static.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = intern.invalid_id;
const ExtCompiler = lower.ExtCompiler;
const ActionBranch = lower_types.ActionBranch;
const ActionTerm = lower_types.ActionTerm;
const DomId = lower_types.DomId;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const JuncState = lower_types.JuncState;
const Place = lower_types.Place;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const max_work = lower_types.max_work;
const BranchWork = std.ArrayList(ActionBranch);
const ExprWork = std.ArrayList(ExprTask);
const IntBound = ctx_mod.IntBound;
const IntBoundKind = ctx_mod.IntBoundKind;
const max_branches = ctx_mod.max_branches;
const max_items = lower.max_items;
const max_subset_elems = lower.max_subset_elems;
const max_total_branches = lower.max_total_branches;
const max_total_ops = lower.max_total_ops;
const BareCaseScan = static_mod.BareCaseScan;
const PrimeScan = static_mod.PrimeScan;
const term_any = static_mod.term_any;

const tape_may_error = ExtCompiler.tape_may_error;

pub fn compile_all_actions(self: *ExtCompiler) Err!void {
    var aid: u32 = 0;
    for (self.ctx.model.groups) |g| {
        if (g.kind != .action) continue;
        try self.compile_action_root(.{ .node = g.root, .env = 0 }, aid);
        aid += 1;
    }
    assert(aid > 0);
    if (self.actions.items.len == 0) {
        self.begin_tape();
        try self.emit(.{ .push = 0 });
        try self.emit(.guard_bail_if_false);
        try self.emit(.emit_state);
        try self.actions.append(self.ctx.gpa, .{
            .ops = self.end_tape(),
            .action_id = 0,
            .inv_mask = 0,
        });
    }
    assert(self.actions.items.len > 0);
}

pub fn compile_action_root(self: *ExtCompiler, root: Term, action_id: u32) Err!void {
    assert(root.node < self.ctx.node_count());
    var work: BranchWork = .empty;
    defer work.deinit(self.ctx.gpa);
    const init_t = try self.ctx.gpa.alloc(ActionTerm, 1);
    init_t[0] = .{ .term = root };
    try work.append(self.ctx.gpa, .{ .terms = init_t, .action_id = action_id });
    var emitted: u32 = 0;
    var steps: u32 = 0;
    while (work.pop()) |br| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        if (try self.split_branch(br, &work)) continue;
        emitted += 1;
        if (emitted > max_branches or self.actions.items.len >= max_total_branches) {
            self.decline_reason = "JIT lowering budget exceeded (action branch count)";
            return error.Bail;
        }
        if (self.ops.items.len >= max_total_ops) {
            self.decline_reason = "JIT lowering budget exceeded (IR op count)";
            return error.Bail;
        }
        if (self.host_regions.items.len > 0 and !self.host_region_budget_ok()) return error.Bail;
        try self.compile_flat_branch(br);
        if (self.host_regions.items.len > 0 and !self.host_region_budget_ok()) return error.Bail;
        if (self.ops.items.len > max_total_ops) {
            self.decline_reason = "JIT lowering budget exceeded (IR op count)";
            return error.Bail;
        }
    }
    assert(steps > 0);
}

pub fn flatten_action_terms(
    self: *ExtCompiler,
    src: []const ActionTerm,
    out: *std.ArrayList(ActionTerm),
) Err!void {
    assert(src.len > 0);
    var tmp: std.ArrayList(Term) = .empty;
    defer tmp.deinit(self.ctx.gpa);
    for (src) |at| {
        if (at.negated or at.no_weight or at.is_bail or at.assign_const != null) {
            try out.append(self.ctx.gpa, at);
        } else {
            tmp.clearRetainingCapacity();
            try self.ctx.flatten_conj(at.term, &tmp);
            for (tmp.items) |t| try out.append(self.ctx.gpa, .{ .term = t });
        }
    }
    assert(out.items.len > 0);
}

pub fn remove_at(gpa: Allocator, src: []const ActionTerm, idx: usize) Err![]const ActionTerm {
    assert(idx < src.len);
    assert(src.len > 1);
    const out = try gpa.alloc(ActionTerm, src.len - 1);
    @memcpy(out[0..idx], src[0..idx]);
    @memcpy(out[idx..], src[idx + 1 ..]);
    return out;
}

pub fn replace_at(
    gpa: Allocator,
    src: []const ActionTerm,
    idx: usize,
    repl: ActionTerm,
) Allocator.Error![]const ActionTerm {
    assert(idx < src.len);
    const out = try gpa.dupe(ActionTerm, src);
    out[idx] = repl;
    assert(out.len == src.len);
    return out;
}

pub fn splice2_at(
    gpa: Allocator,
    src: []const ActionTerm,
    idx: usize,
    a: ActionTerm,
    b: ActionTerm,
) Allocator.Error![]const ActionTerm {
    assert(idx < src.len);
    const out = try gpa.alloc(ActionTerm, src.len + 1);
    @memcpy(out[0..idx], src[0..idx]);
    out[idx] = a;
    out[idx + 1] = b;
    @memcpy(out[idx + 2 ..], src[idx + 1 ..]);
    assert(out.len == src.len + 1);
    return out;
}

pub fn branch_is_unsat(self: *ExtCompiler, flat: []const ActionTerm) Err!bool {
    assert(flat.len > 0);
    const BoundEntry = struct { off: u16, lo: i64, hi: i64 };
    var entries: [16]BoundEntry = undefined;
    var count: usize = 0;
    for (flat) |at| {
        if (at.is_bail) break;
        if (at.assign_const != null) continue;
        if (try self.has_bare_case(at.term)) break;
        const c = (try self.extract_int_bound(at)) orelse continue;
        var slot: ?usize = null;
        for (entries[0..count], 0..) |e, i| {
            if (e.off == c.off) {
                slot = i;
                break;
            }
        }
        const idx = slot orelse blk: {
            if (count >= entries.len) continue;
            entries[count] = .{ .off = c.off, .lo = c.dom_lo, .hi = c.dom_hi };
            count += 1;
            break :blk count - 1;
        };
        apply_int_bound(&entries[idx].lo, &entries[idx].hi, c.kind, c.val);
        if (entries[idx].lo > entries[idx].hi) return true;
    }
    assert(count <= entries.len);
    return false;
}

pub fn extract_int_bound(self: *ExtCompiler, at: ActionTerm) Err!?IntBound {
    assert(at.term.node < self.ctx.node_count());
    const n = self.ctx.expr(at.term);
    if (n != .op) return null;
    const xs = n.op.args;
    if (xs.len != 2) return null;
    const raw_k: IntBoundKind = switch (n.op.kind) {
        .eq => .eq,
        .ne => .ne,
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        else => return null,
    };
    const lt = at.term.with(xs[0]);
    const rt = at.term.with(xs[1]);
    var pl_opt: ?Place = null;
    var cv_opt: ?Id = null;
    var swapped = false;
    if (try self.ctx.eval_const(rt)) |rv| {
        pl_opt = try self.resolve_place(lt);
        cv_opt = rv;
    } else if (try self.ctx.eval_const(lt)) |lv| {
        pl_opt = try self.resolve_place(rt);
        cv_opt = lv;
        swapped = true;
    }
    const pl = pl_opt orelse return null;
    const cv = cv_opt orelse return null;
    if (pl.source != .current) return null;
    const dnode = self.pool.nodes.items[pl.dom];
    if (dnode.kind != .integer) return null;
    if (self.ctx.pool.tag(cv) != .int_v) return null;
    var k: IntBoundKind = if (swapped) switch (raw_k) {
        .eq => .eq,
        .ne => .ne,
        .lt => .gt,
        .le => .ge,
        .gt => .lt,
        .ge => .le,
    } else raw_k;
    if (at.negated) {
        k = switch (k) {
            .eq => .ne,
            .ne => .eq,
            .lt => .ge,
            .le => .gt,
            .gt => .le,
            .ge => .lt,
        };
    }
    assert(dnode.kind.integer.lo <= dnode.kind.integer.hi);
    return .{
        .off = pl.off,
        .dom_lo = dnode.kind.integer.lo,
        .dom_hi = dnode.kind.integer.hi,
        .kind = k,
        .val = self.ctx.pool.int_of(cv),
    };
}

pub fn apply_int_bound(lo: *i64, hi: *i64, kind: IntBoundKind, v: i64) void {
    assert(@intFromPtr(lo) != @intFromPtr(hi));
    switch (kind) {
        .eq => {
            lo.* = @max(lo.*, v);
            hi.* = @min(hi.*, v);
        },
        .ne => {
            if (v == lo.*) lo.* += 1;
            if (v == hi.*) hi.* -= 1;
        },
        .lt => hi.* = @min(hi.*, v - 1),
        .le => hi.* = @min(hi.*, v),
        .gt => lo.* = @max(lo.*, v + 1),
        .ge => lo.* = @max(lo.*, v),
    }
    assert(@backingInt(kind) <= 5);
}

pub fn has_prime_in_term(self: *ExtCompiler, root: Term) Err!bool {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    var scan: PrimeScan = .{};
    return term_any(
        self.ctx,
        root,
        .{ .max_steps = 4096, .skip_unexpandable = true },
        PrimeScan,
        &scan,
    );
}

pub fn has_bare_case(self: *ExtCompiler, root: Term) Err!bool {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    var scan: BareCaseScan = .{};
    return term_any(self.ctx, root, .{ .max_steps = 4096 }, BareCaseScan, &scan);
}

pub fn tape_has_bail(self: *const ExtCompiler) bool {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.ops.items.len <= self.ops.capacity);
    for (self.ops.items[self.tape_start..]) |op| {
        if (op == .bail) return true;
    }
    return false;
}

pub fn emit_branch_bit_guards(self: *ExtCompiler, br: ActionBranch) Err!void {
    assert(br.terms.len > 0);
    assert(self.tape_start <= self.ops.items.len);
    for (br.guard_bits) |bit| {
        try self.emit(.{ .read_bit = bit });
        try self.emit(.guard_bail_if_false);
    }
    for (br.guard_any_bits) |bits| {
        assert(bits.len > 0);
        for (bits, 0..) |bit, bi| {
            try self.emit(.{ .read_bit = bit });
            if (bi > 0) try self.emit(.set_union);
        }
        try self.emit(.guard_bail_if_false);
    }
}

pub fn finish_unsat_branch(self: *ExtCompiler, action_id: u32, mult_slot: ?u4) Err!void {
    if (!self.tape_has_bail()) {
        self.ops.shrinkRetainingCapacity(self.tape_start);
        return;
    }
    try self.emit(.{ .push = 0 });
    try self.emit(.guard_bail_if_false);
    try self.finish_flat_branch(action_id, mult_slot);
}

pub fn compile_flat_branch(self: *ExtCompiler, br: ActionBranch) Err!void {
    assert(br.terms.len > 0);
    assert(br.action_id < self.ctx.model.groups.len);
    var flat: std.ArrayList(ActionTerm) = .empty;
    try self.flatten_action_terms(br.terms, &flat);
    const save_binds = self.binds.items.len;
    const save_loc = self.next_local;
    defer {
        self.binds.shrinkRetainingCapacity(save_binds);
        self.next_local = save_loc;
    }
    try self.binds.appendSlice(self.ctx.gpa, br.sym_binds);

    self.begin_tape();
    try self.emit_branch_bit_guards(br);
    var ordered: std.ArrayList(ActionTerm) = .empty;
    const all_vars_mask = ir.mask64(@intCast(self.vars.len));
    var assigned_so_far: u64 = 0;
    var ordered_bare_case = false;
    var mult_slot: ?u4 = null;
    for (flat.items) |at| {
        if (at.is_bail) {
            try self.compile_ordered_terms(ordered.items);
            try self.emit(.bail);
            try self.finish_flat_branch(br.action_id, mult_slot);
            return;
        }
        const tm = at.term;
        if (at.assign_const) |ac| {
            assigned_so_far |= @as(u64, 1) << @intCast(ac.var_idx);
            try ordered.append(self.ctx.gpa, at);
        } else if (!at.negated and try self.is_assignment_term(tm)) {
            if (try self.has_bare_case(tm)) ordered_bare_case = true;
            assigned_so_far |= try self.assigned_vars_mask(tm);
            try ordered.append(self.ctx.gpa, at);
        } else if (!at.negated and !at.no_weight and self.ctx.expr(tm) == .if_expr and
            (try split_mod.inline_action_if_mask(self, tm)) != null)
        {
            assigned_so_far |= (try split_mod.inline_action_if_mask(self, tm)).?;
            try ordered.append(self.ctx.gpa, at);
        } else if (try self.has_prime_in_term(tm)) {
            if (try self.has_bare_case(tm)) ordered_bare_case = true;
            try ordered.append(self.ctx.gpa, at);
        } else {
            if (ordered_bare_case) return error.Bail;
            if (try self.eval_static_filter(tm)) |res| {
                if (res != at.negated) continue;
                try self.finish_unsat_branch(br.action_id, mult_slot);
                return;
            }
            if (!at.negated and !at.no_weight and assigned_so_far != all_vars_mask and
                try self.has_positive_exists(tm))
            {
                try self.compile_weighted_guard(tm, &mult_slot);
            } else {
                try self.compile_bool_expr(tm);
                if (at.negated) try self.emit(.bool_not);
                try self.emit(.guard_bail_if_false);
            }
        }
    }
    try self.compile_ordered_terms(ordered.items);
    try self.finish_flat_branch(br.action_id, mult_slot);
}

fn compile_inline_action_if(
    self: *ExtCompiler,
    root_tm: Term,
    assigned_mask: *u64,
) Err!void {
    assert(root_tm.node < self.ctx.node_count());
    assert(self.tape_start <= self.ops.items.len);
    const InlineTask = union(enum) {
        eval: Term,
        after_then: struct { else_tm: Term, j_false: u32 },
        patch_end: u32,
    };
    var stack: std.ArrayList(InlineTask) = .empty;
    defer stack.deinit(self.ctx.gpa);
    var conjs: std.ArrayList(Term) = .empty;
    defer conjs.deinit(self.ctx.gpa);
    try stack.append(self.ctx.gpa, .{ .eval = root_tm });
    const base_mask = assigned_mask.*;
    var arm_union: u64 = 0;
    var steps: u32 = 0;
    while (stack.pop()) |task| {
        steps += 1;
        if (steps > 256) return error.Bail;
        switch (task) {
            .eval => |raw| {
                const cur = try self.ctx.expand(raw);
                const n = self.ctx.expr(cur);
                if (n == .if_expr) {
                    try self.compile_bool_expr(cur.with(n.if_expr.cond));
                    const jf = try self.emit_jump(.{ .jump_if_false = 0 });
                    try stack.append(self.ctx.gpa, .{ .after_then = .{
                        .else_tm = cur.with(n.if_expr.else_br),
                        .j_false = jf,
                    } });
                    try stack.append(self.ctx.gpa, .{ .eval = cur.with(n.if_expr.then_br) });
                } else {
                    conjs.clearRetainingCapacity();
                    try self.ctx.flatten_conj(cur, &conjs);
                    var arm_mask = base_mask;
                    for (conjs.items) |ct| {
                        try assign_mod.compile_assignment_masked(self, ct, &arm_mask);
                    }
                    arm_union |= arm_mask & ~base_mask;
                }
            },
            .after_then => |at| {
                const jend = try self.emit_jump(.{ .jump = 0 });
                self.patch_jump(at.j_false);
                try stack.append(self.ctx.gpa, .{ .patch_end = jend });
                try stack.append(self.ctx.gpa, .{ .eval = at.else_tm });
            },
            .patch_end => |jend| self.patch_jump(jend),
        }
    }
    assigned_mask.* |= arm_union;
}

pub fn compile_ordered_terms(self: *ExtCompiler, ordered: []const ActionTerm) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(ordered.len <= max_work);
    var assigned_mask: u64 = 0;
    for (ordered) |at| {
        if (at.assign_const) |ac| {
            try assign_mod.compile_const_var_assign_masked(
                self,
                ac.var_idx,
                ac.val,
                &assigned_mask,
            );
        } else if (!at.negated and try self.is_assignment_term(at.term)) {
            try assign_mod.compile_assignment_masked(self, at.term, &assigned_mask);
        } else if (!at.negated and !at.no_weight and self.ctx.expr(at.term) == .if_expr and
            (try split_mod.inline_action_if_mask(self, at.term)) != null)
        {
            try compile_inline_action_if(self, at.term, &assigned_mask);
        } else {
            try self.compile_bool_expr(at.term);
            if (at.negated) try self.emit(.bool_not);
            try self.emit(.guard_bail_if_false);
        }
    }
}

pub fn finish_flat_branch(self: *ExtCompiler, action_id: u32, mult_slot: ?u4) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(action_id < self.ctx.model.groups.len);
    if (mult_slot) |ms| {
        try self.emit(.{ .load_local = ms });
        try self.emit(.emit_state_mult);
    } else {
        try self.emit(.emit_state);
    }
    var act: gpu_ir.GpuAction = .{
        .ops = self.end_tape(),
        .action_id = action_id,
        .inv_mask = gpu_ir.all_invariants,
    };
    if (!try self.hoist_action_guards(&act)) {
        self.ops.shrinkRetainingCapacity(act.ops.start);
        return;
    }
    try self.actions.append(self.ctx.gpa, act);
}

fn compile_implied_action_term(self: *ExtCompiler, tm: Term) Err!void {
    assert(tm.node < self.ctx.node_count());
    assert(self.tape_start == self.ops.items.len);
    const exp = try self.ctx.expand(tm);
    const n = self.ctx.expr(exp);
    if (n == .op and n.op.kind == .box_act and n.op.args.len == 2) {
        const saved_vals = self.tables.values.items.len;
        const saved_hr = self.host_regions.items.len;
        if (try try_compile_box_stutter_first(self, exp, n.op.args[0], n.op.args[1])) return;
        self.ops.shrinkRetainingCapacity(self.tape_start);
        self.tables.values.shrinkRetainingCapacity(saved_vals);
        self.host_regions.shrinkRetainingCapacity(saved_hr);
    }
    try self.compile_bool_expr(tm);
}

fn try_compile_box_stutter_first(
    self: *ExtCompiler,
    exp: Term,
    act_node: core_ir.ExprId,
    unch_node: core_ir.ExprId,
) Err!bool {
    assert(act_node < self.ctx.node_count());
    assert(unch_node < self.ctx.node_count());
    const start = self.ops.items.len;
    self.compile_bool_expr(exp.with(unch_node)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    if (tape_may_error(self.ops.items[start..])) return false;
    const hit = try self.emit_jump(.{ .jump_if_true = 0 });
    const a_start = self.ops.items.len;
    self.compile_bool_expr(exp.with(act_node)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    if (tape_may_error(self.ops.items[a_start..])) return false;
    try self.emit_else_push(hit, 1);
    return true;
}

pub fn compile_pred_list(
    self: *ExtCompiler,
    kind: core_ir.PinsKind,
    out_invs: ?*std.ArrayList(gpu_ir.GpuInvariant),
    out_ranges: ?*std.ArrayList(ir.Range),
) Err!void {
    assert(out_invs != null or out_ranges != null);
    for (self.ctx.model.groups) |g| {
        if (g.kind != kind) continue;
        var terms: std.ArrayList(Term) = .empty;
        defer terms.deinit(self.ctx.gpa);
        try self.ctx.flatten_conj(.{ .node = g.root, .env = 0 }, &terms);
        for (terms.items) |tm| {
            if (try self.is_tautology_type_conj(tm)) continue;
            self.begin_tape();
            if (kind == .implied_action) {
                try compile_implied_action_term(self, tm);
            } else {
                try self.compile_bool_expr(tm);
            }
            const rg = self.end_tape();
            if (out_invs) |oi| {
                const may_err = tape_may_error(self.ops.items[rg.start..][0..rg.len]);
                const fast = (try self.try_fold_fast_pred(
                    self.ops.items[rg.start..][0..rg.len],
                )) orelse if (!may_err) try rules.try_fold_reject_patterns(self, tm) else null;
                if (rules.vars_trusted(self.vars) and !may_err and
                    fast != null and fast.? == .constant and fast.?.constant)
                {
                    self.ops.shrinkRetainingCapacity(rg.start);
                    continue;
                }
                const nm = if (g.name == none)
                    "Invariant"
                else
                    try self.ctx.gpa.dupe(u8, self.ctx.str(g.name));
                try oi.append(self.ctx.gpa, .{ .name = nm, .ops = rg, .fast = fast });
            }
            if (out_ranges) |orr| try orr.append(self.ctx.gpa, rg);
        }
    }
    assert(self.ops.items.len < max_work);
}

pub fn enumerate_or_bail(self: *const ExtCompiler, set_v: Id, limit: u32) Err!?[]const Id {
    assert(set_v != none);
    assert(limit > 0);
    assert(limit <= max_items);
    return self.ctx.enumerate_set(set_v, limit) catch |err| switch (err) {
        error.Bail => null,
        error.OutOfMemory => error.OutOfMemory,
    };
}

pub fn all_vals_in_set(
    self: *const ExtCompiler,
    items: []const Id,
    set_v: Id,
    limit: u32,
) Err!bool {
    assert(set_v != none);
    assert(limit > 0);
    assert(limit <= max_items);
    assert(items.len <= max_items);
    const es = (try self.enumerate_or_bail(set_v, limit)) orelse return false;
    return self.all_members(items, es);
}

/// True when every `needle` has a value-equal element in `hay`; eval bail means false.
pub fn all_members(self: *const ExtCompiler, needles: []const Id, hay: []const Id) Err!bool {
    assert(hay.len <= max_items);
    assert(needles.len <= max_items);
    for (needles) |x| {
        const found = self.ctx.find_val(hay, x) catch |err| switch (err) {
            error.Bail => return false,
            error.OutOfMemory => return error.OutOfMemory,
        };
        if (found == null) return false;
    }
    return true;
}

pub fn int_range_in_set(self: *const ExtCompiler, lo: i64, hi: i64, set_v: Id) Err!bool {
    assert(lo <= hi);
    assert(set_v != none);
    const span: i128 = @as(i128, hi) - @as(i128, lo) + 1;
    if (span > max_items) return false;
    const es = (try self.enumerate_or_bail(set_v, max_items)) orelse return false;
    const p = self.ctx.pool;
    var v: i64 = lo;
    while (true) {
        var found = false;
        for (es) |x| {
            if (p.tag(x) == .int_v and p.get(x).i == v) {
                found = true;
                break;
            }
        }
        if (!found) return false;
        if (v == hi) break;
        v += 1;
    }
    return true;
}

pub fn fcn_keys_match(self: *const ExtCompiler, expected: []const Id, dom_set: Id) Err!bool {
    assert(expected.len > 0);
    assert(dom_set != none);
    const keys = (try self.enumerate_or_bail(dom_set, max_items)) orelse return false;
    if (keys.len != expected.len) return false;
    return self.all_members(expected, keys);
}

/// Proves every value representable in `root_dom` is a member of `root_set`.
/// Returns `false` whenever inclusion cannot be proved (or on any non-exact domain).
pub fn set_has_both_bools(p: *const value.ValuePool, es: []const Id) bool {
    var has_f = false;
    var has_t = false;
    for (es) |x| {
        if (p.tag(x) != .bool_v) continue;
        if (p.get(x).i == 0) has_f = true else has_t = true;
    }
    return has_f and has_t;
}

pub fn int_dom_in_set(self: *const ExtCompiler, r: ir.IntRange, set_v: Id) Err!bool {
    assert(r.lo <= r.hi);
    const p = self.ctx.pool;
    const se = p.get(set_v);
    return switch (se.tag) {
        .inf_int => true,
        .inf_nat => r.lo >= 0,
        .interval => r.lo >= se.i and r.hi <= p.interval_hi(set_v),
        else => self.int_range_in_set(r.lo, r.hi, set_v),
    };
}

pub fn dom_included_in_set(self: *const ExtCompiler, root_dom: DomId, root_set: Id) Err!bool {
    assert(root_dom < self.pool.nodes.items.len);
    assert(root_set != none);
    const Pair = struct { dom: DomId, set_v: Id };
    var stack: [64]Pair = undefined;
    var sp: usize = 1;
    stack[0] = .{ .dom = root_dom, .set_v = root_set };
    const p = self.ctx.pool;
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        const node = self.pool.nodes.items[cur.dom];
        const se = p.get(cur.set_v);
        switch (node.kind) {
            .boolean => {
                const es = (try self.enumerate_or_bail(cur.set_v, max_items)) orelse
                    return false;
                if (!set_has_both_bools(p, es)) return false;
            },
            .integer => |r| {
                if (!try self.int_dom_in_set(r, cur.set_v)) return false;
            },
            .function => |f| {
                if (se.tag != .fcn_set or sp >= stack.len) return false;
                if (!try self.fcn_keys_match(f.keys, se.a)) return false;
                stack[sp] = .{ .dom = f.elem, .set_v = se.b };
                sp += 1;
            },
            .record => |fields| {
                if (se.tag != .rec_set or se.n != fields.len) return false;
                for (fields, 0..) |rf, i| {
                    if (p.kid(cur.set_v, @intCast(i)) != rf.name) return false;
                    if (sp >= stack.len) return false;
                    const fv = p.kid(cur.set_v, @intCast(se.n + i));
                    stack[sp] = .{ .dom = rf.dom, .set_v = fv };
                    sp += 1;
                }
            },
            .enumeration => |xs| {
                if (!try self.all_vals_in_set(xs, cur.set_v, max_items)) return false;
            },
            .subset => |xs| {
                if (se.tag != .subset) return false;
                if (!try self.all_vals_in_set(xs, se.a, max_subset_elems)) return false;
            },
            .sequence => |sq| {
                if (se.tag != .seq_set or sp >= stack.len) return false;
                stack[sp] = .{ .dom = sq.elem, .set_v = se.a };
                sp += 1;
            },
        }
    }
    return true;
}

pub fn is_tautology_type_conj(self: *ExtCompiler, tm: Term) Err!bool {
    const n = self.ctx.expr(tm);
    assert(tm.node < self.ctx.node_count());
    assert(self.vars.len <= 64);
    if (n != .op or (n.op.kind != .in_set and n.op.kind != .subseteq)) return false;
    const xs = n.op.args;
    if (xs.len != 2) return false;
    const lhs = try self.ctx.expand(tm.with(xs[0]));
    const vi = self.ctx.variable_of(lhs) orelse return false;
    const rhs_v = (try self.ctx.eval_const(tm.with(xs[1]))) orelse return false;
    assert(vi < self.vars.len);
    if (self.vars[vi].dom == none or self.vars[vi].speculative) return false;
    if (n.op.kind == .subseteq) {
        const node = self.pool.nodes.items[self.vars[vi].dom];
        if (node.kind != .subset) return false;
        return self.all_vals_in_set(node.kind.subset, rhs_v, max_subset_elems);
    }
    return self.dom_included_in_set(self.vars[vi].dom, rhs_v);
}

pub fn compile_constraints(self: *ExtCompiler) Err!?ir.Range {
    var terms: std.ArrayList(Term) = .empty;
    defer terms.deinit(self.ctx.gpa);
    for (self.ctx.model.groups) |g| {
        if (g.kind == .constraint) try self.ctx.flatten_conj(.{ .node = g.root, .env = 0 }, &terms);
    }
    if (terms.items.len == 0) return null;
    self.begin_tape();
    const js = try self.ctx.gpa.create(JuncState);
    js.* = .{ .terms = terms.items, .is_all = true };
    var work: ExprWork = .empty;
    defer work.deinit(self.ctx.gpa);
    try work.append(self.ctx.gpa, .{ .junc = js });
    var lk: ValKind = .boolean;
    while (work.pop()) |tk| try self.run_expr_task(&work, tk, &lk);
    assert(lk == .boolean);
    const rg = self.end_tape();
    const ops = self.ops.items[rg.start..][0..rg.len];
    self.constraints_fast = try self.try_fold_fast_pred(ops);
    return rg;
}
