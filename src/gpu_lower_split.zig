//! Action branch splitting (disjunction, IF, CASE, LET, EXISTS) for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const BranchWork = std.ArrayList(ActionBranch);
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const layout_mod = @import("gpu_lower_layout.zig");
const append_u16 = layout_mod.append_u16;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const ActionBranch = lower_types.ActionBranch;
const ActionTerm = lower_types.ActionTerm;
const BitItem = lower_types.BitItem;
const CoreBound = lower_types.CoreBound;
const Err = lower_types.Err;
const Term = lower_types.Term;
const value = @import("value.zig");
const ExprId = core_ir.ExprId;
const Id = value.ValueId;

const remove_at = ExtCompiler.remove_at;
const replace_at = ExtCompiler.replace_at;
const splice2_at = ExtCompiler.splice2_at;

pub fn split_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    work: *BranchWork,
) Err!bool {
    assert(br.terms.len > 0);
    var flat: std.ArrayList(ActionTerm) = .empty;
    try self.flatten_action_terms(br.terms, &flat);
    if (try self.branch_is_unsat(flat.items)) return true;
    for (flat.items, 0..) |at, idx| {
        if (at.is_bail) break;
        if (at.negated or at.no_weight) continue;
        const tm = at.term;
        const n = self.ctx.expr(tm);
        if (n == .op and n.op.kind == .or_) {
            try self.split_disj_branch(br, flat.items, idx, tm, n.op.args, work);
            return true;
        }
        if (n == .op and n.op.kind == .imp) {
            if (try self.try_split_imp_branch(br, flat.items, idx, tm, n.op.args, work)) {
                return true;
            }
        }
        if (at.assign_const == null and n == .op and n.op.kind == .in_set) {
            if (try try_split_primed_in_set(self, br, flat.items, idx, tm, n.op.args, work)) {
                return true;
            }
        }
        if (n == .if_expr) {
            if (try can_inline_action_if(self, flat.items, idx, tm, n.if_expr.cond)) continue;
            try self.split_if_branch(
                br,
                flat.items,
                idx,
                tm,
                n.if_expr.cond,
                n.if_expr.then_br,
                n.if_expr.else_br,
                work,
            );
            return true;
        }
        if (n == .let_bind) {
            const lb = n.let_bind;
            try self.split_let_branch(br, flat.items, idx, tm, lb.sym, lb.val, lb.body, work);
            return true;
        }
        if (n == .quant and !n.quant.is_forall) {
            const q = n.quant;
            if (try self.try_split_exists(br, flat.items, idx, tm, q.bound, q.body, work)) {
                return true;
            }
        }
    }
    assert(flat.items.len > 0);
    return false;
}

pub fn split_disj_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    alts: []const ExprId,
    work: *BranchWork,
) Err!void {
    assert(idx < flat.len);
    assert(alts.len > 0);
    var i = alts.len;
    while (i > 0) {
        i -= 1;
        const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = tm.with(alts[i]) });
        try work.append(self.ctx.gpa, br.with_terms(nt));
    }
    assert(work.items.len >= alts.len);
}

fn try_split_primed_in_set(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    xs: []const ExprId,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    assert(self.vars.len <= 64);
    if (xs.len != 2) return false;
    const lhs = try self.ctx.expand_lhs(tm.with(xs[0]));
    const ln = self.ctx.expr(lhs);
    if (ln != .state_var or !ln.state_var.primed or !self.ctx.is_assignable_var(lhs)) {
        return false;
    }
    const vi = ln.state_var.idx;
    if (self.pool.scalar_field(self.vars[vi].dom, self.vars[vi].offset, null) == null) {
        return false;
    }
    const bit = @as(u64, 1) << @intCast(vi);
    for (flat[0..idx]) |prev| {
        if (prev.assign_const) |ac| {
            if (ac.var_idx == vi) return false;
        } else if (!prev.negated and try self.is_assignment_term(prev.term)) {
            if ((try self.assigned_vars_mask(prev.term) & bit) != 0) return false;
        }
    }
    const elems = (try self.resolve_const_set_elems(tm.with(xs[1]), max_items)) orelse
        return false;
    var i = elems.len;
    while (i > 0) {
        i -= 1;
        const rep: ActionTerm = .{
            .term = tm,
            .assign_const = .{ .var_idx = vi, .val = elems[i] },
        };
        const nt = try replace_at(self.ctx.gpa, flat, idx, rep);
        try work.append(self.ctx.gpa, br.with_terms(nt));
    }
    return true;
}

pub fn try_split_imp_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    ixs: []const ExprId,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    if (ixs.len != 2) return false;
    const av = (try self.eval_static_filter(tm.with(ixs[0]))) orelse return false;
    if (!av and flat.len <= 1) return false;
    const rep: ActionTerm = .{ .term = tm.with(ixs[1]) };
    const nt = if (av)
        try replace_at(self.ctx.gpa, flat, idx, rep)
    else
        try remove_at(self.ctx.gpa, flat, idx);
    try work.append(self.ctx.gpa, br.with_terms(nt));
    assert(work.items.len > 0);
    return true;
}

fn else_is_trap(ctx: lower.ExtCtx, root: ExprId) bool {
    var cur = root;
    for (0..16) |_| {
        const n = ctx.expr_id(cur);
        if (n == .trap) return true;
        if (n == .if_expr) {
            cur = n.if_expr.else_br;
            continue;
        }
        return false;
    }
    return false;
}

/// Returns the non-zero variable mask assigned by `root_tm` if `root_tm` is a pure
/// deterministic `IF / ELSE IF` tree whose every leaf arm assigns the exact same variables
/// with no primes in conditions, no `CASE` traps, and no guards/disjunctions inside arms.
pub fn inline_action_if_mask(self: *ExtCompiler, root_tm: Term) Err!?u64 {
    assert(root_tm.node < self.ctx.node_count());
    assert(self.vars.len <= 64);
    var stack: [64]Term = undefined;
    stack[0] = root_tm;
    var sp: usize = 1;
    var conjs: std.ArrayList(Term) = .empty;
    defer conjs.deinit(self.ctx.gpa);
    var expected_mask: ?u64 = null;
    var arms: u32 = 0;
    var steps: u32 = 0;
    while (sp > 0) {
        steps += 1;
        if (steps > 64) return null;
        sp -= 1;
        const cur = try self.ctx.expand(stack[sp]);
        const n = self.ctx.expr(cur);
        if (n == .if_expr) {
            const ie = n.if_expr;
            if (else_is_trap(self.ctx, ie.else_br)) return null;
            const cond_t = cur.with(ie.cond);
            if (try self.has_prime_in_term(cond_t)) return null;
            if (try self.has_bare_case(cond_t)) return null;
            if (try self.eval_static_filter(cond_t) != null) return null;
            if (sp + 2 > stack.len) return null;
            stack[sp] = cur.with(ie.else_br);
            stack[sp + 1] = cur.with(ie.then_br);
            sp += 2;
            continue;
        }
        arms += 1;
        if (arms > 32) return null;
        conjs.clearRetainingCapacity();
        try self.ctx.flatten_conj(cur, &conjs);
        if (conjs.items.len == 0) return null;
        var arm_mask: u64 = 0;
        for (conjs.items) |ct| {
            if (!try self.is_assignment_term(ct)) return null;
            if (try self.has_bare_case(ct)) return null;
            const vm = try self.assigned_vars_mask(ct);
            if (vm == 0 or (arm_mask & vm) != 0) return null;
            arm_mask |= vm;
        }
        if (expected_mask) |em| {
            if (em != arm_mask) return null;
        } else {
            expected_mask = arm_mask;
        }
    }
    if (arms < 2) return null;
    return expected_mask;
}

fn can_inline_action_if(
    self: *ExtCompiler,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    cond: ExprId,
) Err!bool {
    assert(idx < flat.len);
    if (try self.eval_static_filter(tm.with(cond)) != null) return false;
    const mask = (try inline_action_if_mask(self, tm)) orelse return false;
    for (flat, 0..) |other, j| {
        if (j == idx or other.is_bail) continue;
        if (other.assign_const) |ac| {
            if ((mask & (@as(u64, 1) << @intCast(ac.var_idx))) != 0) return false;
            continue;
        }
        if (other.negated or other.no_weight) continue;
        if (try self.is_assignment_term(other.term)) {
            if ((try self.assigned_vars_mask(other.term) & mask) != 0) return false;
            continue;
        }
        if (self.ctx.expr(other.term) == .if_expr) {
            const om = (try inline_action_if_mask(self, other.term)) orelse return false;
            if ((om & mask) != 0) return false;
        }
    }
    assert(mask != 0);
    return true;
}

pub fn split_if_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    cond: ExprId,
    then_br: ExprId,
    else_br: ExprId,
    work: *BranchWork,
) Err!void {
    assert(idx < flat.len);
    const cond_t = tm.with(cond);
    const is_bare_case = else_is_trap(self.ctx, else_br);
    if (is_bare_case and try self.has_prime_in_term(cond_t)) return error.Bail;
    if (try self.eval_static_filter(cond_t)) |cv| {
        const chosen = if (cv) then_br else else_br;
        const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = tm.with(chosen) });
        try work.append(self.ctx.gpa, br.with_terms(nt));
        return;
    }
    const else_nt = if (self.ctx.expr_id(else_br) == .trap)
        try truncate_with_tail(self.ctx.gpa, flat[0..idx], &.{
            .{ .term = cond_t, .negated = true, .no_weight = true },
            .{ .term = tm, .is_bail = true },
        })
    else
        try splice2_at(
            self.ctx.gpa,
            flat,
            idx,
            .{ .term = cond_t, .negated = true, .no_weight = true },
            .{ .term = tm.with(else_br) },
        );
    const then_nt = try splice2_at(
        self.ctx.gpa,
        flat,
        idx,
        .{ .term = cond_t, .negated = false, .no_weight = true },
        .{ .term = tm.with(then_br) },
    );
    try work.append(self.ctx.gpa, br.with_terms(else_nt));
    try work.append(self.ctx.gpa, br.with_terms(then_nt));
    assert(work.items.len >= 2);
}

pub fn splice_many_at(
    gpa: Allocator,
    src: []const ActionTerm,
    idx: usize,
    extra: []const ActionTerm,
) Allocator.Error![]const ActionTerm {
    assert(idx < src.len);
    assert(extra.len > 0);
    const out = try gpa.alloc(ActionTerm, src.len - 1 + extra.len);
    @memcpy(out[0..idx], src[0..idx]);
    @memcpy(out[idx .. idx + extra.len], extra);
    @memcpy(out[idx + extra.len ..], src[idx + 1 ..]);
    return out;
}

pub fn truncate_with_tail(
    gpa: Allocator,
    prefix: []const ActionTerm,
    tail: []const ActionTerm,
) Allocator.Error![]const ActionTerm {
    assert(tail.len > 0);
    const out = try gpa.alloc(ActionTerm, prefix.len + tail.len);
    @memcpy(out[0..prefix.len], prefix);
    @memcpy(out[prefix.len..], tail);
    assert(out.len == prefix.len + tail.len);
    return out;
}

pub fn split_let_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    sym: core_ir.SymId,
    val: ExprId,
    body: ExprId,
    work: *BranchWork,
) Err!void {
    assert(idx < flat.len);
    const let_env = try self.ctx.emit_cell(tm.env, sym, .thunk, val, tm.env);
    const nt = try replace_at(
        self.ctx.gpa,
        flat,
        idx,
        .{ .term = .{ .node = body, .env = let_env } },
    );
    try work.append(self.ctx.gpa, br.with_terms(nt));
    assert(nt.len == flat.len);
}

pub fn try_split_exists(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    b0: CoreBound,
    body_in: ExprId,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    if (b0.set_node == none) return false;
    if (!try self.has_prime_in_term(tm.with(body_in))) return false;
    const saved_len = self.binds.items.len;
    defer self.binds.shrinkRetainingCapacity(saved_len);
    try self.binds.appendSlice(self.ctx.gpa, br.sym_binds);

    // Split an outer bitset or dynamic-filter/powerset bound before flattening nested \E's,
    // so `\E t \in tx : \E k \in Key : ...` peels `tx` into bit-guarded branches first.
    if (try self.resolve_bit_set(tm.with(b0.set_node))) |bitems| {
        return try self.split_exists_bitset(br, flat, idx, tm, b0, body_in, bitems, work);
    }

    const fl = try self.flatten_bounds(tm, false, b0, body_in, 4);
    const bounds = fl.bounds;
    const body = fl.body;
    assert(bounds.len > 0);
    for (bounds) |b| if (b.set_node == none) return false;
    if (!try self.has_prime_in_term(tm.with(body))) return false;

    if (try self.resolve_const_set_elems(tm.with(bounds[0].set_node), max_items)) |elems| {
        if (bounds.len == 1) {
            var i = elems.len;
            while (i > 0) {
                i -= 1;
                const bt = try self.ctx.bind_bound(tm, bounds[0], elems[i]);
                const rep: ActionTerm = .{ .term = bt.with(body) };
                const nt = try replace_at(self.ctx.gpa, flat, idx, rep);
                try work.append(self.ctx.gpa, br.with_terms(nt));
            }
            return true;
        }
        try self.split_multi_exists(br, flat, idx, tm, bounds, body, work);
        return true;
    }
    if (try self.try_split_exists_extra(br, flat, idx, tm, b0, body_in, work)) return true;
    return false;
}

pub fn try_split_exists_extra(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    b0: CoreBound,
    body_node: ExprId,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    const set_t = try self.ctx.expand(tm.with(b0.set_node));
    const sn = self.ctx.expr(set_t);
    if (sn == .set_filter) {
        const sf = sn.set_filter;
        if (sf.bound.set_node == none) return false;
        const csv = (try self.ctx.eval_const(set_t.with(sf.bound.set_node))) orelse
            return false;
        const elems = try self.ctx.enumerate_set(csv, 64);
        var i = elems.len;
        while (i > 0) {
            i -= 1;
            const ft = try self.ctx.bind_bound(set_t, sf.bound, elems[i]);
            if (try self.eval_static_filter(ft.with(sf.pred))) |ok| {
                if (!ok) continue;
            }
            const bt = try self.ctx.bind_bound(tm, b0, elems[i]);
            const nt = try splice2_at(
                self.ctx.gpa,
                flat,
                idx,
                .{ .term = ft.with(sf.pred) },
                .{ .term = bt.with(body_node) },
            );
            try work.append(self.ctx.gpa, br.with_terms(nt));
        }
        return true;
    }
    if (sn == .op and sn.op.kind == .powerset and sn.op.args.len == 1) {
        const bitems = (try self.resolve_bit_set(set_t.with(sn.op.args[0]))) orelse return false;
        if (bitems.len > 8) return false;
        return try self.split_exists_powerset(br, flat, idx, tm, b0, body_node, bitems, work);
    }
    if (sn == .op and sn.op.kind == .cup) {
        if (try self.split_exists_bitset_union(br, flat, idx, tm, b0, body_node, set_t, work)) {
            return true;
        }
    }
    assert(body_node < self.ctx.node_count());
    return false;
}

pub fn split_exists_bitset_union(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    b0: CoreBound,
    body_node: ExprId,
    root_set: Term,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    assert(body_node < self.ctx.node_count());
    if (self.prime_depth > 0) return false;
    var stack: [16]Term = undefined;
    stack[0] = root_set;
    var sp: usize = 1;
    var vals: std.ArrayList(Id) = .empty;
    var bit_lists: std.ArrayList(std.ArrayList(u16)) = .empty;
    while (sp > 0) {
        sp -= 1;
        const cur = try self.ctx.expand(stack[sp]);
        const cn = self.ctx.expr(cur);
        if (cn == .op and cn.op.kind == .cup) {
            if (cn.op.args.len != 2 or sp + 2 > stack.len) return false;
            stack[sp] = cur.with(cn.op.args[1]);
            stack[sp + 1] = cur.with(cn.op.args[0]);
            sp += 2;
            continue;
        }
        const bitems = (try self.resolve_bit_set(cur)) orelse return false;
        for (bitems) |bi| {
            if (bi.source != .current) return false;
            const pos = if (try self.ctx.find_val(vals.items, bi.val)) |p| p else blk: {
                if (vals.items.len >= max_items) return false;
                try vals.append(self.ctx.gpa, bi.val);
                try bit_lists.append(self.ctx.gpa, .empty);
                break :blk vals.items.len - 1;
            };
            try bit_lists.items[pos].append(self.ctx.gpa, bi.bit_off);
        }
    }
    var i = vals.items.len;
    while (i > 0) {
        i -= 1;
        const bt = try self.ctx.bind_bound(tm, b0, vals.items[i]);
        const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = bt.with(body_node) });
        var next_br = br.with_terms(nt);
        const bl = bit_lists.items[i].items;
        if (bl.len == 1) {
            next_br.guard_bits = try append_u16(self.ctx.gpa, br.guard_bits, bl[0]);
        } else {
            const gany = try self.ctx.gpa.alloc([]const u16, br.guard_any_bits.len + 1);
            @memcpy(gany[0..br.guard_any_bits.len], br.guard_any_bits);
            gany[br.guard_any_bits.len] = bl;
            next_br.guard_any_bits = gany;
        }
        try work.append(self.ctx.gpa, next_br);
    }
    return true;
}

pub fn static_conjs_ok(
    self: *ExtCompiler,
    root: Term,
    buf: *std.ArrayList(Term),
) Err!bool {
    buf.clearRetainingCapacity();
    try self.ctx.flatten_conj(root, buf);
    for (buf.items) |c| {
        const ok = (try self.eval_static_filter(c)) orelse return true;
        if (!ok) return false;
    }
    return true;
}

pub fn split_exists_powerset(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    b0: CoreBound,
    body_node: ExprId,
    bitems: []const BitItem,
    work: *BranchWork,
) Err!bool {
    assert(bitems.len <= 8);
    assert(idx < flat.len);
    if (self.prime_depth > 0) return false;
    for (bitems) |bi| if (bi.source != .current) return false;
    const total: usize = @as(usize, 1) << @intCast(bitems.len);
    var vals_buf: [8]Id = undefined;
    var body_conjs: std.ArrayList(Term) = .empty;
    defer body_conjs.deinit(self.ctx.gpa);
    var m = total;
    while (m > 0) {
        m -= 1;
        var n_sel: usize = 0;
        for (bitems, 0..) |bi, k| {
            if ((m & (@as(usize, 1) << @intCast(k))) != 0) {
                vals_buf[n_sel] = bi.val;
                n_sel += 1;
            }
        }
        const set_val = try self.ctx.mk_set(vals_buf[0..n_sel]);
        const bt = try self.ctx.bind_bound(tm, b0, set_val);
        if (!try self.static_conjs_ok(bt.with(body_node), &body_conjs)) continue;
        var gb = br.guard_bits;
        for (bitems, 0..) |bi, k| {
            if ((m & (@as(usize, 1) << @intCast(k))) != 0) {
                gb = try append_u16(self.ctx.gpa, gb, bi.bit_off);
            }
        }
        try self.push_exists_branch(work, br, flat, idx, bt.with(body_node), gb);
    }
    return true;
}

pub fn push_exists_branch(
    self: *ExtCompiler,
    work: *BranchWork,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    body: Term,
    gb: []const u16,
) Err!void {
    const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = body });
    var next_br = br.with_terms(nt);
    next_br.guard_bits = gb;
    try work.append(self.ctx.gpa, next_br);
}

pub fn split_exists_bitset(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    b0: CoreBound,
    body_node: ExprId,
    bitems: []const BitItem,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    assert(body_node < self.ctx.node_count());
    if (self.prime_depth > 0) return false;
    for (bitems) |it| if (it.source != .current) return false;
    var body_conjs: std.ArrayList(Term) = .empty;
    defer body_conjs.deinit(self.ctx.gpa);
    var i = bitems.len;
    while (i > 0) {
        i -= 1;
        const it = bitems[i];
        const bt = try self.ctx.bind_bound(tm, b0, it.val);
        if (!try self.static_conjs_ok(bt.with(body_node), &body_conjs)) continue;
        const gb = try append_u16(self.ctx.gpa, br.guard_bits, it.bit_off);
        try self.push_exists_branch(work, br, flat, idx, bt.with(body_node), gb);
    }
    return true;
}

pub fn split_multi_exists(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    bounds: []const CoreBound,
    body_node: ExprId,
    work: *BranchWork,
) Err!void {
    assert(bounds.len >= 2);
    assert(bounds.len <= 4);
    assert(idx < flat.len);
    const Frame = struct { term: Term, b_idx: usize, e_idx: usize, items: []const Id };
    var pre: [4][]const Id = undefined;
    for (bounds, 0..) |b, k| {
        const sk = (try self.ctx.eval_const(tm.with(b.set_node))) orelse return error.Bail;
        pre[k] = try self.ctx.enumerate_set(sk, max_items);
    }
    var frames: [4]Frame = undefined;
    frames[0] = .{ .term = tm, .b_idx = 0, .e_idx = 0, .items = pre[0] };
    var sp: usize = 1;
    while (sp > 0) {
        const top = &frames[sp - 1];
        if (top.e_idx >= top.items.len) {
            sp -= 1;
            continue;
        }
        const el = top.items[top.e_idx];
        top.e_idx += 1;
        const bt = try self.ctx.bind_bound(top.term, bounds[top.b_idx], el);
        if (top.b_idx + 1 < bounds.len) {
            const nb = top.b_idx + 1;
            frames[sp] = .{ .term = bt, .b_idx = nb, .e_idx = 0, .items = pre[nb] };
            sp += 1;
        } else {
            const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = bt.with(body_node) });
            try work.append(self.ctx.gpa, br.with_terms(nt));
        }
    }
}

test "gpu_lower_split: big_union, x in A \\ B, and inline IF/ELSE IF chains" {
    const testing = std.testing;
    const gpu_ir = @import("gpu_ir.zig");
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE InlineIfBigUnion ----
        \\EXTENDS Integers
        \\VARIABLES ver, x, rows, idx, seen
        \\Pairs == {0, 1} \X {1, 2}
        \\PairFor(r, v) == IF v = 0 THEN {} ELSE {<<r, v>>}
        \\Expected == UNION {PairFor(r, rows[r]) : r \in {0, 1}}
        \\Init == ver = 0 /\ x = 0 /\ rows = [r \in {0, 1} |-> 0] /\ idx = {} /\ seen = {}
        \\Step ==
        \\  /\ ver < 3
        \\  /\ ver' = ver + 1
        \\  /\ IF ver = 0 THEN /\ x' = 1 /\ rows' = [rows EXCEPT ![0] = 1]
        \\     ELSE IF ver = 1 THEN /\ x' = 2 /\ rows' = [rows EXCEPT ![1] = 2]
        \\     ELSE /\ x' = 3 /\ rows' = rows
        \\  /\ idx' = idx /\ seen' = seen
        \\Merge ==
        \\  \E p \in Pairs :
        \\    /\ p \in Pairs \ seen
        \\    /\ x \in {0, 1, 2, 3} \ {0}
        \\    /\ seen' = seen \cup {p}
        \\    /\ idx' = idx \cup {p}
        \\    /\ UNCHANGED <<ver, x, rows>>
        \\Next == Step \/ Merge
        \\TypeOK ==
        \\  /\ ver \in 0..3 /\ x \in 0..3 /\ rows \in [{0, 1} -> 0..2]
        \\  /\ idx \subseteq Pairs /\ seen \subseteq Pairs
        \\Inv == (idx = Expected) \/ (idx # Expected)
        \\====
    ;
    var env: gpu_ir.LoadedEnv = undefined;
    try env.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\n");
    defer env.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try lower.try_lower_extended(gpa, &env.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);
    // Step has a 3-way deterministic IF/ELSE IF compiled inline -> 1 branch + 4 Merge = 5 total.
    try testing.expectEqual(@as(usize, 5), prog.action_count());
    try testing.expect(prog.exact_generated);
    const res = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expectEqual(@as(u64, 49), res.distinct);

    // Mismatched-mask IF must still split into 2 branches, and dynamic x \in A \ B preserves errs.
    const err_tla =
        \\---- MODULE SplitMismatchAndErr ----
        \\EXTENDS Integers
        \\VARIABLES x, a, b, s
        \\Init == x = 0 /\ a = 0 /\ b = 0 /\ s = {}
        \\Next ==
        \\  /\ IF x = 0 THEN (a' = 1 /\ b' = b) ELSE (b' = 1)
        \\  /\ IF x = 0 THEN x' = 1 ELSE (x' = 1 /\ a' = a)
        \\  /\ s' = s
        \\TypeOK == x \in 0..1 /\ a \in 0..1 /\ b \in 0..1 /\ s \subseteq {1, 2}
        \\BadInv == (1 \div x) \in {1, 2} \ s
        \\====
    ;
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, err_tla, "INIT Init\nNEXT Next\nINVARIANTS TypeOK BadInv\n");
    defer env2.deinit(gpa);
    var p2 = try lower.try_lower_extended(gpa, &env2.env, .{}, &diag);
    defer p2.deinit(gpa);
    try testing.expectEqual(@as(usize, 2), p2.action_count());
    const r2 = try gpu_sim.run_sim(gpa, &p2, .{ .check_deadlock = false });
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, r2.violation);
}
