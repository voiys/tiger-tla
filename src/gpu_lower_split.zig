//! Action branch splitting (disjunction, IF, CASE, LET, EXISTS) for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const BranchWork = std.ArrayList(ActionBranch);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const layout_mod = @import("gpu_lower_layout.zig");
const append_u16 = layout_mod.append_u16;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const ActionBranch = lower_types.ActionBranch;
const ActionTerm = lower_types.ActionTerm;
const BitItem = lower_types.BitItem;
const Err = lower_types.Err;
const Term = lower_types.Term;
const value = @import("value.zig");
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
        if (n == .op and (n.op.kind == .or_op or n.op.kind == .disj_list)) {
            try self.split_disj_branch(br, flat.items, idx, tm, n.op.args, work);
            return true;
        }
        if (n == .op and n.op.kind == .imp) {
            if (try self.try_split_imp_branch(br, flat.items, idx, tm, n.op.args, work)) {
                return true;
            }
        }
        if (n == .if_expr) {
            try self.split_if_branch(br, flat.items, idx, tm, n.if_expr, work);
            return true;
        }
        if (n == .case_expr) {
            try self.split_case_branch(br, flat.items, idx, tm, n.case_expr, work);
            return true;
        }
        if (n == .let_in) {
            try self.split_let_branch(br, flat.items, idx, tm, n.let_in, work);
            return true;
        }
        if (n == .quant and !n.quant.is_forall) {
            if (try self.try_split_exists(br, flat.items, idx, tm, n.quant, work)) return true;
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
    args_r: ast.RangeSlice,
    work: *BranchWork,
) Err!void {
    const alts = self.ctx.args(args_r);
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

pub fn try_split_imp_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    args_r: ast.RangeSlice,
    work: *BranchWork,
) Err!bool {
    const ixs = self.ctx.args(args_r);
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

pub fn split_if_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    ie: @FieldType(ast.Expr, "if_expr"),
    work: *BranchWork,
) Err!void {
    assert(idx < flat.len);
    const cond_t = tm.with(ie.cond);
    if (try self.eval_static_filter(cond_t)) |cv| {
        const chosen = if (cv) ie.then_br else ie.else_br;
        const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = tm.with(chosen) });
        try work.append(self.ctx.gpa, br.with_terms(nt));
        return;
    }
    const else_nt = try splice2_at(
        self.ctx.gpa,
        flat,
        idx,
        .{ .term = cond_t, .negated = true, .no_weight = true },
        .{ .term = tm.with(ie.else_br) },
    );
    const then_nt = try splice2_at(
        self.ctx.gpa,
        flat,
        idx,
        .{ .term = cond_t, .negated = false, .no_weight = true },
        .{ .term = tm.with(ie.then_br) },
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

pub fn split_case_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    ce: @FieldType(ast.Expr, "case_expr"),
    work: *BranchWork,
) Err!void {
    const arms = self.ctx.arms(ce.arms);
    assert(idx < flat.len);
    assert(arms.len > 0);
    if (arms.len > 16) return error.Bail;
    var negs: [16]ActionTerm = undefined;
    var n_negs: usize = 0;
    var built: [18][]const ActionTerm = undefined;
    var n_built: usize = 0;
    var hit_true = false;
    var seg: [18]ActionTerm = undefined;
    for (arms) |arm| {
        const gt = tm.with(arm.guard);
        if (ce.other == none and try self.has_prime_in_term(gt)) return error.Bail;
        @memcpy(seg[0..n_negs], negs[0..n_negs]);
        if (try self.eval_static_filter(gt)) |cv| {
            if (!cv) continue;
            seg[n_negs] = .{ .term = tm.with(arm.body) };
            built[n_built] = try splice_many_at(self.ctx.gpa, flat, idx, seg[0 .. n_negs + 1]);
            n_built += 1;
            hit_true = true;
            break;
        }
        seg[n_negs] = .{ .term = gt, .negated = false, .no_weight = true };
        seg[n_negs + 1] = .{ .term = tm.with(arm.body) };
        built[n_built] = try splice_many_at(self.ctx.gpa, flat, idx, seg[0 .. n_negs + 2]);
        n_built += 1;
        negs[n_negs] = .{ .term = gt, .negated = true, .no_weight = true };
        n_negs += 1;
    }
    if (!hit_true) {
        @memcpy(seg[0..n_negs], negs[0..n_negs]);
        seg[n_negs] = if (ce.other != none)
            .{ .term = tm.with(ce.other) }
        else
            .{ .term = tm, .is_bail = true };
        built[n_built] = if (ce.other != none)
            try splice_many_at(self.ctx.gpa, flat, idx, seg[0 .. n_negs + 1])
        else
            try truncate_with_tail(self.ctx.gpa, flat[0..idx], seg[0 .. n_negs + 1]);
        n_built += 1;
    }
    var k = n_built;
    while (k > 0) {
        k -= 1;
        try work.append(self.ctx.gpa, br.with_terms(built[k]));
    }
    assert(n_built > 0);
}

pub fn split_let_branch(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    li: @FieldType(ast.Expr, "let_in"),
    work: *BranchWork,
) Err!void {
    assert(idx < flat.len);
    const let_env = try self.ctx.let_scope(tm.env, li);
    const nt = try replace_at(
        self.ctx.gpa,
        flat,
        idx,
        .{ .term = .{ .node = li.body, .env = let_env } },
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
    q: @FieldType(ast.Expr, "quant"),
    work: *BranchWork,
) Err!bool {
    const raw_bounds = self.ctx.bounds(q.bounds);
    const bounds = try self.flatten_bounds(raw_bounds, 4);
    assert(bounds.len > 0);
    assert(idx < flat.len);
    for (bounds) |b| if (b.set_node == none) return false;
    if (!try self.has_prime_in_term(tm.with(q.body))) return false;
    const b0 = bounds[0];
    const saved_len = self.binds.items.len;
    defer self.binds.shrinkRetainingCapacity(saved_len);
    try self.binds.appendSlice(self.ctx.gpa, br.sym_binds);

    if (bounds.len == 1) {
        if (try self.resolve_bit_set(tm.with(b0.set_node))) |bitems| {
            return try self.split_exists_bitset(br, flat, idx, tm, b0, q.body, bitems, work);
        }
    }
    if (try self.resolve_const_set_elems(tm.with(b0.set_node), max_items)) |elems| {
        if (bounds.len == 1) {
            var i = elems.len;
            while (i > 0) {
                i -= 1;
                const bt = try self.ctx.bind_bound(tm, b0, elems[i]);
                const rep: ActionTerm = .{ .term = bt.with(q.body) };
                const nt = try replace_at(self.ctx.gpa, flat, idx, rep);
                try work.append(self.ctx.gpa, br.with_terms(nt));
            }
            return true;
        }
        try self.split_multi_exists(br, flat, idx, tm, bounds, q.body, work);
        return true;
    }
    if (bounds.len == 1) {
        if (try self.try_split_exists_extra(br, flat, idx, tm, b0, q.body, work)) return true;
    }
    return false;
}

pub fn try_split_exists_extra(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    b0: ast.Bound,
    body_node: ast.NodeId,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    const set_t = try self.ctx.expand(tm.with(b0.set_node));
    const sn = self.ctx.expr(set_t);
    // Case 1: `\E x \in {y \in CONST_SET : pred(y)} : body`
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
    // Case 2: `\E S \in SUBSET bitems : body` (e.g. Sailfish deliveredVertices!)
    if (sn == .op and sn.op.kind == .powerset) {
        const pxs = self.ctx.args(sn.op.args);
        if (pxs.len != 1) return false;
        const bitems = (try self.resolve_bit_set(set_t.with(pxs[0]))) orelse return false;
        if (bitems.len > 8) return false;
        return try self.split_exists_powerset(br, flat, idx, tm, b0, body_node, bitems, work);
    }
    // Case 3: `\E x \in S1 \cup S2 ... : body` (union of finite bitsets, e.g. ReadersWriters)
    if (sn == .op and sn.op.kind == .cup) {
        if (try self.split_exists_bitset_union(br, flat, idx, tm, b0, body_node, set_t, work)) {
            return true;
        }
    }
    assert(body_node < self.ctx.store.nodes.items.len);
    return false;
}

pub fn split_exists_bitset_union(
    self: *ExtCompiler,
    br: ActionBranch,
    flat: []const ActionTerm,
    idx: usize,
    tm: Term,
    b0: ast.Bound,
    body_node: ast.NodeId,
    root_set: Term,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    assert(body_node < self.ctx.store.nodes.items.len);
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
            const cxs = self.ctx.args(cn.op.args);
            if (cxs.len != 2 or sp + 2 > stack.len) return false;
            stack[sp] = cur.with(cxs[1]);
            stack[sp + 1] = cur.with(cxs[0]);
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
    b0: ast.Bound,
    body_node: ast.NodeId,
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
    b0: ast.Bound,
    body_node: ast.NodeId,
    bitems: []const BitItem,
    work: *BranchWork,
) Err!bool {
    assert(idx < flat.len);
    assert(body_node < self.ctx.store.nodes.items.len);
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
    bounds: []const ast.Bound,
    body_node: ast.NodeId,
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
