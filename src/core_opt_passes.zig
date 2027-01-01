//! Pass 1 (fold/plugin canonicalization) and Pass 5 (one-point rule, `u64`-mask N-bound
//! predicate pushdown, `tdom` cardinality cost ordering, scoped hash-consed CSE) for
//! `core_opt.zig`. Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const dom_mod = @import("core_opt_pins.zig");
const stdlib = @import("stdlib.zig");

const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const DomStore = core_ir.DomStore;
const invalid = core_ir.invalid_id;

pub fn is_local(ctx: anytype, id: ExprId, sym: SymId) bool {
    assert(id < ctx.tags.items.len);
    assert(sym < ctx.syms.items.len);
    return ctx.tags.items[id] == .local_ref and ctx.a.items[id] == sym;
}

fn is_empty_set_lit(ctx: anytype, id: ExprId) bool {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.a.items.len);
    return ctx.tags.items[id] == .op and ctx.op_of(id) == .set_enum and ctx.c.items[id] == 0;
}

fn is_int_lit_val(ctx: anytype, id: ExprId, want: i64) bool {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.b.items.len);
    return ctx.tags.items[id] == .int_lit and ctx.int_lit_val(id) == want;
}

pub fn match_recursive_sum(ctx: anytype, def: core_ir.CoreDef) bool {
    assert(def.sym < ctx.syms.items.len);
    assert(def.body < ctx.tags.items.len);
    if (!def.is_recursive or def.params.len != 2) return false;
    const ps = ctx.extra_syms.items[def.params.start .. def.params.start + def.params.len];
    if (ps[0] == ps[1] or ps[0] == def.sym or ps[1] == def.sym) return false;
    if (ctx.tags.items[def.body] != .if_expr) return false;
    const cond = ctx.a.items[def.body];
    if (!is_int_lit_val(ctx, ctx.b.items[def.body], 0)) return false;
    if (!match_eq_empty(ctx, cond, ps[1])) return false;
    const ebr = ctx.c.items[def.body];
    if (ctx.tags.items[ebr] != .let_bind) return false;
    const lx = ctx.a.items[ebr];
    if (lx == def.sym or lx == ps[0] or lx == ps[1]) return false;
    const lval = ctx.b.items[ebr];
    if (ctx.tags.items[lval] != .choose) return false;
    if (!is_local(ctx, ctx.b.items[lval], ps[1])) return false;
    if (ctx.tags.items[ctx.c.items[lval]] != .bool_lit or
        ctx.a.items[ctx.c.items[lval]] == 0) return false;
    const add_id = ctx.c.items[ebr];
    if (ctx.tags.items[add_id] != .op or ctx.op_of(add_id) != .add) return false;
    const args = ctx.ids_slice(ctx.b.items[add_id], ctx.c.items[add_id]);
    if (args.len != 2) return false;
    return (match_sum_apply(ctx, args[0], ps[0], lx) and
        match_sum_rec(ctx, args[1], def.sym, ps[0], ps[1], lx)) or
        (match_sum_apply(ctx, args[1], ps[0], lx) and
            match_sum_rec(ctx, args[0], def.sym, ps[0], ps[1], lx));
}

fn match_eq_empty(ctx: anytype, cond: ExprId, set_sym: SymId) bool {
    assert(cond < ctx.tags.items.len);
    assert(set_sym < ctx.syms.items.len);
    if (ctx.tags.items[cond] != .op or ctx.op_of(cond) != .eq) return false;
    const args = ctx.ids_slice(ctx.b.items[cond], ctx.c.items[cond]);
    if (args.len != 2) return false;
    return (is_local(ctx, args[0], set_sym) and is_empty_set_lit(ctx, args[1])) or
        (is_local(ctx, args[1], set_sym) and is_empty_set_lit(ctx, args[0]));
}

fn match_sum_apply(ctx: anytype, id: ExprId, f_sym: SymId, x_sym: SymId) bool {
    assert(id < ctx.tags.items.len);
    assert(f_sym != x_sym);
    if (ctx.tags.items[id] != .fcn_apply or ctx.c.items[id] != 1) return false;
    const args = ctx.ids_slice(ctx.b.items[id], 1);
    return is_local(ctx, ctx.a.items[id], f_sym) and is_local(ctx, args[0], x_sym);
}

fn match_sum_rec(
    ctx: anytype,
    id: ExprId,
    def_sym: SymId,
    f_sym: SymId,
    s_sym: SymId,
    x_sym: SymId,
) bool {
    assert(id < ctx.tags.items.len);
    assert(def_sym < ctx.syms.items.len);
    if (ctx.tags.items[id] != .op_call or ctx.a.items[id] != def_sym) return false;
    if (ctx.c.items[id] != 2) return false;
    const args = ctx.ids_slice(ctx.b.items[id], 2);
    if (!is_local(ctx, args[0], f_sym)) return false;
    if (ctx.tags.items[args[1]] != .op or ctx.op_of(args[1]) != .set_diff) return false;
    const dargs = ctx.ids_slice(ctx.b.items[args[1]], ctx.c.items[args[1]]);
    if (dargs.len != 2 or !is_local(ctx, dargs[0], s_sym)) return false;
    if (ctx.tags.items[dargs[1]] != .op or ctx.op_of(dargs[1]) != .set_enum) return false;
    if (ctx.c.items[dargs[1]] != 1) return false;
    return is_local(ctx, ctx.ids_slice(ctx.b.items[dargs[1]], 1)[0], x_sym);
}

pub fn pass1_rewrite_node(
    ctx: anytype,
    id: ExprId,
    sum_syms: *const std.AutoHashMapUnmanaged(SymId, void),
) !ExprId {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    const tag = ctx.tags.items[id];
    const loc = ctx.locs.items[id];
    if (tag == .op_call and sum_syms.contains(ctx.a.items[id]) and ctx.c.items[id] == 2) {
        const args = ctx.ids_slice(ctx.b.items[id], 2);
        const a0 = args[0];
        const a1 = args[1];
        ctx.stats.sum_folds += 1;
        return ctx.emit_op(.sum_fold, &.{ a0, a1 }, loc);
    }
    if (tag == .builtin_call and ctx.c.items[id] == 1) {
        const bi = ctx.a.items[id];
        if (bi < stdlib.table.len) {
            const fid = stdlib.table[bi].info.id;
            if (fid == .apa_skolem or fid == .apa_expand) {
                ctx.stats.folded += 1;
                return ctx.ids_slice(ctx.b.items[id], 1)[0];
            }
        }
    }
    if (tag != .op) return id;
    const op = ctx.op_of(id);
    const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
    if (args.len != 2) return id;
    if (op == .eq or op == .ne) return rewrite_set_filter_empty(ctx, op, args[0], args[1], loc, id);
    if (op == .in_set) return rewrite_in_set_filter(ctx, args[0], args[1], loc, id);
    return id;
}

fn rewrite_set_filter_empty(
    ctx: anytype,
    op: CoreOp,
    a0: ExprId,
    a1: ExprId,
    loc: core_ir.SrcLoc,
    orig: ExprId,
) !ExprId {
    assert(op == .eq or op == .ne);
    assert(orig < ctx.tags.items.len);
    const filt: ExprId = if (ctx.tags.items[a0] == .set_filter and is_empty_set_lit(ctx, a1))
        a0
    else if (ctx.tags.items[a1] == .set_filter and is_empty_set_lit(ctx, a0))
        a1
    else
        return orig;
    const sym = ctx.a.items[filt];
    const dom = ctx.b.items[filt];
    const pred = ctx.c.items[filt];
    const pf = ctx.meta.items[pred];
    if (pf.flags.may_error or pf.flags.impure or pf.dom != DomStore.bool_id) return orig;
    ctx.stats.folded += 1;
    if (op == .ne) return ctx.emit(.quant_ex, sym, dom, pred, loc);
    const n_pred = try ctx.emit_op(.not_op, &.{pred}, loc);
    return ctx.emit(.quant_all, sym, dom, n_pred, loc);
}

fn rewrite_in_set_filter(
    ctx: anytype,
    elem: ExprId,
    set_e: ExprId,
    loc: core_ir.SrcLoc,
    orig: ExprId,
) !ExprId {
    assert(orig < ctx.tags.items.len);
    assert(elem < ctx.tags.items.len);
    if (ctx.tags.items[set_e] != .set_filter) return orig;
    const sym = ctx.a.items[set_e];
    const dom = ctx.b.items[set_e];
    const pred = ctx.c.items[set_e];
    const pm = ctx.meta.items[pred];
    if (pm.flags.may_error or pm.flags.impure or pm.dom != DomStore.bool_id) return orig;
    if (ctx.meta.items[elem].flags.impure) return orig;
    if (ctx.meta.items[elem].flags.may_error) {
        const tmp = try ctx.add_sym(.{ .name = ctx.syms.items[sym].name, .kind = .let_val });
        const tref = try ctx.emit(.local_ref, tmp, 0, 0, loc);
        const mem = try ctx.emit_op(.in_set, &.{ tref, dom }, loc);
        const tref2 = try ctx.emit(.local_ref, tmp, 0, 0, loc);
        const lb = try ctx.emit(.let_bind, sym, tref2, pred, loc);
        const body = try ctx.emit_op(.and_, &.{ mem, lb }, loc);
        ctx.stats.folded += 1;
        return ctx.emit(.let_bind, tmp, elem, body, loc);
    }
    const mem = try ctx.emit_op(.in_set, &.{ elem, dom }, loc);
    const lb = try ctx.emit(.let_bind, sym, elem, pred, loc);
    ctx.stats.folded += 1;
    return ctx.emit_op(.and_, &.{ mem, lb }, loc);
}

pub fn pass5_rewrite_node(ctx: anytype, id: ExprId) !ExprId {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    if (ctx.over_budget()) return id;
    const tag = ctx.tags.items[id];
    if (tag == .quant_ex or tag == .quant_all) {
        const op1 = try try_one_point(ctx, id);
        if (op1 != id) return op1;
        const pushed = try try_nbound_pushdown(ctx, id);
        if (pushed != id) return pushed;
        return try_swap_quants(ctx, id);
    }
    if (tag == .op and ctx.op_of(id) == .and_) {
        return try_order_conjuncts(ctx, id);
    }
    return id;
}

fn match_sym_eq(ctx: anytype, id: ExprId, sym: SymId) ?ExprId {
    assert(id < ctx.tags.items.len);
    assert(sym < ctx.syms.items.len);
    if (ctx.tags.items[id] != .op or ctx.op_of(id) != .eq) return null;
    const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
    if (args.len != 2) return null;
    const rhs: ExprId = if (is_local(ctx, args[0], sym))
        args[1]
    else if (is_local(ctx, args[1], sym))
        args[0]
    else
        return null;
    const rf = ctx.meta.items[rhs].flags;
    if (rf.may_error or rf.impure) return null;
    if (ctx.has_free_sym(rhs, sym)) return null;
    return rhs;
}

fn try_one_point(ctx: anytype, id: ExprId) !ExprId {
    assert(id < ctx.tags.items.len);
    const tag = ctx.tags.items[id];
    assert(tag == .quant_ex or tag == .quant_all);
    const sym = ctx.a.items[id];
    const dom = ctx.b.items[id];
    const body = ctx.c.items[id];
    const loc = ctx.locs.items[id];
    if (tag == .quant_all) {
        if (ctx.tags.items[body] != .op or ctx.op_of(body) != .imp) return id;
        const args = ctx.ids_slice(ctx.b.items[body], ctx.c.items[body]);
        if (args.len != 2) return id;
        const rhs = match_sym_eq(ctx, args[0], sym) orelse return id;
        const mem = try ctx.emit_op(.in_set, &.{ rhs, dom }, loc);
        const lb = try ctx.emit(.let_bind, sym, rhs, args[1], loc);
        ctx.stats.one_point += 1;
        return ctx.emit_op(.imp, &.{ mem, lb }, loc);
    }
    if (match_sym_eq(ctx, body, sym)) |rhs| {
        ctx.stats.one_point += 1;
        return ctx.emit_op(.in_set, &.{ rhs, dom }, loc);
    }
    var conjs: std.ArrayList(ExprId) = .empty;
    defer conjs.deinit(ctx.gpa);
    try collect_flat_op(ctx, body, .and_, &conjs);
    if (conjs.items.len < 2) return id;
    var match_idx: ?usize = null;
    var eq_rhs: ExprId = invalid;
    for (conjs.items, 0..) |c, ci| {
        if (match_sym_eq(ctx, c, sym)) |rhs| {
            match_idx = ci;
            eq_rhs = rhs;
            break;
        }
        const cf = ctx.meta.items[c];
        if (cf.flags.may_error or cf.flags.impure or cf.dom != DomStore.bool_id or
            ctx.has_free_sym(c, sym)) return id;
    }
    const mi = match_idx orelse return id;
    var rest: std.ArrayList(ExprId) = .empty;
    defer rest.deinit(ctx.gpa);
    for (conjs.items, 0..) |c, ci| {
        if (ci != mi) try rest.append(ctx.gpa, c);
    }
    const rest_e = if (rest.items.len == 1)
        rest.items[0]
    else
        try ctx.emit_op(.and_, rest.items, loc);
    const mem = try ctx.emit_op(.in_set, &.{ eq_rhs, dom }, loc);
    const lb = try ctx.emit(.let_bind, sym, eq_rhs, rest_e, loc);
    ctx.stats.one_point += 1;
    return ctx.emit_op(.and_, &.{ mem, lb }, loc);
}

fn collect_flat_op(
    ctx: anytype,
    root: ExprId,
    op: CoreOp,
    out: *std.ArrayList(ExprId),
) !void {
    assert(root < ctx.tags.items.len);
    assert(op == .and_ or op == .or_);
    var stack: std.ArrayList(ExprId) = .empty;
    defer stack.deinit(ctx.gpa);
    try stack.append(ctx.gpa, root);
    while (stack.pop()) |cur| {
        if (ctx.tags.items[cur] == .op and ctx.op_of(cur) == op) {
            const args = ctx.ids_slice(ctx.b.items[cur], ctx.c.items[cur]);
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try stack.append(ctx.gpa, args[k]);
            }
        } else {
            try out.append(ctx.gpa, cur);
        }
    }
}

const QBind = struct { sym: SymId, dom: ExprId, loc: core_ir.SrcLoc };

fn try_nbound_pushdown(ctx: anytype, id: ExprId) !ExprId {
    assert(id < ctx.tags.items.len);
    const qtag = ctx.tags.items[id];
    const is_all = qtag == .quant_all;
    const jop: CoreOp = if (is_all) .or_ else .and_;
    var qstack: std.ArrayList(QBind) = .empty;
    defer qstack.deinit(ctx.gpa);
    var cur = id;
    while (ctx.tags.items[cur] == qtag and qstack.items.len < 64) {
        try qstack.append(ctx.gpa, .{
            .sym = ctx.a.items[cur],
            .dom = ctx.b.items[cur],
            .loc = ctx.locs.items[cur],
        });
        cur = ctx.c.items[cur];
    }
    const use_all_and = is_all and ctx.tags.items[cur] == .op and ctx.op_of(cur) == .and_;
    const eff_op: CoreOp = if (use_all_and) .and_ else jop;
    var items: std.ArrayList(ExprId) = .empty;
    defer items.deinit(ctx.gpa);
    try collect_flat_op(ctx, cur, eff_op, &items);
    if (items.items.len < 2) return id;
    const d = qstack.items.len;
    var buckets: [65]std.ArrayList(ExprId) = @splat(.empty);
    defer for (&buckets) |*b| b.deinit(ctx.gpa);
    var moved = false;
    var seen_barrier = false;
    for (items.items) |it| {
        const im = ctx.meta.items[it];
        const is_barrier = im.flags.may_error or im.flags.impure or im.dom != DomStore.bool_id;
        const dest = if (seen_barrier) d else pushdown_dest(ctx, qstack.items, it, use_all_and);
        if (is_barrier) seen_barrier = true;
        if (dest < d) moved = true;
        try buckets[dest].append(ctx.gpa, it);
    }
    if (!moved) return id;
    const loc = ctx.locs.items[id];
    var res = try combine_op_list(ctx, eff_op, buckets[d].items, loc);
    var k = d;
    while (k > 0) {
        k -= 1;
        const qb = qstack.items[k];
        const body_e = res orelse
            try ctx.emit(.bool_lit, @intFromBool(eff_op == .and_), 0, 0, qb.loc);
        res = try ctx.emit(qtag, qb.sym, qb.dom, body_e, qb.loc);
        if (buckets[k].items.len > 0) {
            var tmp: std.ArrayList(ExprId) = .empty;
            defer tmp.deinit(ctx.gpa);
            try tmp.appendSlice(ctx.gpa, buckets[k].items);
            try tmp.append(ctx.gpa, res.?);
            res = try ctx.emit_op(eff_op, tmp.items, qb.loc);
        }
    }
    ctx.stats.hoisted += 1;
    return res.?;
}

fn pushdown_dest(
    ctx: anytype,
    qs: []const QBind,
    it: ExprId,
    need_nonempty: bool,
) usize {
    assert(qs.len >= 1);
    assert(qs.len <= 64);
    const meta = ctx.meta.items[it];
    if (meta.flags.may_error or meta.flags.impure or meta.dom != DomStore.bool_id) {
        return qs.len;
    }
    var mask: u64 = 0;
    for (qs, 0..) |qb, qi| {
        if (ctx.has_free_sym(it, qb.sym)) mask |= (@as(u64, 1) << @intCast(qi));
    }
    const min_lvl: usize = if (mask == 0) 0 else 64 - @clz(mask);
    var lvl = qs.len;
    while (lvl > min_lvl) {
        const qb = qs[lvl - 1];
        const dm = ctx.meta.items[qb.dom];
        if (dm.flags.may_error or dm.flags.impure or !dom_mod.is_set_dom(&ctx.doms, dm.dom)) {
            break;
        }
        if (need_nonempty and !dom_mod.dom_is_nonempty(&ctx.doms, dm.dom)) {
            break;
        }
        lvl -= 1;
    }
    return lvl;
}

fn combine_op_list(
    ctx: anytype,
    op: CoreOp,
    xs: []const ExprId,
    loc: core_ir.SrcLoc,
) !?ExprId {
    assert(op == .and_ or op == .or_);
    assert(xs.len < invalid);
    if (xs.len == 0) return null;
    if (xs.len == 1) return xs[0];
    return try ctx.emit_op(op, xs, loc);
}

fn try_swap_quants(ctx: anytype, id: ExprId) !ExprId {
    assert(id < ctx.tags.items.len);
    const qtag = ctx.tags.items[id];
    const inner = ctx.c.items[id];
    if (ctx.tags.items[inner] != qtag) return id;
    const s1 = ctx.a.items[id];
    const d1 = ctx.b.items[id];
    const s2 = ctx.a.items[inner];
    const d2 = ctx.b.items[inner];
    const body = ctx.c.items[inner];
    if (ctx.meta.items[d1].flags.may_error or ctx.meta.items[d2].flags.may_error) return id;
    if (ctx.meta.items[d1].flags.impure or ctx.meta.items[d2].flags.impure) return id;
    if (ctx.meta.items[body].flags.may_error or ctx.meta.items[body].flags.impure) return id;
    if (ctx.meta.items[body].dom != DomStore.bool_id) return id;
    if (!dom_mod.is_set_dom(&ctx.doms, ctx.meta.items[d1].dom)) return id;
    if (!dom_mod.is_set_dom(&ctx.doms, ctx.meta.items[d2].dom)) return id;
    if (ctx.has_free_sym(d2, s1)) return id;
    const c1 = dom_mod.dom_card(&ctx.doms, ctx.meta.items[d1].dom) orelse return id;
    const c2 = dom_mod.dom_card(&ctx.doms, ctx.meta.items[d2].dom) orelse return id;
    if (c2 >= c1) return id;
    const new_in = try ctx.emit(qtag, s1, d1, body, ctx.locs.items[inner]);
    return ctx.emit(qtag, s2, d2, new_in, ctx.locs.items[id]);
}

fn conj_extra_cost(ctx: anytype, root: ExprId) f64 {
    assert(root < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    if (ctx.tags.items[root] == .op and ctx.op_of(root) == .eq) {
        const args = ctx.ids_slice(ctx.b.items[root], ctx.c.items[root]);
        if (args.len == 2 and ctx.tags.items[args[0]] == .state_var and
            ctx.tags.items[args[1]] == .state_var and
            ctx.a.items[args[0]] == ctx.a.items[args[1]] and
            ctx.b.items[args[0]] != ctx.b.items[args[1]])
        {
            return -0.5;
        }
    }
    var stk: [32]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var extra: f64 = 0.0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        switch (ctx.tags.items[e]) {
            .builtin_call, .fcn_apply => extra += 6.0,
            .record, .record_set, .fcn_def, .set_filter, .set_map => extra += 12.0,
            .op => {
                const op = ctx.op_of(e);
                if (op == .seq_cat or op == .fcn_combine) extra += 8.0;
                if (op == .big_union or op == .powerset or op == .fcn_set) extra += 12.0;
                for (ctx.ids_slice(ctx.b.items[e], ctx.c.items[e])) |cid| {
                    if (sp < stk.len) {
                        stk[sp] = cid;
                        sp += 1;
                    }
                }
            },
            .field_get, .tuple_proj => if (sp < stk.len) {
                stk[sp] = ctx.a.items[e];
                sp += 1;
            },
            .if_expr => {
                extra += 2.0;
                for ([_]ExprId{ ctx.a.items[e], ctx.b.items[e], ctx.c.items[e] }) |cid| {
                    if (sp < stk.len) {
                        stk[sp] = cid;
                        sp += 1;
                    }
                }
            },
            .let_bind => {
                if (sp + 2 <= stk.len) {
                    stk[sp] = ctx.b.items[e];
                    stk[sp + 1] = ctx.c.items[e];
                    sp += 2;
                }
            },
            else => {},
        }
    }
    return extra;
}

/// DuckDB #17139 cost/selectivity score: `eval_cost / (1 - sel)` where `<`/`>` are weak prunes.
fn conj_score(ctx: anytype, id: ExprId) f64 {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    const base_cost: f64 = @floatFromInt(@max(ctx.node_size(id), 1));
    const cost: f64 = @max(0.5, base_cost + conj_extra_cost(ctx, id));
    var sel: f64 = 0.5;
    switch (ctx.tags.items[id]) {
        .bool_lit => sel = 0.01,
        .op => switch (ctx.op_of(id)) {
            .eq => sel = 0.1,
            .in_set => {
                const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
                if (args.len == 2) {
                    if (dom_mod.dom_card(&ctx.doms, ctx.meta.items[args[1]].dom)) |card| {
                        const cf: f64 = @floatFromInt(@max(card, 1));
                        sel = @min(0.45, 1.0 / cf);
                    } else sel = 0.25;
                }
            },
            .lt, .le, .gt, .ge => sel = 0.55,
            .ne, .not_in_set => sel = 0.85,
            else => sel = 0.5,
        },
        .quant_all, .quant_ex => return cost * 8.0,
        else => sel = 0.5,
    }
    return cost / (1.0 - @min(sel, 0.95));
}

fn try_order_conjuncts(ctx: anytype, id: ExprId) !ExprId {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items[id] == .op);
    assert(ctx.op_of(id) == .and_);
    const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
    if (args.len < 2) return id;
    var buf: std.ArrayList(ExprId) = .empty;
    defer buf.deinit(ctx.gpa);
    try collect_flat_op(ctx, id, .and_, &buf);
    if (buf.items.len < 2) return id;
    var changed = buf.items.len != args.len;
    var i: usize = 0;
    while (i < buf.items.len) {
        const mi = ctx.meta.items[buf.items[i]];
        if (mi.flags.may_error or mi.flags.impure or mi.dom != DomStore.bool_id) {
            i += 1;
            continue;
        }
        var j = i + 1;
        while (j < buf.items.len) : (j += 1) {
            const mj = ctx.meta.items[buf.items[j]];
            if (mj.flags.may_error or mj.flags.impure or mj.dom != DomStore.bool_id) break;
        }
        if (j - i > 1 and sort_pure_run(ctx, buf.items[i..j])) changed = true;
        i = j;
    }
    if (!changed) return id;
    return ctx.emit_op(.and_, buf.items, ctx.locs.items[id]);
}

fn sort_pure_run(ctx: anytype, run: []ExprId) bool {
    assert(run.len >= 2);
    assert(run.len < invalid);
    var changed = false;
    var i: usize = 1;
    while (i < run.len) : (i += 1) {
        const cur = run[i];
        const cur_sc = conj_score(ctx, cur);
        var k = i;
        while (k > 0 and conj_score(ctx, run[k - 1]) > cur_sc) : (k -= 1) {
            run[k] = run[k - 1];
            changed = true;
        }
        run[k] = cur;
    }
    return changed;
}
