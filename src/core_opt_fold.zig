//! Pass 2 (hygienic `LET`/lambda/small-op inlining, dead `LET` drop, `tuple_proj(tuple, i)`)
//! and Pass 3 (bounded constant folding over a dedicated `ValuePool`, zero `ModelEnv` call).
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const compact_mod = @import("core_opt_compact.zig");
const dom_mod = @import("core_opt_pins.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const SrcLoc = core_ir.SrcLoc;
const invalid = core_ir.invalid_id;

fn is_atomic(ctx: anytype, id: ExprId) bool {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    return switch (ctx.tags.items[id]) {
        .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .local_ref => true,
        else => false,
    };
}

pub fn pass2_inline_node(ctx: anytype, id: ExprId, refs: []const u32) !ExprId {
    assert(id < ctx.tags.items.len);
    assert(refs.len <= ctx.syms.items.len);
    const tag = ctx.tags.items[id];
    if (tag == .let_bind) return inline_let(ctx, id, refs);
    if (tag == .tuple_proj) return inline_tuple_proj(ctx, id);
    if (tag == .field_get) return inline_field_get(ctx, id);
    if (tag == .apply_expr) return beta_reduce_lambda(ctx, id);
    if (tag == .op_call) return inline_small_op(ctx, id);
    return id;
}

fn match_record_field(ctx: anytype, rec: ExprId, want: u32) ?ExprId {
    assert(rec < ctx.tags.items.len);
    assert(ctx.tags.items[rec] == .record);
    const fs = ctx.fields.items[ctx.a.items[rec] .. ctx.a.items[rec] + ctx.b.items[rec]];
    var match_e: ExprId = invalid;
    for (fs) |f| {
        if (f.name == want) {
            if (match_e != invalid) return null;
            match_e = f.expr;
        } else {
            const ff = ctx.meta.items[f.expr].flags;
            if (ff.may_error or ff.impure) return null;
        }
    }
    return if (match_e != invalid) match_e else null;
}

fn peel_let_wraps(
    ctx: anytype,
    expr0: ExprId,
    wraps: *[12]ExprId,
) ?struct { cur: ExprId, nw: usize } {
    assert(expr0 < ctx.tags.items.len);
    assert(wraps.len == 12);
    var nw: usize = 0;
    var cur = expr0;
    while (ctx.tags.items[cur] == .let_bind and nw < wraps.len) {
        if (ctx.syms.items[ctx.a.items[cur]].is_rec) return null;
        wraps[nw] = cur;
        nw += 1;
        cur = ctx.c.items[cur];
    }
    return .{ .cur = cur, .nw = nw };
}

fn rewrap_lets(ctx: anytype, wraps: []const ExprId, res0: ExprId) !ExprId {
    assert(res0 < ctx.tags.items.len);
    assert(wraps.len <= 12);
    var res = res0;
    var k = wraps.len;
    while (k > 0) {
        k -= 1;
        const lb = wraps[k];
        res = try ctx.emit(.let_bind, ctx.a.items[lb], ctx.b.items[lb], res, ctx.locs.items[lb]);
    }
    return res;
}

fn project_record_leaf(ctx: anytype, expr0: ExprId, want: u32) !?ExprId {
    assert(expr0 < ctx.tags.items.len);
    assert(want != invalid);
    var wraps: [12]ExprId = undefined;
    const p = peel_let_wraps(ctx, expr0, &wraps) orelse return null;
    if (ctx.tags.items[p.cur] != .record) return null;
    const res = match_record_field(ctx, p.cur, want) orelse return null;
    return try rewrap_lets(ctx, wraps[0..p.nw], res);
}

fn project_let_record(ctx: anytype, expr0: ExprId, want: u32) !?ExprId {
    assert(expr0 < ctx.tags.items.len);
    assert(want != invalid);
    if (try project_record_leaf(ctx, expr0, want)) |proj| return proj;
    var wraps: [12]ExprId = undefined;
    const p = peel_let_wraps(ctx, expr0, &wraps) orelse return null;
    if (ctx.tags.items[p.cur] != .if_expr) return null;
    const tb = ctx.b.items[p.cur];
    const eb = ctx.c.items[p.cur];
    const tp = try project_record_leaf(ctx, tb, want);
    const ep = try project_record_leaf(ctx, eb, want);
    if (tp == null and ep == null) return null;
    const loc = ctx.locs.items[p.cur];
    const n_then = tp orelse try ctx.emit(.field_get, tb, want, 0, loc);
    const n_else = ep orelse try ctx.emit(.field_get, eb, want, 0, loc);
    const res = try ctx.emit(.if_expr, ctx.a.items[p.cur], n_then, n_else, loc);
    return try rewrap_lets(ctx, wraps[0..p.nw], res);
}

fn inline_field_get(ctx: anytype, id: ExprId) !ExprId {
    assert(ctx.tags.items[id] == .field_get);
    assert(id < ctx.tags.items.len);
    const proj = (try project_let_record(ctx, ctx.a.items[id], ctx.b.items[id])) orelse return id;
    ctx.stats.inlined += 1;
    return proj;
}

fn find_only_field_use(ctx: anytype, root: ExprId, sym: core_ir.SymId) !?u32 {
    assert(root < ctx.tags.items.len);
    assert(sym < ctx.syms.items.len);
    var stk: std.ArrayList(ExprId) = .empty;
    defer stk.deinit(ctx.gpa);
    try stk.append(ctx.gpa, root);
    var want: u32 = invalid;
    var steps: u32 = 0;
    while (stk.pop()) |cur| {
        steps += 1;
        if (steps > 256) return null;
        const tag = ctx.tags.items[cur];
        if (tag == .local_ref) {
            if (ctx.a.items[cur] == sym) return null;
            continue;
        }
        if (tag == .field_get and ctx.tags.items[ctx.a.items[cur]] == .local_ref and
            ctx.a.items[ctx.a.items[cur]] == sym)
        {
            const fnm = ctx.b.items[cur];
            if (want == invalid) {
                want = fnm;
            } else if (want != fnm) {
                return null;
            }
            continue;
        }
        if ((tag == .let_bind or tag == .quant_all or tag == .quant_ex or
            tag == .choose or tag == .set_filter or tag == .set_map) and
            ctx.a.items[cur] == sym)
        {
            try stk.append(ctx.gpa, ctx.b.items[cur]);
            continue;
        }
        if (tag == .temporal_quant and ctx.a.items[cur] == sym) continue;
        if (tag == .lambda) {
            const s = ctx.a.items[cur];
            var shadowed = false;
            for (ctx.extra_syms.items[s .. s + ctx.b.items[cur]]) |ps| {
                if (ps == sym) shadowed = true;
            }
            if (shadowed) continue;
        }
        if (tag == .fcn_def) {
            const fd = ctx.fcn_defs.items[ctx.a.items[cur]];
            try stk.append(ctx.gpa, fd.set_expr);
            if (fd.sym != sym and fd.rec_sym != sym) try stk.append(ctx.gpa, fd.body);
            continue;
        }
        if (tag == .except_one) {
            const es = ctx.except_steps.items[ctx.a.items[cur]];
            try stk.append(ctx.gpa, es.base);
            if (!es.is_field) try stk.append(ctx.gpa, es.key_or_field);
            if (es.val_sym != sym) try stk.append(ctx.gpa, es.val_expr);
            continue;
        }
        try compact_mod.push_children_list(ctx, cur, &stk);
    }
    return if (want != invalid) want else null;
}

fn scalar_replace_let_record(
    ctx: anytype,
    id: ExprId,
    sym: core_ir.SymId,
    val: ExprId,
    body: ExprId,
) !ExprId {
    assert(ctx.tags.items[id] == .let_bind);
    assert(sym < ctx.syms.items.len);
    const want = (try find_only_field_use(ctx, body, sym)) orelse return id;
    const proj = (try project_let_record(ctx, val, want)) orelse return id;
    const loc = ctx.locs.items[id];
    const nsym = try ctx.add_sym(ctx.syms.items[sym]);
    const nref = try ctx.emit(.local_ref, nsym, 0, 0, loc);
    const nbody = try compact_mod.subst_field_hygienic(ctx, body, sym, want, nref);
    ctx.stats.inlined += 1;
    return ctx.emit(.let_bind, nsym, proj, nbody, loc);
}

fn inline_let(ctx: anytype, id: ExprId, refs: []const u32) !ExprId {
    assert(ctx.tags.items[id] == .let_bind);
    const sym = ctx.a.items[id];
    assert(sym < ctx.syms.items.len);
    if (sym >= refs.len) return id;
    const val = ctx.b.items[id];
    const body = ctx.c.items[id];
    if (ctx.syms.items[sym].is_rec) return id;
    const vf = ctx.meta.items[val].flags;
    const rc = refs[sym];
    if (vf.may_error or vf.impure) {
        if (rc >= 1 and !vf.impure) return scalar_replace_let_record(ctx, id, sym, val, body);
        return id;
    }
    if (rc == 0) {
        ctx.stats.inlined += 1;
        return body;
    }
    if (rc == 1 or is_atomic(ctx, val) or ctx.node_size(val) <= ctx.budget.max_inline_size) {
        ctx.stats.inlined += 1;
        return ctx.subst_sym_clone(body, sym, val);
    }
    return id;
}

fn inline_tuple_proj(ctx: anytype, id: ExprId) ExprId {
    assert(ctx.tags.items[id] == .tuple_proj);
    const tup = ctx.a.items[id];
    const idx = ctx.b.items[id];
    if (ctx.tags.items[tup] != .op or ctx.op_of(tup) != .tuple) return id;
    const args = ctx.ids_slice(ctx.b.items[tup], ctx.c.items[tup]);
    if (idx >= args.len) return id;
    for (args, 0..) |a, j| {
        if (j == idx) continue;
        const af = ctx.meta.items[a].flags;
        if (af.may_error or af.impure) return id;
    }
    ctx.stats.inlined += 1;
    return args[idx];
}

fn bind_call_arg(
    ctx: anytype,
    body_in: ExprId,
    param: core_ir.SymId,
    arg: ExprId,
    loc: SrcLoc,
    check_size: bool,
) !ExprId {
    const af = ctx.meta.items[arg].flags;
    const inline_ok = !af.may_error and !af.impure and
        (!check_size or is_atomic(ctx, arg) or ctx.node_size(arg) <= ctx.budget.max_inline_size);
    if (inline_ok) return ctx.subst_sym_clone(body_in, param, arg);
    if (!af.impure) {
        if (try find_only_field_use(ctx, body_in, param)) |want| {
            if (try project_let_record(ctx, arg, want)) |proj| {
                const fsym = try ctx.add_sym(ctx.syms.items[param]);
                const fref = try ctx.emit(.local_ref, fsym, 0, 0, loc);
                const body = try compact_mod.subst_field_hygienic(ctx, body_in, param, want, fref);
                return ctx.emit(.let_bind, fsym, proj, body, loc);
            }
        }
    }
    const fsym = try ctx.add_sym(ctx.syms.items[param]);
    const fref = try ctx.emit(.local_ref, fsym, 0, 0, loc);
    const body = try ctx.subst_sym_clone(body_in, param, fref);
    return ctx.emit(.let_bind, fsym, arg, body, loc);
}

fn beta_reduce_lambda(ctx: anytype, id: ExprId) !ExprId {
    assert(ctx.tags.items[id] == .apply_expr);
    const callee = ctx.a.items[id];
    if (ctx.tags.items[callee] != .lambda) return id;
    const ps_start = ctx.a.items[callee];
    const ps_len = ctx.b.items[callee];
    const args_start = ctx.b.items[id];
    const args_len = ctx.c.items[id];
    if (ps_len != args_len) return id;
    const loc = ctx.locs.items[id];
    var body = ctx.c.items[callee];
    var k: usize = ps_len;
    while (k > 0) {
        k -= 1;
        const pk = ctx.extra_syms.items[ps_start + k];
        const ak = ctx.extra_ids.items[args_start + k];
        body = try bind_call_arg(ctx, body, pk, ak, loc, true);
    }
    ctx.stats.inlined += 1;
    return body;
}

fn inline_small_op(ctx: anytype, id: ExprId) !ExprId {
    assert(ctx.tags.items[id] == .op_call);
    const sinfo = ctx.syms.items[ctx.a.items[id]];
    if (sinfo.is_rec or sinfo.def_idx == invalid or sinfo.def_idx >= ctx.defs.len) return id;
    const def = ctx.defs[sinfo.def_idx];
    if (def.is_recursive or def.impure) return id;
    const ps_start = def.params.start;
    const ps_len = def.params.len;
    const args_start = ctx.b.items[id];
    const args_len = ctx.c.items[id];
    if (ps_len != args_len or ctx.node_size(def.body) > ctx.budget.max_inline_size) return id;
    const loc = ctx.locs.items[id];
    var body = def.body;
    var k: usize = ps_len;
    if (ps_len == 0) {
        body = try ctx.subst_sym_clone(body, invalid, invalid);
    }
    while (k > 0) {
        k -= 1;
        const pk = ctx.extra_syms.items[ps_start + k];
        const ak = ctx.extra_ids.items[args_start + k];
        body = try bind_call_arg(ctx, body, pk, ak, loc, false);
    }
    ctx.stats.inlined += 1;
    return body;
}

fn lit_bool(ctx: anytype, id: ExprId) ?bool {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.a.items.len);
    const cp = ctx.const_pool orelse ctx.pool;
    return switch (ctx.tags.items[id]) {
        .bool_lit => ctx.a.items[id] != 0,
        .const_val => dom_mod.safe_bool_of(cp, ctx.consts.items[ctx.a.items[id]]),
        else => null,
    };
}

fn lit_int(ctx: anytype, id: ExprId) ?i64 {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.b.items.len);
    const cp = ctx.const_pool orelse ctx.pool;
    const iv = switch (ctx.tags.items[id]) {
        .int_lit => ctx.int_lit_val(id),
        .const_val => dom_mod.safe_int_of(cp, ctx.consts.items[ctx.a.items[id]]) orelse return null,
        else => return null,
    };
    if (iv < value.tlc_int_min or iv > value.tlc_int_max) return null;
    return iv;
}

pub fn pass3_fold_node(ctx: anytype, id: ExprId) !ExprId {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    const tag = ctx.tags.items[id];
    const loc = ctx.locs.items[id];
    if (tag == .if_expr) {
        if (lit_bool(ctx, ctx.a.items[id])) |cb| {
            ctx.stats.folded += 1;
            return if (cb) ctx.b.items[id] else ctx.c.items[id];
        }
        return id;
    }
    if (tag != .op) return id;
    const op = ctx.op_of(id);
    const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
    return switch (op) {
        .not_op => if (args.len == 1) blk: {
            const b = lit_bool(ctx, args[0]) orelse break :blk id;
            ctx.stats.folded += 1;
            break :blk try ctx.emit(.bool_lit, @intFromBool(!b), 0, 0, loc);
        } else id,
        .and_, .or_ => fold_bool_list(ctx, op == .and_, args, loc, id),
        .imp => fold_imp(ctx, args, loc, id),
        .eqv => if (args.len == 2) blk: {
            const a = lit_bool(ctx, args[0]) orelse break :blk id;
            const b = lit_bool(ctx, args[1]) orelse break :blk id;
            ctx.stats.folded += 1;
            break :blk try ctx.emit(.bool_lit, @intFromBool(a == b), 0, 0, loc);
        } else id,
        .neg => if (args.len == 1) blk: {
            const x = lit_int(ctx, args[0]) orelse break :blk id;
            if (x == std.math.minInt(i64) or -x < value.tlc_int_min or -x > value.tlc_int_max) {
                break :blk id;
            }
            ctx.stats.folded += 1;
            break :blk try ctx.emit_int(-x, loc);
        } else id,
        .add, .sub, .mul, .div_floor, .div_real, .mod_op, .pow_op => fold_arith(
            ctx,
            op,
            args,
            loc,
            id,
        ),
        .eq, .ne, .lt, .le, .gt, .ge => fold_cmp(ctx, op, args, loc, id),
        .in_set, .not_in_set => fold_in_set(ctx, op == .in_set, args, loc, id),
        else => id,
    };
}

fn fold_bool_list(
    ctx: anytype,
    is_and: bool,
    args: []const ExprId,
    loc: SrcLoc,
    orig: ExprId,
) !ExprId {
    assert(orig < ctx.tags.items.len);
    for (args) |a| {
        if (ctx.meta.items[a].dom != core_ir.DomStore.bool_id) return orig;
    }
    const unit = is_and;
    const absorb = !is_and;
    var kept: std.ArrayList(ExprId) = .empty;
    defer kept.deinit(ctx.gpa);
    var prefix_pure = true;
    var changed = false;
    for (args) |a| {
        if (lit_bool(ctx, a)) |bv| {
            if (bv == absorb) {
                if (prefix_pure) {
                    ctx.stats.folded += 1;
                    return ctx.emit(.bool_lit, @intFromBool(absorb), 0, 0, loc);
                }
            } else {
                changed = true;
                continue;
            }
        }
        const af = ctx.meta.items[a].flags;
        if (af.may_error or af.impure) prefix_pure = false;
        try kept.append(ctx.gpa, a);
    }
    if (!changed) return orig;
    ctx.stats.folded += 1;
    if (kept.items.len == 0) return ctx.emit(.bool_lit, @intFromBool(unit), 0, 0, loc);
    if (kept.items.len == 1) return kept.items[0];
    return ctx.emit_op(if (is_and) .and_ else .or_, kept.items, loc);
}

fn fold_imp(ctx: anytype, args: []const ExprId, loc: SrcLoc, orig: ExprId) !ExprId {
    assert(orig < ctx.tags.items.len);
    if (args.len != 2) return orig;
    if (ctx.meta.items[args[0]].dom != core_ir.DomStore.bool_id or
        ctx.meta.items[args[1]].dom != core_ir.DomStore.bool_id) return orig;
    if (lit_bool(ctx, args[0])) |a| {
        ctx.stats.folded += 1;
        return if (!a) ctx.emit(.bool_lit, 1, 0, 0, loc) else args[1];
    }
    const af = ctx.meta.items[args[0]].flags;
    if (!af.may_error and !af.impure) {
        if (lit_bool(ctx, args[1])) |b| {
            if (b) {
                ctx.stats.folded += 1;
                return ctx.emit(.bool_lit, 1, 0, 0, loc);
            }
        }
    }
    return orig;
}

fn fold_arith(
    ctx: anytype,
    op: CoreOp,
    args: []const ExprId,
    loc: SrcLoc,
    orig: ExprId,
) !ExprId {
    assert(orig < ctx.tags.items.len);
    if (args.len != 2) return orig;
    const x = lit_int(ctx, args[0]) orelse return orig;
    const y = lit_int(ctx, args[1]) orelse return orig;
    const out: i64 = switch (op) {
        .add => std.math.add(i64, x, y) catch return orig,
        .sub => std.math.sub(i64, x, y) catch return orig,
        .mul => std.math.mul(i64, x, y) catch return orig,
        .div_floor => if (y == 0 or (x == std.math.minInt(i64) and y == -1))
            return orig
        else
            @divFloor(x, y),
        .div_real => if (y == 0 or (x == std.math.minInt(i64) and y == -1) or @rem(x, y) != 0)
            return orig
        else
            @divTrunc(x, y),
        .mod_op => if (y <= 0) return orig else @mod(x, y),
        .pow_op => if (y < 0 or (x == 0 and y == 0))
            return orig
        else
            std.math.powi(i64, x, y) catch return orig,
        else => return orig,
    };
    if (out < value.tlc_int_min or out > value.tlc_int_max) return orig;
    ctx.stats.folded += 1;
    return ctx.emit_int(out, loc);
}

fn fold_cmp(
    ctx: anytype,
    op: CoreOp,
    args: []const ExprId,
    loc: SrcLoc,
    orig: ExprId,
) !ExprId {
    assert(orig < ctx.tags.items.len);
    if (args.len != 2) return orig;
    if (lit_int(ctx, args[0])) |x| {
        if (lit_int(ctx, args[1])) |y| {
            const res = switch (op) {
                .eq => x == y,
                .ne => x != y,
                .lt => x < y,
                .le => x <= y,
                .gt => x > y,
                .ge => x >= y,
                else => unreachable,
            };
            ctx.stats.folded += 1;
            return ctx.emit(.bool_lit, @intFromBool(res), 0, 0, loc);
        }
    }
    if (op == .eq or op == .ne) {
        if (lit_bool(ctx, args[0])) |a| {
            if (lit_bool(ctx, args[1])) |b| {
                ctx.stats.folded += 1;
                return ctx.emit(.bool_lit, @intFromBool((a == b) == (op == .eq)), 0, 0, loc);
            }
        }
    }
    return orig;
}

fn fold_in_set(
    ctx: anytype,
    is_in: bool,
    args: []const ExprId,
    loc: SrcLoc,
    orig: ExprId,
) !ExprId {
    assert(orig < ctx.tags.items.len);
    if (args.len != 2) return orig;
    const x = lit_int(ctx, args[0]) orelse return orig;
    if (ctx.tags.items[args[1]] != .op) return orig;
    const sop = ctx.op_of(args[1]);
    const sargs = ctx.ids_slice(ctx.b.items[args[1]], ctx.c.items[args[1]]);
    if (sop == .dot_dot and sargs.len == 2) {
        const lo = lit_int(ctx, sargs[0]) orelse return orig;
        const hi = lit_int(ctx, sargs[1]) orelse return orig;
        const hit = x >= lo and x <= hi;
        ctx.stats.folded += 1;
        return ctx.emit(.bool_lit, @intFromBool(hit == is_in), 0, 0, loc);
    }
    if (sop == .set_enum and sargs.len <= 64) {
        var hit = false;
        for (sargs) |el| {
            const ev = lit_int(ctx, el) orelse return orig;
            if (ev == x) hit = true;
        }
        ctx.stats.folded += 1;
        return ctx.emit(.bool_lit, @intFromBool(hit == is_in), 0, 0, loc);
    }
    return orig;
}
