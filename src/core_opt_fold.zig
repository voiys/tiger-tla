//! Pass 2 (hygienic `LET`/lambda/small-op inlining, dead `LET` drop, `tuple_proj(tuple, i)`)
//! and Pass 3 (bounded constant folding over a dedicated `ValuePool`, zero `ModelEnv` call).
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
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
    if (tag == .apply_expr) return beta_reduce_lambda(ctx, id);
    if (tag == .op_call) return inline_small_op(ctx, id);
    return id;
}

fn inline_let(ctx: anytype, id: ExprId, refs: []const u32) !ExprId {
    assert(ctx.tags.items[id] == .let_bind);
    const sym = ctx.a.items[id];
    assert(sym < ctx.syms.items.len);
    if (sym >= refs.len) return id;
    const val = ctx.b.items[id];
    const body = ctx.c.items[id];
    const vf = ctx.meta.items[val].flags;
    if (ctx.syms.items[sym].is_rec or vf.may_error or vf.impure) return id;
    const rc = refs[sym];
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
    const ps = ctx.extra_syms.items[ps_start .. ps_start + ctx.b.items[callee]];
    const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
    if (ps.len != args.len) return id;
    const loc = ctx.locs.items[id];
    var body = ctx.c.items[callee];
    var k = ps.len;
    while (k > 0) {
        k -= 1;
        body = try bind_call_arg(ctx, body, ps[k], args[k], loc, true);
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
    const ps = ctx.extra_syms.items[def.params.start .. def.params.start + def.params.len];
    const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
    if (ps.len != args.len or ctx.node_size(def.body) > ctx.budget.max_inline_size) return id;
    const loc = ctx.locs.items[id];
    var body = def.body;
    var k = ps.len;
    if (ps.len == 0) {
        body = try ctx.subst_sym_clone(body, invalid, invalid);
    }
    while (k > 0) {
        k -= 1;
        body = try bind_call_arg(ctx, body, ps[k], args[k], loc, false);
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
