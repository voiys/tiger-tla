//! Bounded structural proof of constant modular/affine universal quantifiers over certified
//! non-empty integer intervals (e.g. `\A x \in 0..MaxNat : Even(x + x)`).
//! Zero imports of `ast.zig` or `eval.zig`. Zero runtime recursion.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const CoreIr = core_ir.CoreIr;
const CoreOp = core_ir.CoreOp;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const invalid = core_ir.invalid_id;

const max_vars: usize = 4;
const max_subs: usize = 32;
const max_steps: u32 = 256;
const empty_env: u8 = 0xFF;

const QuantVar = struct {
    sym: SymId,
    lo: i64,
    hi: i64,
};

const SubNode = struct {
    sym: SymId,
    expr: ExprId,
    expr_env: u8,
    next: u8,
};

const SubStore = struct {
    nodes: [max_subs]SubNode = undefined,
    len: u8 = 0,

    fn lookup(self: *const SubStore, env0: u8, sym: SymId) ?struct { expr: ExprId, env: u8 } {
        assert(self.len <= max_subs);
        assert(sym != invalid);
        var cur = env0;
        var hops: u8 = 0;
        while (cur != empty_env and hops < max_subs) : (hops += 1) {
            assert(cur < self.len);
            const nd = self.nodes[cur];
            if (nd.sym == sym) return .{ .expr = nd.expr, .env = nd.expr_env };
            cur = nd.next;
        }
        return null;
    }

    fn push(self: *SubStore, sym: SymId, expr: ExprId, expr_env: u8, next: u8) ?u8 {
        assert(sym != invalid);
        assert(expr != invalid);
        if (self.len >= max_subs) return null;
        const id = self.len;
        self.nodes[id] = .{ .sym = sym, .expr = expr, .expr_env = expr_env, .next = next };
        self.len += 1;
        return id;
    }
};

inline fn checked_add(a: i128, b: i128) ?i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    comptime assert(@sizeOf(i128) == 16);
    const r = @addWithOverflow(a, b);
    return if (r[1] == 0) r[0] else null;
}

inline fn checked_sub(a: i128, b: i128) ?i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    comptime assert(@sizeOf(i128) == 16);
    const r = @subWithOverflow(a, b);
    return if (r[1] == 0) r[0] else null;
}

inline fn checked_mul(a: i128, b: i128) ?i128 {
    comptime assert(@bitSizeOf(i128) == 128);
    comptime assert(@sizeOf(i128) == 16);
    const r = @mulWithOverflow(a, b);
    return if (r[1] == 0) r[0] else null;
}

const AffineVal = struct {
    c: [max_vars]i128 = @splat(0),
    b: i128 = 0,

    fn is_const(self: AffineVal, n_vars: usize) bool {
        assert(n_vars <= max_vars);
        assert(@sizeOf(AffineVal) >= 16);
        for (self.c[0..n_vars]) |ci| {
            if (ci != 0) return false;
        }
        return true;
    }

    fn bounds(self: AffineVal, vars: []const QuantVar) ?struct { lo: i128, hi: i128 } {
        assert(vars.len <= max_vars);
        assert(@sizeOf(AffineVal) >= 16);
        var lo: i128 = self.b;
        var hi: i128 = self.b;
        for (vars, 0..) |v, i| {
            const p0 = checked_mul(self.c[i], v.lo) orelse return null;
            const p1 = checked_mul(self.c[i], v.hi) orelse return null;
            lo = checked_add(lo, @min(p0, p1)) orelse return null;
            hi = checked_add(hi, @max(p0, p1)) orelse return null;
        }
        return .{ .lo = lo, .hi = hi };
    }

    fn in_tlc_range(self: AffineVal, vars: []const QuantVar) bool {
        assert(vars.len <= max_vars);
        assert(value.tlc_int_min < value.tlc_int_max);
        const bnd = self.bounds(vars) orelse return false;
        return bnd.lo >= value.tlc_int_min and bnd.hi <= value.tlc_int_max;
    }
};

const Target = struct { expr: ExprId, env: u8 };

fn unwrap_step(
    self: *const Compiler,
    subs: *SubStore,
    expr: ExprId,
    env: u8,
) ?Target {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(subs.len <= max_subs);
    if (ci.meta[expr].flags.impure) return null;
    switch (ci.tags[expr]) {
        .local_ref => {
            const hit = subs.lookup(env, ci.a[expr]) orelse return null;
            return .{ .expr = hit.expr, .env = hit.env };
        },
        .let_bind => {
            const sym = ci.a[expr];
            if (ci.syms[sym].is_rec) return null;
            const next_env = subs.push(sym, ci.b[expr], env, env) orelse return null;
            return .{ .expr = ci.c[expr], .env = next_env };
        },
        .op_call => {
            const sinfo = ci.syms[ci.a[expr]];
            if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid or
                sinfo.def_idx >= self.model.defs.len) return null;
            const def = self.def_of(sinfo.def_idx);
            if (def.is_recursive or def.impure or def.body == invalid) return null;
            const params = self.def_params(sinfo.def_idx);
            const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
            if (params.len != args.len) return null;
            var call_env: u8 = if (sinfo.kind == .user_def) empty_env else env;
            for (params, args) |psym, arg| {
                call_env = subs.push(psym, arg, env, call_env) orelse return null;
            }
            return .{ .expr = def.body, .env = call_env };
        },
        else => return null,
    }
}

fn resolve_head(
    self: *const Compiler,
    subs: *SubStore,
    expr0: ExprId,
    env0: u8,
    vars: []const QuantVar,
) ?Target {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(vars.len <= max_vars);
    var cur: Target = .{ .expr = expr0, .env = env0 };
    var hops: u32 = 0;
    while (hops < 32) : (hops += 1) {
        if (ci.meta[cur.expr].flags.impure) return null;
        if (ci.tags[cur.expr] == .local_ref and subs.lookup(cur.env, ci.a[cur.expr]) == null) {
            return cur;
        }
        cur = unwrap_step(self, subs, cur.expr, cur.env) orelse return cur;
    }
    return null;
}

const ArithWork = union(enum) {
    eval: Target,
    neg: void,
    bin: CoreOp,
};

fn apply_affine_bin(
    op: CoreOp,
    lhs: AffineVal,
    rhs: AffineVal,
    vars: []const QuantVar,
) ?AffineVal {
    assert(vars.len <= max_vars);
    assert(value.tlc_int_min < 0);
    var out: AffineVal = .{};
    switch (op) {
        .add, .sub => {
            for (0..vars.len) |i| {
                out.c[i] = (if (op == .add)
                    checked_add(lhs.c[i], rhs.c[i])
                else
                    checked_sub(lhs.c[i], rhs.c[i])) orelse return null;
            }
            out.b = (if (op == .add)
                checked_add(lhs.b, rhs.b)
            else
                checked_sub(lhs.b, rhs.b)) orelse return null;
            return if (out.in_tlc_range(vars)) out else null;
        },
        .mul => {
            const l_const = lhs.is_const(vars.len);
            const r_const = rhs.is_const(vars.len);
            if (!l_const and !r_const) return null;
            const scale = if (l_const) lhs.b else rhs.b;
            const base = if (l_const) rhs else lhs;
            for (0..vars.len) |i| {
                out.c[i] = checked_mul(base.c[i], scale) orelse return null;
            }
            out.b = checked_mul(base.b, scale) orelse return null;
            return if (out.in_tlc_range(vars)) out else null;
        },
        .mod_op => {
            if (!rhs.is_const(vars.len)) return null;
            const m = rhs.b;
            if (m <= 0 or m > value.tlc_int_max) return null;
            for (0..vars.len) |i| {
                if (@rem(lhs.c[i], m) != 0) return null;
            }
            out.b = @mod(lhs.b, m);
            return out;
        },
        .div_floor => {
            if (!lhs.is_const(vars.len) or !rhs.is_const(vars.len)) return null;
            if (rhs.b <= 0) return null;
            out.b = @divFloor(lhs.b, rhs.b);
            return if (out.in_tlc_range(vars)) out else null;
        },
        else => return null,
    }
}

fn run_worklist(
    Work: type,
    Val: type,
    comptime step_fn: anytype,
    self: *const Compiler,
    subs: *SubStore,
    expr0: ExprId,
    env0: u8,
    vars: []const QuantVar,
) ?Val {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(vars.len <= max_vars);
    var work: [48]Work = undefined;
    var vals: [48]Val = undefined;
    var wp: usize = 1;
    var vp: usize = 0;
    work[0] = .{ .eval = .{ .expr = expr0, .env = env0 } };
    var steps: u32 = 0;
    while (wp > 0 and steps < max_steps) : (steps += 1) {
        wp -= 1;
        if (!step_fn(self, ci, subs, work[wp], vars, &work, &wp, &vals, &vp)) return null;
    }
    return if (wp == 0 and vp == 1) vals[0] else null;
}

fn step_arith_work(
    self: *const Compiler,
    ci: *const CoreIr,
    subs: *SubStore,
    item: ArithWork,
    vars: []const QuantVar,
    work: *[48]ArithWork,
    wp: *usize,
    vals: *[48]AffineVal,
    vp: *usize,
) bool {
    assert(wp.* <= work.len);
    assert(vp.* <= vals.len);
    switch (item) {
        .eval => |tgt| {
            const head = resolve_head(self, subs, tgt.expr, tgt.env, vars) orelse return false;
            return step_affine_head(self, ci, head, vars, work, wp, vals, vp);
        },
        .neg => {
            if (vp.* < 1) return false;
            var v = vals[vp.* - 1];
            for (0..vars.len) |i| v.c[i] = checked_sub(0, v.c[i]) orelse return false;
            v.b = checked_sub(0, v.b) orelse return false;
            if (!v.in_tlc_range(vars)) return false;
            vals[vp.* - 1] = v;
            return true;
        },
        .bin => |op| {
            if (vp.* < 2) return false;
            const rhs = vals[vp.* - 1];
            const lhs = vals[vp.* - 2];
            vp.* -= 2;
            vals[vp.*] = apply_affine_bin(op, lhs, rhs, vars) orelse return false;
            vp.* += 1;
            return true;
        },
    }
}

fn eval_affine(
    self: *const Compiler,
    subs: *SubStore,
    expr0: ExprId,
    env0: u8,
    vars: []const QuantVar,
) ?AffineVal {
    return run_worklist(ArithWork, AffineVal, step_arith_work, self, subs, expr0, env0, vars);
}

fn step_affine_head(
    self: *const Compiler,
    ci: *const CoreIr,
    head: Target,
    vars: []const QuantVar,
    work: *[48]ArithWork,
    wp: *usize,
    vals: *[48]AffineVal,
    vp: *usize,
) bool {
    assert(head.expr < ci.tags.len);
    assert(wp.* <= work.len);
    switch (ci.tags[head.expr]) {
        .int_lit => {
            if (vp.* >= vals.len) return false;
            const iv = ci.int_lit_val(head.expr);
            if (iv < value.tlc_int_min or iv > value.tlc_int_max) return false;
            vals[vp.*] = .{ .b = iv };
            vp.* += 1;
            return true;
        },
        .const_val => {
            if (vp.* >= vals.len) return false;
            const cp = ci.const_pool orelse self.pool;
            const ce = cp.get(ci.consts[ci.a[head.expr]]);
            if (ce.tag != .int_v or ce.i < value.tlc_int_min or ce.i > value.tlc_int_max) {
                return false;
            }
            vals[vp.*] = .{ .b = ce.i };
            vp.* += 1;
            return true;
        },
        .local_ref => {
            if (vp.* >= vals.len) return false;
            const sym = ci.a[head.expr];
            for (vars, 0..) |v, idx| {
                if (v.sym == sym) {
                    var av: AffineVal = .{};
                    av.c[idx] = 1;
                    vals[vp.*] = av;
                    vp.* += 1;
                    return true;
                }
            }
            return false;
        },
        .op => {
            const op = ci.op_of(head.expr);
            const args = ci.ids_slice(ci.b[head.expr], ci.c[head.expr]);
            if (op == .neg and args.len == 1 and wp.* + 2 <= work.len) {
                work[wp.*] = .neg;
                work[wp.* + 1] = .{ .eval = .{ .expr = args[0], .env = head.env } };
                wp.* += 2;
                return true;
            }
            if ((op == .add or op == .sub or op == .mul or op == .mod_op or op == .div_floor) and
                args.len == 2 and wp.* + 3 <= work.len)
            {
                work[wp.*] = .{ .bin = op };
                work[wp.* + 1] = .{ .eval = .{ .expr = args[1], .env = head.env } };
                work[wp.* + 2] = .{ .eval = .{ .expr = args[0], .env = head.env } };
                wp.* += 3;
                return true;
            }
            return false;
        },
        else => return false,
    }
}

fn eval_nonempty_interval(
    self: *const Compiler,
    subs: *SubStore,
    expr0: ExprId,
    env0: u8,
) ?struct { lo: i64, hi: i64 } {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(subs.len <= max_subs);
    const head = resolve_head(self, subs, expr0, env0, &.{}) orelse return null;
    switch (ci.tags[head.expr]) {
        .const_val => {
            const cp = ci.const_pool orelse self.pool;
            const raw = ci.consts[ci.a[head.expr]];
            const ce = cp.get(raw);
            if (ce.tag != .interval) return null;
            const lo = ce.i;
            const hi = cp.interval_hi(raw);
            if (hi < lo or lo < value.tlc_int_min or hi > value.tlc_int_max) return null;
            if (hi - lo >= value.tlc_int_max) return null;
            return .{ .lo = lo, .hi = hi };
        },
        .op => {
            if (ci.op_of(head.expr) != .dot_dot) return null;
            const args = ci.ids_slice(ci.b[head.expr], ci.c[head.expr]);
            if (args.len != 2) return null;
            const a = eval_affine(self, subs, args[0], head.env, &.{}) orelse return null;
            const b = eval_affine(self, subs, args[1], head.env, &.{}) orelse return null;
            const lo: i64 = @intCast(a.b);
            const hi: i64 = @intCast(b.b);
            if (hi < lo or hi - lo >= value.tlc_int_max) return null;
            return .{ .lo = lo, .hi = hi };
        },
        else => return null,
    }
}

fn eval_affine_cmp(
    op: CoreOp,
    lhs: AffineVal,
    rhs: AffineVal,
    vars: []const QuantVar,
) ?bool {
    assert(vars.len <= max_vars);
    assert(@backingInt(op) <= std.math.maxInt(u8));
    var diff: AffineVal = .{};
    for (0..vars.len) |i| {
        diff.c[i] = checked_sub(lhs.c[i], rhs.c[i]) orelse return null;
    }
    diff.b = checked_sub(lhs.b, rhs.b) orelse return null;
    const bnd = diff.bounds(vars) orelse return null;
    return switch (op) {
        .eq => if (bnd.lo == 0 and bnd.hi == 0)
            true
        else if (bnd.hi < 0 or bnd.lo > 0)
            false
        else
            null,
        .ne => if (bnd.hi < 0 or bnd.lo > 0)
            true
        else if (bnd.lo == 0 and bnd.hi == 0)
            false
        else
            null,
        .lt => if (bnd.hi < 0) true else if (bnd.lo >= 0) false else null,
        .le => if (bnd.hi <= 0) true else if (bnd.lo > 0) false else null,
        .gt => if (bnd.lo > 0) true else if (bnd.hi <= 0) false else null,
        .ge => if (bnd.lo >= 0) true else if (bnd.hi < 0) false else null,
        else => null,
    };
}

const BoolListRest = struct {
    is_and: bool,
    start: u32,
    idx: u32,
    end: u32,
    env: u8,
};

const BoolWork = union(enum) {
    eval: Target,
    not_op: void,
    list_rest: BoolListRest,
    imp_rhs: Target,
    eqv_rhs: Target,
    eqv_finish: bool,
    if_pick: struct { then_e: ExprId, else_e: ExprId, env: u8 },
};

fn step_bool_list_rest(
    ci: *const CoreIr,
    lr: BoolListRest,
    work: *[48]BoolWork,
    wp: *usize,
    vals: *[48]bool,
    vp: *usize,
) bool {
    assert(wp.* <= work.len);
    assert(vp.* <= vals.len);
    if (vp.* < 1) return false;
    const stop = if (lr.is_and) !vals[vp.* - 1] else vals[vp.* - 1];
    if (stop or lr.idx >= lr.end) return true;
    vp.* -= 1;
    if (wp.* + 2 > work.len) return false;
    work[wp.*] = .{ .list_rest = .{
        .is_and = lr.is_and,
        .start = lr.start,
        .idx = lr.idx + 1,
        .end = lr.end,
        .env = lr.env,
    } };
    work[wp.* + 1] = .{ .eval = .{
        .expr = ci.extra_ids[lr.start + lr.idx],
        .env = lr.env,
    } };
    wp.* += 2;
    return true;
}

fn step_bool_work(
    self: *const Compiler,
    ci: *const CoreIr,
    subs: *SubStore,
    item: BoolWork,
    vars: []const QuantVar,
    work: *[48]BoolWork,
    wp: *usize,
    vals: *[48]bool,
    vp: *usize,
) bool {
    assert(wp.* <= work.len);
    assert(vp.* <= vals.len);
    switch (item) {
        .eval => |tgt| {
            const head = resolve_head(self, subs, tgt.expr, tgt.env, vars) orelse return false;
            return step_bool_head(self, ci, subs, head, vars, work, wp, vals, vp);
        },
        .not_op => {
            if (vp.* < 1) return false;
            vals[vp.* - 1] = !vals[vp.* - 1];
            return true;
        },
        .list_rest => |lr| return step_bool_list_rest(ci, lr, work, wp, vals, vp),
        .imp_rhs => |rhs| {
            if (vp.* < 1) return false;
            if (!vals[vp.* - 1]) {
                vals[vp.* - 1] = true;
                return true;
            }
            vp.* -= 1;
            if (wp.* >= work.len) return false;
            work[wp.*] = .{ .eval = rhs };
            wp.* += 1;
            return true;
        },
        .eqv_rhs => |rhs| {
            if (vp.* < 1) return false;
            const lhs = vals[vp.* - 1];
            vp.* -= 1;
            return push_bool_pair(work, wp, .{ .eqv_finish = lhs }, rhs);
        },
        .eqv_finish => |lhs| {
            if (vp.* < 1) return false;
            vals[vp.* - 1] = (lhs == vals[vp.* - 1]);
            return true;
        },
        .if_pick => |ip| {
            if (vp.* < 1 or wp.* >= work.len) return false;
            const c = vals[vp.* - 1];
            vp.* -= 1;
            work[wp.*] = .{ .eval = .{
                .expr = if (c) ip.then_e else ip.else_e,
                .env = ip.env,
            } };
            wp.* += 1;
            return true;
        },
    }
}

fn eval_const_bool(
    self: *const Compiler,
    subs: *SubStore,
    expr0: ExprId,
    env0: u8,
    vars: []const QuantVar,
) ?bool {
    return run_worklist(BoolWork, bool, step_bool_work, self, subs, expr0, env0, vars);
}

fn step_bool_head(
    self: *const Compiler,
    ci: *const CoreIr,
    subs: *SubStore,
    head: Target,
    vars: []const QuantVar,
    work: *[48]BoolWork,
    wp: *usize,
    vals: *[48]bool,
    vp: *usize,
) bool {
    assert(head.expr < ci.tags.len);
    assert(wp.* <= work.len);
    switch (ci.tags[head.expr]) {
        .bool_lit => {
            if (vp.* >= vals.len) return false;
            vals[vp.*] = ci.a[head.expr] != 0;
            vp.* += 1;
            return true;
        },
        .const_val => {
            if (vp.* >= vals.len) return false;
            const cp = ci.const_pool orelse self.pool;
            const ce = cp.get(ci.consts[ci.a[head.expr]]);
            if (ce.tag != .bool_v) return false;
            vals[vp.*] = ce.i != 0;
            vp.* += 1;
            return true;
        },
        .if_expr => {
            if (wp.* + 2 > work.len) return false;
            work[wp.*] = .{ .if_pick = .{
                .then_e = ci.b[head.expr],
                .else_e = ci.c[head.expr],
                .env = head.env,
            } };
            work[wp.* + 1] = .{ .eval = .{ .expr = ci.a[head.expr], .env = head.env } };
            wp.* += 2;
            return true;
        },
        .op => return step_bool_op(self, ci, subs, head, vars, work, wp, vals, vp),
        else => return false,
    }
}

fn push_bool_pair(
    work: *[48]BoolWork,
    wp: *usize,
    cont: BoolWork,
    first: Target,
) bool {
    assert(wp.* <= work.len);
    assert(first.expr != invalid);
    if (wp.* + 2 > work.len) return false;
    work[wp.*] = cont;
    work[wp.* + 1] = .{ .eval = first };
    wp.* += 2;
    return true;
}

fn step_bool_op(
    self: *const Compiler,
    ci: *const CoreIr,
    subs: *SubStore,
    head: Target,
    vars: []const QuantVar,
    work: *[48]BoolWork,
    wp: *usize,
    vals: *[48]bool,
    vp: *usize,
) bool {
    assert(ci.tags[head.expr] == .op);
    assert(wp.* <= work.len);
    const op = ci.op_of(head.expr);
    const start = ci.b[head.expr];
    const len = ci.c[head.expr];
    const args = ci.ids_slice(start, len);
    switch (op) {
        .not_op => {
            if (args.len != 1) return false;
            return push_bool_pair(work, wp, .not_op, .{ .expr = args[0], .env = head.env });
        },
        .and_, .or_ => {
            if (args.len == 0) {
                if (vp.* >= vals.len) return false;
                vals[vp.*] = (op == .and_);
                vp.* += 1;
                return true;
            }
            const cont: BoolWork = .{ .list_rest = .{
                .is_and = op == .and_,
                .start = start,
                .idx = 1,
                .end = len,
                .env = head.env,
            } };
            return push_bool_pair(work, wp, cont, .{ .expr = args[0], .env = head.env });
        },
        .imp, .eqv => {
            if (args.len != 2) return false;
            const rhs: Target = .{ .expr = args[1], .env = head.env };
            const cont: BoolWork = if (op == .imp) .{ .imp_rhs = rhs } else .{ .eqv_rhs = rhs };
            return push_bool_pair(work, wp, cont, .{ .expr = args[0], .env = head.env });
        },
        .eq, .ne, .lt, .le, .gt, .ge => {
            if (args.len != 2 or vp.* >= vals.len) return false;
            const lhs = eval_affine(self, subs, args[0], head.env, vars) orelse return false;
            const rhs = eval_affine(self, subs, args[1], head.env, vars) orelse return false;
            vals[vp.*] = eval_affine_cmp(op, lhs, rhs, vars) orelse return false;
            vp.* += 1;
            return true;
        },
        .in_set, .not_in_set => return eval_affine_in_set(
            self,
            subs,
            op == .in_set,
            args,
            head.env,
            vars,
            vals,
            vp,
        ),
        else => return false,
    }
}

fn eval_affine_in_set(
    self: *const Compiler,
    subs: *SubStore,
    want_in: bool,
    args: []const ExprId,
    env: u8,
    vars: []const QuantVar,
    vals: *[48]bool,
    vp: *usize,
) bool {
    assert(vars.len <= max_vars);
    assert(vp.* <= vals.len);
    if (args.len != 2 or vp.* >= vals.len) return false;
    const lhs = eval_affine(self, subs, args[0], env, vars) orelse return false;
    const iv = eval_nonempty_interval(self, subs, args[1], env) orelse return false;
    const bnd = lhs.bounds(vars) orelse return false;
    const inside: bool = if (bnd.lo >= iv.lo and bnd.hi <= iv.hi)
        true
    else if (bnd.hi < iv.lo or bnd.lo > iv.hi)
        false
    else
        return false;
    vals[vp.*] = if (want_in) inside else !inside;
    vp.* += 1;
    return true;
}

/// Attempts a bounded O(|expr|) proof that `\A x \in lo..hi : P(x)` is unconditionally TRUE
/// with zero runtime errors (including 32-bit overflow). Emits `TRUE` on proof, else declines.
pub fn try_prove_const_quant(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(set_expr < ci.tags.len);
    const t = self.tasks.items[ti];
    if (!is_forall or t.primed or self.model.any_shadowed_ops != 0) return false;
    if (ci.meta[t.expr].flags.impure) return false;
    const mi = self.analyze_mask(t.expr, false);
    if (!mi.parallel_safe or !mi.closed or mi.read_cur != 0 or mi.read_nxt != 0) return false;

    var subs: SubStore = .{};
    var vars: [max_vars]QuantVar = undefined;
    var n_vars: usize = 0;
    var cur_sym = q_sym;
    var cur_set = set_expr;
    var cur_body = body;
    var cur_env: u8 = empty_env;
    while (n_vars < max_vars) {
        const iv = eval_nonempty_interval(self, &subs, cur_set, cur_env) orelse return false;
        for (vars[0..n_vars]) |prev| {
            if (prev.sym == cur_sym) return false;
        }
        vars[n_vars] = .{ .sym = cur_sym, .lo = iv.lo, .hi = iv.hi };
        n_vars += 1;
        const next_head = resolve_head(self, &subs, cur_body, cur_env, vars[0..n_vars]) orelse
            return false;
        cur_body = next_head.expr;
        cur_env = next_head.env;
        if (ci.tags[cur_body] == .quant_all and n_vars < max_vars) {
            cur_sym = ci.a[cur_body];
            cur_set = ci.b[cur_body];
            cur_body = ci.c[cur_body];
            continue;
        }
        break;
    }
    const proved = eval_const_bool(self, &subs, cur_body, cur_env, vars[0..n_vars]) orelse
        return false;
    if (!proved) return false;
    try self.emit_const_and_pop(self.pool.mk_bool(true), t.expr);
    return true;
}
