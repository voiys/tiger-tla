//! Sound totality prover for compiled live atoms under model invariants.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;

pub const max_vars: usize = 64;
const max_steps: u32 = 2048;
const max_binds: usize = 16;
const max_frames: usize = 64;

pub const ScalarKind = enum(u8) {
    unknown,
    boolean,
    int_range,
    string,
    model_val,
};

pub const ElemTy = struct {
    kind: ScalarKind = .unknown,
    lo: i64 = 0,
    hi: i64 = 0,

    fn is_known(self: ElemTy) bool {
        assert(@sizeOf(ElemTy) <= 24);
        assert(self.kind != .int_range or self.lo <= self.hi);
        return self.kind != .unknown;
    }

    fn compat(a: ElemTy, b: ElemTy) bool {
        assert(a.kind != .int_range or a.lo <= a.hi);
        assert(b.kind != .int_range or b.lo <= b.hi);
        return a.kind != .unknown and a.kind == b.kind;
    }

    fn join(a: ElemTy, b: ElemTy) ElemTy {
        assert(a.kind != .int_range or a.lo <= a.hi);
        assert(b.kind != .int_range or b.lo <= b.hi);
        if (a.kind != b.kind) return .{};
        if (a.kind == .int_range) {
            return .{ .kind = .int_range, .lo = @min(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
        }
        return a;
    }
};

pub const AbsTy = struct {
    kind: enum(u8) { unknown, scalar, fcn, tuple, primed } = .unknown,
    elem: ElemTy = .{},
    dom_set: ValueId = none,
    var_idx: u16 = 0,
    vars_mask: u64 = 0,
    primed_mask: u64 = 0,
    tuple_sig: u64 = 0,

    fn from_elem(e: ElemTy) AbsTy {
        assert(e.kind != .int_range or e.lo <= e.hi);
        assert(@sizeOf(AbsTy) <= 64);
        return if (e.is_known()) .{ .kind = .scalar, .elem = e } else .{};
    }

    fn is_bool(self: AbsTy) bool {
        assert(@sizeOf(AbsTy) <= 64);
        assert(self.kind != .scalar or self.elem.is_known());
        return self.kind == .scalar and self.elem.kind == .boolean;
    }

    fn is_int(self: AbsTy) bool {
        assert(@sizeOf(AbsTy) <= 64);
        assert(self.kind != .scalar or self.elem.is_known());
        return self.kind == .scalar and self.elem.kind == .int_range;
    }

    fn is_safe_finite(self: AbsTy) bool {
        assert(@sizeOf(AbsTy) <= 64);
        assert(self.kind != .scalar or self.elem.is_known());
        return switch (self.kind) {
            .scalar => self.elem.is_known(),
            .fcn => self.dom_set != none and self.elem.is_known(),
            .tuple => self.primed_mask == 0,
            .unknown, .primed => false,
        };
    }
};

const ValRes = struct {
    ty: AbsTy = .{},
    bound_set: ValueId = none,
    must_write: u64 = 0,
};

const Bind = struct {
    sym: SymId,
    ty: AbsTy,
    bound_set: ValueId,
};

const Frame = struct {
    expr: ExprId,
    allow_nxt: bool,
    arg_idx: u16 = 0,
    bind_base: u8 = 0,
    res_base: u16 = 0,
    in_body: bool = false,
};

const EvalState = struct {
    frames: [max_frames]Frame = undefined,
    fsp: usize = 0,
    res_stk: [128]ValRes = undefined,
    rsp: usize = 0,
    binds: [max_binds]Bind = undefined,
    bsp: usize = 0,

    fn push_frame(self: *EvalState, expr: ExprId, allow_nxt: bool) bool {
        assert(self.fsp <= max_frames);
        assert(self.bsp <= max_binds);
        if (self.fsp >= max_frames) return false;
        self.frames[self.fsp] = .{
            .expr = expr,
            .allow_nxt = allow_nxt,
            .bind_base = @intCast(self.bsp),
            .res_base = @intCast(self.rsp),
        };
        self.fsp += 1;
        return true;
    }

    fn push_res(self: *EvalState, base: usize, val: ValRes) bool {
        assert(base <= self.rsp);
        assert(self.rsp <= self.res_stk.len);
        if (base >= self.res_stk.len) return false;
        self.res_stk[base] = val;
        self.rsp = base + 1;
        return true;
    }
};

fn classify_val(pool: *const ValuePool, v: ValueId) ElemTy {
    assert(v != none);
    assert(pool.consistent());
    const e = pool.get(v);
    return switch (e.tag) {
        .bool_v => .{ .kind = .boolean },
        .int_v => if (e.i >= value.tlc_int_min and e.i <= value.tlc_int_max)
            .{ .kind = .int_range, .lo = e.i, .hi = e.i }
        else
            .{},
        .str_v => .{ .kind = .string },
        .model_v => .{ .kind = .model_val },
        else => .{},
    };
}

fn classify_set(pool: *const ValuePool, s: ValueId) struct {
    elem: ElemTy = .{},
    non_empty: bool = false,
    valid: bool = false,
} {
    assert(s != none);
    assert(pool.consistent());
    const e = pool.get(s);
    if (e.tag == .interval) {
        const lo = e.i;
        const hi = pool.interval_hi(s);
        if (lo < value.tlc_int_min or hi > value.tlc_int_max) return .{};
        if (hi < lo) return .{ .valid = true };
        if (@as(i128, hi) - @as(i128, lo) + 1 > value.interval_enum_max) return .{};
        return .{
            .elem = .{ .kind = .int_range, .lo = lo, .hi = hi },
            .non_empty = true,
            .valid = true,
        };
    }
    if (e.tag != .set_enum or !e.fin) return .{};
    const kids = pool.kids_slice(s);
    if (kids.len == 0) return .{ .valid = true };
    var acc = classify_val(pool, kids[0]);
    if (!acc.is_known()) return .{};
    for (kids[1..]) |k| {
        acc = ElemTy.join(acc, classify_val(pool, k));
        if (!acc.is_known()) return .{};
    }
    return .{ .elem = acc, .non_empty = true, .valid = true };
}

fn sets_equal(pool: *ValuePool, a: ValueId, b: ValueId) error{OutOfMemory}!bool {
    assert(a != none);
    assert(b != none);
    assert(pool.consistent());
    if (a == b) return true;
    const saved = pool.err_msg.items.len;
    defer pool.restore_err_len(saved);
    return pool.value_eq(a, b) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => false,
    };
}

fn types_eq_compat(pool: *ValuePool, a: AbsTy, b: AbsTy) error{OutOfMemory}!bool {
    assert(pool.consistent());
    assert(a.kind != .scalar or a.elem.is_known());
    if (a.kind != b.kind) return false;
    return switch (a.kind) {
        .scalar => ElemTy.compat(a.elem, b.elem),
        .fcn => a.dom_set != none and b.dom_set != none and
            ElemTy.compat(a.elem, b.elem) and try sets_equal(pool, a.dom_set, b.dom_set),
        .unknown, .tuple, .primed => false,
    };
}

fn eval_const_prom(self: *Compiler, expr: ExprId) error{OutOfMemory}!?ValueId {
    assert(expr < self.ir().tags.len);
    assert(self.pool.consistent());
    const raw = (try self.eval_pure_const_expr(expr)) orelse return null;
    return try self.promote_const_or_null_mode(raw, true);
}

/// Extracts provable variable types from `INVARIANT` groups (`v \in S` and `v \in [A -> B]`).
pub fn collect_inv_var_tys(self: *Compiler, out: *[max_vars]AbsTy) error{OutOfMemory}!void {
    assert(out.len == max_vars);
    assert(self.pool.consistent());
    @memset(out, .{});
    const ci = self.ir();
    var stk: [64]ExprId = undefined;
    var sp: usize = 0;
    for (self.model.groups) |g| {
        if (g.kind != .invariant and g.kind != .constraint) continue;
        if (sp < stk.len) {
            stk[sp] = g.root;
            sp += 1;
        }
    }
    var steps: u32 = 0;
    while (sp > 0 and steps < max_steps) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] == .op_call and ci.c[e] == 0) {
            const sinfo = ci.syms[ci.a[e]];
            if (sinfo.def_idx != core_ir.invalid_id and sinfo.def_idx < self.model.defs.len) {
                const def = self.def_of(sinfo.def_idx);
                if (!def.is_recursive and !def.impure and sp < stk.len) {
                    stk[sp] = def.body;
                    sp += 1;
                }
            }
            continue;
        }
        if (ci.tags[e] != .op) continue;
        const op = ci.op_of(e);
        const args = ci.ids_slice(ci.b[e], ci.c[e]);
        if (op == .and_) {
            for (args) |a| {
                if (sp < stk.len) {
                    stk[sp] = a;
                    sp += 1;
                }
            }
            continue;
        }
        if (op != .in_set or args.len != 2) continue;
        if (ci.tags[args[0]] != .state_var or ci.b[args[0]] != 0) continue;
        const vi = ci.a[args[0]];
        if (vi >= max_vars or out[vi].kind != .unknown) continue;
        out[vi] = try classify_var_set(self, args[1]);
    }
}

fn classify_var_set(self: *Compiler, set_expr: ExprId) error{OutOfMemory}!AbsTy {
    assert(set_expr < self.ir().tags.len);
    assert(self.pool.consistent());
    const ci = self.ir();
    if (ci.tags[set_expr] == .op and ci.op_of(set_expr) == .fcn_set) {
        const fargs = ci.ids_slice(ci.b[set_expr], ci.c[set_expr]);
        if (fargs.len == 2) {
            const dval = (try eval_const_prom(self, fargs[0])) orelse return .{};
            const rval = (try eval_const_prom(self, fargs[1])) orelse return .{};
            const di = classify_set(self.pool, dval);
            const ri = classify_set(self.pool, rval);
            if (di.valid and ri.valid and ri.elem.is_known()) {
                return .{ .kind = .fcn, .dom_set = dval, .elem = ri.elem };
            }
            return .{};
        }
    }
    const sval = (try eval_const_prom(self, set_expr)) orelse return .{};
    const si = classify_set(self.pool, sval);
    return if (si.valid) AbsTy.from_elem(si.elem) else .{};
}

fn key_in_dom(pool: *ValuePool, arg: ValRes, dom_set: ValueId) error{OutOfMemory}!bool {
    assert(dom_set != none);
    assert(pool.consistent());
    if (arg.bound_set != none and try sets_equal(pool, arg.bound_set, dom_set)) return true;
    if (arg.ty.is_int()) {
        const de = pool.get(dom_set);
        if (de.tag == .interval) {
            return arg.ty.elem.lo >= de.i and arg.ty.elem.hi <= pool.interval_hi(dom_set);
        }
    }
    return false;
}

fn check_int_arith(op: core_ir.CoreOp, a: ElemTy, b: ElemTy) ?ElemTy {
    assert(a.kind == .int_range);
    assert(b.kind == .int_range);
    assert(a.lo <= a.hi);
    assert(b.lo <= b.hi);
    const alo: i128 = a.lo;
    const ahi: i128 = a.hi;
    const blo: i128 = b.lo;
    const bhi: i128 = b.hi;
    var lo: i128 = 0;
    var hi: i128 = 0;
    switch (op) {
        .add => {
            lo = alo + blo;
            hi = ahi + bhi;
        },
        .sub => {
            lo = alo - bhi;
            hi = ahi - blo;
        },
        .mul => {
            const p1 = alo * blo;
            const p2 = alo * bhi;
            const p3 = ahi * blo;
            const p4 = ahi * bhi;
            lo = @min(@min(p1, p2), @min(p3, p4));
            hi = @max(@max(p1, p2), @max(p3, p4));
        },
        else => return null,
    }
    if (lo < value.tlc_int_min or hi > value.tlc_int_max) return null;
    return .{ .kind = .int_range, .lo = @intCast(lo), .hi = @intCast(hi) };
}

fn combine_eq(
    pool: *ValuePool,
    var_tys: *const [max_vars]AbsTy,
    op: core_ir.CoreOp,
    allow_nxt: bool,
    a: ValRes,
    b: ValRes,
) error{OutOfMemory}!?ValRes {
    assert(op == .eq or op == .ne);
    assert(pool.consistent());
    const bool_ty = AbsTy.from_elem(.{ .kind = .boolean });
    if (op == .eq and allow_nxt) {
        if (a.ty.kind == .primed and a.ty.var_idx < max_vars) {
            if (try types_eq_compat(pool, var_tys[a.ty.var_idx], b.ty)) {
                return .{ .ty = bool_ty, .must_write = @as(u64, 1) << @intCast(a.ty.var_idx) };
            }
        }
        if (b.ty.kind == .primed and b.ty.var_idx < max_vars) {
            if (try types_eq_compat(pool, var_tys[b.ty.var_idx], a.ty)) {
                return .{ .ty = bool_ty, .must_write = @as(u64, 1) << @intCast(b.ty.var_idx) };
            }
        }
        if (a.ty.kind == .tuple and b.ty.kind == .tuple and a.ty.tuple_sig != 0 and
            a.ty.tuple_sig == b.ty.tuple_sig)
        {
            if (a.ty.primed_mask != 0 and b.ty.vars_mask == a.ty.primed_mask) {
                return .{ .ty = bool_ty, .must_write = a.ty.primed_mask };
            }
            if (b.ty.primed_mask != 0 and a.ty.vars_mask == b.ty.primed_mask) {
                return .{ .ty = bool_ty, .must_write = b.ty.primed_mask };
            }
        }
    }
    if (!try types_eq_compat(pool, a.ty, b.ty)) return null;
    return .{ .ty = bool_ty };
}

fn combine_tuple(args: []const ValRes) ?ValRes {
    assert(args.len <= 64);
    assert(@sizeOf(AbsTy) <= 64);
    var vmask: u64 = 0;
    var pmask: u64 = 0;
    var sig: u64 = 0x9e3779b97f4a7c15;
    var all_vars = args.len > 0;
    var all_primed = args.len > 0;
    for (args) |a| {
        if (a.ty.kind == .primed and a.ty.var_idx < max_vars) {
            all_vars = false;
            pmask |= @as(u64, 1) << @intCast(a.ty.var_idx);
            sig = sig *% 0xbf58476d1ce4e5b9 ^ (@as(u64, a.ty.var_idx) + 1);
            continue;
        }
        all_primed = false;
        if (!a.ty.is_safe_finite()) return null;
        if (a.ty.vars_mask == 0 or @popCount(a.ty.vars_mask) != 1) {
            all_vars = false;
        } else {
            vmask |= a.ty.vars_mask;
            sig = sig *% 0xbf58476d1ce4e5b9 ^ (@as(u64, a.ty.var_idx) + 1);
        }
    }
    if (all_primed) {
        return .{ .ty = .{ .kind = .tuple, .primed_mask = pmask, .tuple_sig = sig } };
    }
    if (pmask != 0) return null;
    return .{ .ty = .{
        .kind = .tuple,
        .vars_mask = if (all_vars) vmask else 0,
        .tuple_sig = if (all_vars) sig else 0,
    } };
}

fn combine_op(
    self: *Compiler,
    var_tys: *const [max_vars]AbsTy,
    op: core_ir.CoreOp,
    allow_nxt: bool,
    args: []const ValRes,
) error{OutOfMemory}!?ValRes {
    assert(self.pool.consistent());
    assert(args.len <= 64);
    const bool_ty = AbsTy.from_elem(.{ .kind = .boolean });
    return switch (op) {
        .not_op => if (args.len == 1 and args[0].ty.is_bool()) .{ .ty = bool_ty } else null,
        .and_, .or_, .imp, .eqv => blk: {
            if (args.len == 0) break :blk null;
            var mw: u64 = if (op == .or_) std.math.maxInt(u64) else 0;
            for (args) |a| {
                if (!a.ty.is_bool()) break :blk null;
                if (op == .and_) mw |= a.must_write;
                if (op == .or_) mw &= a.must_write;
            }
            if (op == .imp or op == .eqv) mw = 0;
            break :blk .{ .ty = bool_ty, .must_write = mw };
        },
        .eq, .ne => if (args.len == 2)
            try combine_eq(self.pool, var_tys, op, allow_nxt, args[0], args[1])
        else
            null,
        .lt, .le, .gt, .ge => if (args.len == 2 and args[0].ty.is_int() and args[1].ty.is_int())
            .{ .ty = bool_ty }
        else
            null,
        .add, .sub, .mul => blk: {
            if (args.len != 2 or !args[0].ty.is_int() or !args[1].ty.is_int()) break :blk null;
            const elem = check_int_arith(op, args[0].ty.elem, args[1].ty.elem) orelse
                break :blk null;
            break :blk .{ .ty = AbsTy.from_elem(elem) };
        },
        .tuple => combine_tuple(args),
        .angle_act, .box_act => blk: {
            if (!allow_nxt or args.len != 2 or !args[0].ty.is_bool() or !args[1].ty.is_bool()) {
                break :blk null;
            }
            const vm = args[1].must_write;
            if (vm == 0 or (args[0].must_write & vm) != vm) break :blk null;
            break :blk .{ .ty = bool_ty };
        },
        .enabled => if (args.len == 1 and args[0].ty.is_bool()) .{ .ty = bool_ty } else null,
        else => null,
    };
}

fn eval_leaf(
    self: *Compiler,
    var_tys: *const [max_vars]AbsTy,
    binds: []const Bind,
    e: ExprId,
    allow_nxt: bool,
) ?ValRes {
    assert(e < self.ir().tags.len);
    assert(self.pool.consistent());
    const ci = self.ir();
    return switch (ci.tags[e]) {
        .bool_lit => .{ .ty = AbsTy.from_elem(.{ .kind = .boolean }) },
        .int_lit => blk: {
            const iv = ci.int_lit_val(e);
            if (iv < value.tlc_int_min or iv > value.tlc_int_max) break :blk null;
            break :blk .{ .ty = AbsTy.from_elem(.{ .kind = .int_range, .lo = iv, .hi = iv }) };
        },
        .str_lit => .{ .ty = AbsTy.from_elem(.{ .kind = .string }) },
        .const_val => blk: {
            const cp = ci.const_pool orelse self.pool;
            const et = classify_val(cp, ci.consts[ci.a[e]]);
            break :blk if (et.is_known()) .{ .ty = AbsTy.from_elem(et) } else null;
        },
        .state_var => blk: {
            const vi = ci.a[e];
            if (vi >= max_vars) break :blk null;
            if (ci.b[e] == 1) {
                if (!allow_nxt) break :blk null;
                break :blk .{ .ty = .{ .kind = .primed, .var_idx = @intCast(vi) } };
            }
            var ty = var_tys[vi];
            if (!ty.is_safe_finite()) break :blk null;
            ty.var_idx = @intCast(vi);
            ty.vars_mask = @as(u64, 1) << @intCast(vi);
            break :blk .{ .ty = ty };
        },
        .local_ref => blk: {
            const sym = ci.a[e];
            var i: usize = binds.len;
            while (i > 0) {
                i -= 1;
                if (binds[i].sym == sym) {
                    break :blk .{ .ty = binds[i].ty, .bound_set = binds[i].bound_set };
                }
            }
            break :blk null;
        },
        else => null,
    };
}

fn step_quant(self: *Compiler, st: *EvalState) error{OutOfMemory}!bool {
    assert(st.fsp > 0);
    assert(self.pool.consistent());
    const ci = self.ir();
    const f = &st.frames[st.fsp - 1];
    const e = f.expr;
    if (!f.in_body) {
        const sval = (try eval_const_prom(self, ci.b[e])) orelse return false;
        const si = classify_set(self.pool, sval);
        if (!si.valid) return false;
        if (!si.non_empty) {
            if (!st.push_res(st.rsp, .{ .ty = AbsTy.from_elem(.{ .kind = .boolean }) })) {
                return false;
            }
            st.fsp -= 1;
            return true;
        }
        if (!si.elem.is_known() or st.bsp >= max_binds) return false;
        f.bind_base = @intCast(st.bsp);
        st.binds[st.bsp] = .{
            .sym = ci.a[e],
            .ty = AbsTy.from_elem(si.elem),
            .bound_set = sval,
        };
        st.bsp += 1;
        f.in_body = true;
        return st.push_frame(ci.c[e], f.allow_nxt);
    }
    st.bsp = f.bind_base;
    const br = st.res_stk[f.res_base];
    if (!br.ty.is_bool()) return false;
    const mw: u64 = if (ci.tags[e] == .quant_ex) br.must_write else 0;
    if (!st.push_res(f.res_base, .{ .ty = br.ty, .must_write = mw })) return false;
    st.fsp -= 1;
    return true;
}

fn step_op_call(self: *Compiler, st: *EvalState) bool {
    assert(st.fsp > 0);
    assert(self.pool.consistent());
    const ci = self.ir();
    const f = &st.frames[st.fsp - 1];
    const e = f.expr;
    const sinfo = ci.syms[ci.a[e]];
    if (sinfo.def_idx == core_ir.invalid_id or sinfo.def_idx >= self.model.defs.len) return false;
    const def = self.def_of(sinfo.def_idx);
    if (def.is_recursive or def.impure) return false;
    const args = ci.ids_slice(ci.b[e], ci.c[e]);
    const params = ci.syms_slice(def.params.start, def.params.len);
    if (args.len != params.len) return false;
    if (f.arg_idx < args.len) {
        const child = args[f.arg_idx];
        f.arg_idx += 1;
        return st.push_frame(child, f.allow_nxt);
    }
    if (!f.in_body) {
        if (st.bsp + params.len > max_binds) return false;
        f.bind_base = @intCast(st.bsp);
        for (params, 0..) |p, k| {
            const av = st.res_stk[f.res_base + k];
            st.binds[st.bsp] = .{ .sym = p, .ty = av.ty, .bound_set = av.bound_set };
            st.bsp += 1;
        }
        st.rsp = f.res_base;
        f.in_body = true;
        return st.push_frame(def.body, f.allow_nxt);
    }
    st.bsp = f.bind_base;
    st.fsp -= 1;
    return true;
}

fn step_fcn_or_except(self: *Compiler, st: *EvalState) error{OutOfMemory}!bool {
    assert(st.fsp > 0);
    assert(self.pool.consistent());
    const ci = self.ir();
    const f = &st.frames[st.fsp - 1];
    const e = f.expr;
    if (ci.tags[e] == .fcn_apply) {
        const args = ci.ids_slice(ci.b[e], ci.c[e]);
        if (args.len != 1) return false;
        if (f.arg_idx < 2) {
            const child = if (f.arg_idx == 0) ci.a[e] else args[0];
            f.arg_idx += 1;
            return st.push_frame(child, f.allow_nxt);
        }
        const fv = st.res_stk[f.res_base];
        const av = st.res_stk[f.res_base + 1];
        if (fv.ty.kind != .fcn or !try key_in_dom(self.pool, av, fv.ty.dom_set)) return false;
        if (!st.push_res(f.res_base, .{ .ty = AbsTy.from_elem(fv.ty.elem) })) return false;
        st.fsp -= 1;
        return true;
    }
    const es = ci.except_steps[ci.a[e]];
    if (es.is_field) return false;
    if (f.arg_idx < 3) {
        const child = switch (f.arg_idx) {
            0 => es.base,
            1 => es.key_or_field,
            else => es.val_expr,
        };
        f.arg_idx += 1;
        return st.push_frame(child, f.allow_nxt);
    }
    const bv = st.res_stk[f.res_base];
    const kv = st.res_stk[f.res_base + 1];
    const vv = st.res_stk[f.res_base + 2];
    if (bv.ty.kind != .fcn or !kv.ty.is_safe_finite()) return false;
    if (vv.ty.kind != .scalar or !ElemTy.compat(bv.ty.elem, vv.ty.elem)) return false;
    const out: AbsTy = .{
        .kind = .fcn,
        .dom_set = bv.ty.dom_set,
        .elem = ElemTy.join(bv.ty.elem, vv.ty.elem),
    };
    if (!st.push_res(f.res_base, .{ .ty = out })) return false;
    st.fsp -= 1;
    return true;
}

fn step_if(self: *Compiler, st: *EvalState) error{OutOfMemory}!bool {
    assert(st.fsp > 0);
    assert(self.pool.consistent());
    const ci = self.ir();
    const f = &st.frames[st.fsp - 1];
    const e = f.expr;
    if (f.arg_idx < 3) {
        const child = switch (f.arg_idx) {
            0 => ci.a[e],
            1 => ci.b[e],
            else => ci.c[e],
        };
        f.arg_idx += 1;
        return st.push_frame(child, f.allow_nxt);
    }
    const cv = st.res_stk[f.res_base];
    const tv = st.res_stk[f.res_base + 1];
    const ev = st.res_stk[f.res_base + 2];
    if (!cv.ty.is_bool() or !try types_eq_compat(self.pool, tv.ty, ev.ty)) return false;
    var ty = tv.ty;
    if (ty.kind == .scalar) ty.elem = ElemTy.join(tv.ty.elem, ev.ty.elem);
    if (!st.push_res(f.res_base, .{ .ty = ty, .must_write = tv.must_write & ev.must_write })) {
        return false;
    }
    st.fsp -= 1;
    return true;
}

/// Returns `false` only when `root` is provably error-free whenever every variable lies in
/// `var_tys` (guaranteed after all invariants pass). Returns `true` conservatively otherwise.
pub fn live_atom_may_error(
    self: *Compiler,
    var_tys: *const [max_vars]AbsTy,
    root: ExprId,
    allow_nxt: bool,
) error{OutOfMemory}!bool {
    assert(root < self.ir().tags.len);
    assert(self.pool.consistent());
    const ci = self.ir();
    var st: EvalState = .{};
    _ = st.push_frame(root, allow_nxt);
    var steps: u32 = 0;
    while (st.fsp > 0 and steps < max_steps) : (steps += 1) {
        const f = &st.frames[st.fsp - 1];
        const e = f.expr;
        const ok: bool = switch (ci.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .local_ref => blk: {
                const r = eval_leaf(self, var_tys, st.binds[0..st.bsp], e, f.allow_nxt) orelse
                    break :blk false;
                st.fsp -= 1;
                break :blk st.push_res(st.rsp, r);
            },
            .op => blk: {
                const op = ci.op_of(e);
                const args = ci.ids_slice(ci.b[e], ci.c[e]);
                if (args.len > 64) break :blk false;
                if (f.arg_idx < args.len) {
                    const child = args[f.arg_idx];
                    const nxt = if (op == .enabled) true else f.allow_nxt;
                    f.arg_idx += 1;
                    break :blk st.push_frame(child, nxt);
                }
                const vals = st.res_stk[f.res_base..st.rsp];
                const r = (try combine_op(self, var_tys, op, f.allow_nxt, vals)) orelse
                    break :blk false;
                st.fsp -= 1;
                break :blk st.push_res(f.res_base, r);
            },
            .quant_all, .quant_ex => try step_quant(self, &st),
            .op_call => step_op_call(self, &st),
            .fcn_apply, .except_one => try step_fcn_or_except(self, &st),
            .if_expr => try step_if(self, &st),
            else => false,
        };
        if (!ok) return true;
    }
    return st.fsp != 0 or st.rsp != 1;
}
