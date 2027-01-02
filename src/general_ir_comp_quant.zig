//! CoreIR quantifier compilation, hoisted loop-invariant guards and one-point elimination.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;

const BoundKind = enum(u8) { unsafe, total_maybe_empty, total_nonempty };

const IntBound = struct {
    sym: SymId,
    lo: i64,
    hi: i64,
};

const ConstSetInfo = struct {
    kind: BoundKind = .unsafe,
    is_int: bool = false,
    lo: i64 = 0,
    hi: i64 = 0,
};

const ParamSub = struct {
    sym: SymId,
    expr: ExprId,
    parent_base: u8,
    parent_len: u8,
};

fn classify_const_set_info(self: *Compiler, set_expr: ExprId) error{OutOfMemory}!ConstSetInfo {
    assert(set_expr < self.ir().tags.len);
    assert(self.pool.consistent());
    if (!self.allow_const_fold) return .{};
    const smi = self.analyze_mask(set_expr, false);
    if (!smi.parallel_safe or !smi.closed or !smi.pure_total or
        smi.read_cur != 0 or smi.read_nxt != 0) return .{};
    const raw = (try self.eval_pure_const_expr(set_expr)) orelse return .{};
    const pool = self.pool;
    if (!pool.is_set(raw) or !pool.enumerable(raw)) return .{};
    const sz = (pool.finite_size(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            pool.err_msg.clearRetainingCapacity();
            return .{};
        },
    }) orelse return .{};
    if (sz > value.tlc_int_max) return .{};
    const kind: BoundKind = if (sz > 0) .total_nonempty else .total_maybe_empty;
    const e = pool.get(raw);
    if (e.tag == .interval) {
        const lo = e.i;
        const hi = pool.interval_hi(raw);
        if (sz > 0 and lo >= value.tlc_int_min and hi <= value.tlc_int_max) {
            return .{ .kind = kind, .is_int = true, .lo = lo, .hi = hi };
        }
        return .{ .kind = kind };
    }
    if (e.tag == .set_enum and e.fin and sz > 0) {
        const kids = pool.kids_slice(raw);
        var lo: i64 = std.math.maxInt(i64);
        var hi: i64 = std.math.minInt(i64);
        var all_int = true;
        for (kids) |k| {
            const ke = pool.get(k);
            if (ke.tag != .int_v or ke.i < value.tlc_int_min or ke.i > value.tlc_int_max) {
                all_int = false;
                break;
            }
            lo = @min(lo, ke.i);
            hi = @max(hi, ke.i);
        }
        if (all_int) return .{ .kind = kind, .is_int = true, .lo = lo, .hi = hi };
    }
    return .{ .kind = kind };
}

pub fn is_safe_hoist_bound_set(self: *Compiler, set_expr: ExprId) error{OutOfMemory}!bool {
    assert(set_expr < self.ir().tags.len);
    assert(self.pool.consistent());
    return (try classify_const_set_info(self, set_expr)).kind == .total_nonempty;
}

fn eval_int_range(
    self: *Compiler,
    expr0: ExprId,
    ibs: []const IntBound,
    subs: []const ParamSub,
    sub_base0: u8,
    sub_len0: u8,
) error{OutOfMemory}!?struct { lo: i64, hi: i64 } {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(@as(usize, sub_base0) + sub_len0 <= subs.len);
    var cur = expr0;
    var sb = sub_base0;
    var sl = sub_len0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (ci.tags[cur]) {
            .int_lit => {
                const v = ci.int_lit_val(cur);
                if (v < value.tlc_int_min or v > value.tlc_int_max) return null;
                return .{ .lo = v, .hi = v };
            },
            .const_val => {
                const cp = ci.const_pool orelse self.pool;
                const ce = cp.get(ci.consts[ci.a[cur]]);
                if (ce.tag != .int_v or ce.i < value.tlc_int_min or ce.i > value.tlc_int_max) {
                    return null;
                }
                return .{ .lo = ce.i, .hi = ce.i };
            },
            .local_ref => {
                const sym = ci.a[cur];
                var found = false;
                for (subs[sb .. sb + sl]) |sub| {
                    if (sub.sym == sym) {
                        cur = sub.expr;
                        sb = sub.parent_base;
                        sl = sub.parent_len;
                        found = true;
                        break;
                    }
                }
                if (found) continue;
                for (ibs) |ib| {
                    if (ib.sym == sym) return .{ .lo = ib.lo, .hi = ib.hi };
                }
                return null;
            },
            else => {
                if (sl == 0 and self.allow_const_fold) {
                    const smi = self.analyze_mask(cur, false);
                    if (smi.parallel_safe and smi.closed and smi.pure_total and
                        smi.read_cur == 0 and smi.read_nxt == 0)
                    {
                        const raw = (try self.eval_pure_const_expr(cur)) orelse return null;
                        const re = self.pool.get(raw);
                        if (re.tag == .int_v and re.i >= value.tlc_int_min and
                            re.i <= value.tlc_int_max)
                        {
                            return .{ .lo = re.i, .hi = re.i };
                        }
                    }
                }
                return null;
            },
        }
    }
    return null;
}

const DepEval = struct { expr: ExprId, sb: u8, sl: u8 };

const DepWork = union(enum) {
    eval: DepEval,
    combine_all: u8,
    combine_fcn: void,
    combine_powerset: void,
};

fn push_dep_op_call(
    self: *const Compiler,
    cur: ExprId,
    sb: u8,
    sl: u8,
    subs: *[16]ParamSub,
    n_subs: *u8,
    work: *[32]DepWork,
    wp: *usize,
) bool {
    const ci = self.ir();
    assert(ci.tags[cur] == .op_call);
    assert(wp.* <= work.len);
    const sinfo = ci.syms[ci.a[cur]];
    if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid or
        sinfo.def_idx >= self.model.defs.len) return false;
    const def = self.def_of(sinfo.def_idx);
    if (def.is_recursive or def.impure or def.body == invalid) return false;
    const params = self.def_params(sinfo.def_idx);
    const args = ci.ids_slice(ci.b[cur], ci.c[cur]);
    if (params.len != args.len) return false;
    if (@as(usize, n_subs.*) + params.len > subs.len or wp.* >= work.len) return false;
    const new_sb = n_subs.*;
    for (params, args) |psym, arg| {
        subs[n_subs.*] = .{
            .sym = psym,
            .expr = arg,
            .parent_base = sb,
            .parent_len = sl,
        };
        n_subs.* += 1;
    }
    work[wp.*] = .{ .eval = .{
        .expr = def.body,
        .sb = new_sb,
        .sl = @intCast(params.len),
    } };
    wp.* += 1;
    return true;
}

fn step_dep_eval(
    self: *Compiler,
    w: DepEval,
    ibs: []const IntBound,
    subs: *[16]ParamSub,
    n_subs: *u8,
    work: *[32]DepWork,
    wp: *usize,
    vals: *[32]BoundKind,
    vp: *usize,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(w.expr < ci.tags.len);
    assert(wp.* <= work.len);
    var cur = w.expr;
    var sb = w.sb;
    var sl = w.sl;
    var hops: u8 = 0;
    while (ci.tags[cur] == .local_ref and hops < 8) : (hops += 1) {
        const sym = ci.a[cur];
        var matched = false;
        for (subs[sb .. sb + sl]) |sub| {
            if (sub.sym == sym) {
                cur = sub.expr;
                sb = sub.parent_base;
                sl = sub.parent_len;
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    if (sl == 0) {
        const cinfo = try classify_const_set_info(self, cur);
        if (cinfo.kind != .unsafe) {
            if (vp.* >= vals.len) return false;
            vals[vp.*] = cinfo.kind;
            vp.* += 1;
            return true;
        }
    }
    switch (ci.tags[cur]) {
        .record_set => {
            const fs = ci.fields_slice(ci.a[cur], ci.b[cur]);
            if (fs.len == 0 or fs.len > 16 or wp.* + fs.len + 1 > work.len) return false;
            work[wp.*] = .{ .combine_all = @intCast(fs.len) };
            wp.* += 1;
            for (fs) |f| {
                work[wp.*] = .{ .eval = .{ .expr = f.expr, .sb = sb, .sl = sl } };
                wp.* += 1;
            }
            return true;
        },
        .op_call => return push_dep_op_call(self, cur, sb, sl, subs, n_subs, work, wp),
        .op => return step_dep_op(self, cur, sb, sl, ibs, subs[0..n_subs.*], work, wp, vals, vp),
        else => return false,
    }
}

fn step_dep_op(
    self: *Compiler,
    cur: ExprId,
    sb: u8,
    sl: u8,
    ibs: []const IntBound,
    subs: []const ParamSub,
    work: *[32]DepWork,
    wp: *usize,
    vals: *[32]BoundKind,
    vp: *usize,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ci.tags[cur] == .op);
    assert(wp.* <= work.len);
    const op = ci.op_of(cur);
    const args = ci.ids_slice(ci.b[cur], ci.c[cur]);
    switch (op) {
        .dot_dot => {
            if (args.len != 2 or vp.* >= vals.len) return false;
            const ra = (try eval_int_range(self, args[0], ibs, subs, sb, sl)) orelse return false;
            const rb = (try eval_int_range(self, args[1], ibs, subs, sb, sl)) orelse return false;
            const max_span: i128 = @as(i128, rb.hi) - @as(i128, ra.lo) + 1;
            if (max_span > value.interval_enum_max) return false;
            vals[vp.*] = if (rb.lo >= ra.hi) .total_nonempty else .total_maybe_empty;
            vp.* += 1;
            return true;
        },
        .fcn_set => {
            if (args.len != 2 or wp.* + 3 > work.len) return false;
            work[wp.*] = .combine_fcn;
            work[wp.* + 1] = .{ .eval = .{ .expr = args[1], .sb = sb, .sl = sl } };
            work[wp.* + 2] = .{ .eval = .{ .expr = args[0], .sb = sb, .sl = sl } };
            wp.* += 3;
            return true;
        },
        .powerset => {
            if (args.len != 1 or wp.* + 2 > work.len) return false;
            work[wp.*] = .combine_powerset;
            work[wp.* + 1] = .{ .eval = .{ .expr = args[0], .sb = sb, .sl = sl } };
            wp.* += 2;
            return true;
        },
        .cross => {
            if (args.len == 0 or args.len > 16 or wp.* + args.len + 1 > work.len) return false;
            work[wp.*] = .{ .combine_all = @intCast(args.len) };
            wp.* += 1;
            for (args) |a| {
                work[wp.*] = .{ .eval = .{ .expr = a, .sb = sb, .sl = sl } };
                wp.* += 1;
            }
            return true;
        },
        else => return false,
    }
}

fn classify_dep_bound_set(
    self: *Compiler,
    set_expr: ExprId,
    ibs: []const IntBound,
) error{OutOfMemory}!BoundKind {
    assert(set_expr < self.ir().tags.len);
    assert(self.pool.consistent());
    var subs: [16]ParamSub = undefined;
    var n_subs: u8 = 0;
    var work: [32]DepWork = undefined;
    var wp: usize = 1;
    work[0] = .{ .eval = .{ .expr = set_expr, .sb = 0, .sl = 0 } };
    var vals: [32]BoundKind = undefined;
    var vp: usize = 0;
    var steps: u32 = 0;
    while (wp > 0 and steps < 64) : (steps += 1) {
        wp -= 1;
        switch (work[wp]) {
            .eval => |w| if (!try step_dep_eval(
                self,
                w,
                ibs,
                &subs,
                &n_subs,
                &work,
                &wp,
                &vals,
                &vp,
            )) return .unsafe,
            .combine_all => |n| {
                if (vp < n or n == 0) return .unsafe;
                var all_ne = true;
                for (vals[vp - n .. vp]) |k| {
                    if (k == .unsafe) return .unsafe;
                    if (k != .total_nonempty) all_ne = false;
                }
                vp -= n;
                vals[vp] = if (all_ne) .total_nonempty else .total_maybe_empty;
                vp += 1;
            },
            .combine_fcn => {
                if (vp < 2) return .unsafe;
                const d_k = vals[vp - 2];
                const r_k = vals[vp - 1];
                if (d_k == .unsafe or r_k == .unsafe) return .unsafe;
                vp -= 2;
                vals[vp] = if (r_k == .total_nonempty) .total_nonempty else .total_maybe_empty;
                vp += 1;
            },
            .combine_powerset => {
                if (vp < 1 or vals[vp - 1] == .unsafe) return .unsafe;
                vals[vp - 1] = .total_nonempty;
            },
        }
    }
    return if (wp == 0 and vp == 1) vals[0] else .unsafe;
}

fn peel_quant_bounds(
    self: *Compiler,
    is_forall: bool,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
    forbid: *[32]SymId,
    nf: *usize,
    all_nonempty: *bool,
) error{OutOfMemory}!?ExprId {
    const ci = self.ir();
    assert(body < ci.tags.len);
    assert(nf.* == 0);
    var cur_sym = q_sym;
    var cur_set = set_expr;
    var cur_body = body;
    const want_tag: core_ir.ExprTag = if (is_forall) .quant_all else .quant_ex;
    var ibs: [4]IntBound = undefined;
    var n_ibs: usize = 0;
    all_nonempty.* = true;
    var depth: u8 = 0;
    while (depth < 4) : (depth += 1) {
        const cinfo = try classify_const_set_info(self, cur_set);
        const bk = if (cinfo.kind != .unsafe)
            cinfo.kind
        else
            try classify_dep_bound_set(self, cur_set, ibs[0..n_ibs]);
        if (bk == .unsafe) return if (depth == 0) null else cur_body;
        if (bk != .total_nonempty) all_nonempty.* = false;
        if (nf.* >= forbid.len) return null;
        forbid[nf.*] = cur_sym;
        nf.* += 1;
        if (cinfo.is_int and n_ibs < ibs.len) {
            ibs[n_ibs] = .{ .sym = cur_sym, .lo = cinfo.lo, .hi = cinfo.hi };
            n_ibs += 1;
        }
        if (ci.tags[cur_body] == want_tag) {
            cur_sym = ci.a[cur_body];
            cur_set = ci.b[cur_body];
            cur_body = ci.c[cur_body];
            continue;
        }
        break;
    }
    return cur_body;
}

const HoistWork = struct {
    expr: ExprId,
    bl: u16,
    from_def: bool,
};

fn is_strict_total_bool(ci: *const core_ir.CoreIr, e: ExprId) bool {
    assert(e < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    const m = ci.meta[e];
    return !m.flags.may_error and !m.flags.impure and m.dom == core_ir.DomStore.bool_id;
}

fn try_pierce_hoist_call(
    self: *const Compiler,
    e: ExprId,
    forbid: *[32]SymId,
    nf: *usize,
    work: *[32]HoistWork,
    wp: *usize,
) bool {
    const ci = self.ir();
    assert(ci.tags[e] == .op_call);
    assert(wp.* <= work.len);
    if (wp.* >= work.len) return false;
    const sinfo = ci.syms[ci.a[e]];
    if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid or
        sinfo.def_idx >= self.model.defs.len) return false;
    const def = self.def_of(sinfo.def_idx);
    const params = self.def_params(sinfo.def_idx);
    if (def.is_recursive or def.impure or def.body == invalid or
        nf.* + params.len > forbid.len) return false;
    for (params) |psym| {
        forbid[nf.*] = psym;
        nf.* += 1;
    }
    work[wp.*] = .{ .expr = def.body, .bl = 0, .from_def = true };
    wp.* += 1;
    return true;
}

fn collect_hoist_guards(
    self: *const Compiler,
    guard_root: ExprId,
    bind_limit: u16,
    forbid: *[32]SymId,
    nf0: usize,
    all_nonempty: bool,
    out: *[4]ir_comp_ctx.QuantHoistGuard,
) u8 {
    const ci = self.ir();
    assert(guard_root < ci.tags.len);
    assert(nf0 <= forbid.len);
    var work: [32]HoistWork = undefined;
    var wp: usize = 1;
    work[0] = .{ .expr = guard_root, .bl = bind_limit, .from_def = false };
    var nf = nf0;
    var ng: u8 = 0;
    var skipped_dep = false;
    var steps: u32 = 0;
    while (wp > 0 and ng < out.len and steps < 64) : (steps += 1) {
        wp -= 1;
        const w = work[wp];
        const e = w.expr;
        if (ci.tags[e] == .op and ci.op_of(e) == .and_) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            var k = args.len;
            while (k > 0 and wp < work.len) {
                k -= 1;
                work[wp] = .{ .expr = args[k], .bl = w.bl, .from_def = w.from_def };
                wp += 1;
            }
            continue;
        }
        if (ci.tags[e] == .let_bind and !ci.syms[ci.a[e]].is_rec and
            nf < forbid.len and wp < work.len)
        {
            forbid[nf] = ci.a[e];
            nf += 1;
            work[wp] = .{ .expr = ci.c[e], .bl = w.bl, .from_def = w.from_def };
            wp += 1;
            continue;
        }
        const refs_forbid = self.expr_refs_any_sym(e, forbid[0..nf]);
        if (refs_forbid and ci.tags[e] == .op_call and
            try_pierce_hoist_call(self, e, forbid, &nf, &work, &wp)) continue;
        if (refs_forbid) {
            if (is_strict_total_bool(ci, e)) {
                skipped_dep = true;
                continue;
            }
            break;
        }
        const mi = self.analyze_mask(e, self.allow_nxt_reads);
        if (!mi.parallel_safe or mi.write != 0 or mi.nxt_loss) break;
        if (!self.allow_nxt_reads and mi.read_nxt != 0) break;
        if (w.from_def and !mi.closed) break;
        const can_hoist = if (!skipped_dep and all_nonempty)
            !ci.meta[e].flags.impure
        else
            is_strict_total_bool(ci, e);
        if (!can_hoist) break;
        out[ng] = .{ .expr = e, .bind_limit = w.bl };
        ng += 1;
    }
    return ng;
}

pub fn try_compile_quant_hoisted_guard(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    body: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (t.primed or t.aux4 != 0) return false;
    var forbid: [32]SymId = undefined;
    var nf: usize = 0;
    var all_nonempty = true;
    const set_expr = ci.b[t.expr];
    const cur_body = (try peel_quant_bounds(
        self,
        is_forall,
        q_sym,
        set_expr,
        body,
        &forbid,
        &nf,
        &all_nonempty,
    )) orelse return false;
    const guard_root: ExprId = if (is_forall) blk: {
        if (ci.tags[cur_body] != .op or ci.op_of(cur_body) != .imp) return false;
        const args = ci.ids_slice(ci.b[cur_body], ci.c[cur_body]);
        if (args.len != 2) return false;
        break :blk args[0];
    } else cur_body;
    var guards: [4]ir_comp_ctx.QuantHoistGuard = undefined;
    const ng = collect_hoist_guards(
        self,
        guard_root,
        t.bind_limit,
        &forbid,
        nf,
        all_nonempty,
        &guards,
    );
    if (ng == 0) return false;
    const cidx: u32 = @intCast(self.qh_ctxs.items.len);
    try self.qh_ctxs.append(self.gpa, .{
        .guards = guards,
        .n_guards = ng,
        .is_forall = is_forall,
        .quant_expr = t.expr,
        .bind_limit = t.bind_limit,
    });
    self.tasks.items[ti] = .{
        .kind = .quant_hoist,
        .expr = t.expr,
        .primed = false,
        .aux1 = cidx,
    };
    return true;
}

pub fn step_quant_hoist(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .quant_hoist);
    assert(cidx < self.qh_ctxs.items.len);
    const ctx = self.qh_ctxs.items[cidx];
    if (t.step == 0) {
        self.tasks.items[ti].aux2 = @intCast(self.patches.items.len);
        self.tasks.items[ti].aux3 = 0;
        self.tasks.items[ti].step = 1;
        const g0 = ctx.guards[0];
        try self.push_expr_lazy(g0.expr, false, false, g0.bind_limit);
        return;
    }
    if (t.step == 1) {
        const jpc = try self.emit(.{
            .op = if (ctx.is_forall) .imp_check else .jmp_false_keep,
        }, ctx.quant_expr);
        try self.patches.append(self.gpa, jpc);
        const nxt = t.aux3 + 1;
        if (nxt < ctx.n_guards) {
            self.tasks.items[ti].aux3 = nxt;
            const g = ctx.guards[nxt];
            try self.push_expr_lazy(g.expr, false, false, g.bind_limit);
            return;
        }
        self.tasks.items[ti].step = 2;
        try self.push_task(.{
            .kind = .expr,
            .expr = ctx.quant_expr,
            .primed = false,
            .aux4 = 1,
            .bind_limit = ctx.bind_limit,
        });
        return;
    }
    const pbase = t.aux2;
    const done_rel = self.rel_pc();
    for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = done_rel;
    self.patches.shrinkRetainingCapacity(pbase);
    self.pop_ctx_task(&self.qh_ctxs, cidx, self.next_local);
}

fn is_safe_one_point_rhs(
    self: *const Compiler,
    rhs: ExprId,
    q_sym: SymId,
    allow_prime: bool,
) bool {
    const ci = self.ir();
    if (self.expr_refs_sym(rhs, q_sym)) return false;
    if (ci.meta[rhs].flags.may_error) return false;
    const mi = self.analyze_mask(rhs, allow_prime);
    return mi.parallel_safe and !mi.nxt_loss and
        (allow_prime or mi.read_nxt == 0) and mi.write == 0;
}

fn find_one_point_eq(
    self: *const Compiler,
    root: ExprId,
    q_sym: SymId,
    allow_prime: bool,
) ?ExprId {
    const ci = self.ir();
    var work: [16]ExprId = undefined;
    var wp: usize = 1;
    work[0] = root;
    var steps: u32 = 0;
    while (wp > 0 and steps < 32) : (steps += 1) {
        wp -= 1;
        const e = work[wp];
        if (ci.tags[e] == .op and ci.op_of(e) == .and_) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (wp + args.len > work.len) return null;
            var k = args.len;
            while (k > 0) : (wp += 1) {
                k -= 1;
                work[wp] = args[k];
            }
            continue;
        }
        if (ci.tags[e] == .op and ci.op_of(e) == .eq) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (args.len == 2) {
                const rhs: ?ExprId = if (ci.tags[args[0]] == .local_ref and
                    ci.a[args[0]] == q_sym)
                    args[1]
                else if (ci.tags[args[1]] == .local_ref and ci.a[args[1]] == q_sym)
                    args[0]
                else
                    null;
                if (rhs) |r| {
                    if (is_safe_one_point_rhs(self, r, q_sym, allow_prime)) return r;
                }
            }
        }
        if (!is_total_bool_conj(ci, e)) break;
    }
    return null;
}

fn is_total_bool_conj(ci: *const core_ir.CoreIr, e: ExprId) bool {
    if (ci.meta[e].flags.may_error) return false;
    return switch (ci.tags[e]) {
        .bool_lit => true,
        .op => switch (ci.op_of(e)) {
            .eq, .ne => true,
            else => false,
        },
        else => false,
    };
}

fn push_one_point(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    is_action: bool,
    q_sym: SymId,
    set_expr: ExprId,
    eq_expr: ExprId,
    body: ExprId,
) error{OutOfMemory}!void {
    const t = self.tasks.items[ti];
    const cidx: u32 = @intCast(self.op_ctxs.items.len);
    try self.op_ctxs.append(self.gpa, .{
        .is_forall = is_forall,
        .is_action = is_action,
        .bound_sym = q_sym,
        .set_expr = set_expr,
        .eq_expr = eq_expr,
        .eq_bind = t.bind_limit,
        .body_expr = body,
        .bind_limit = t.bind_limit,
    });
    self.tasks.items[ti] = .{
        .kind = .quant_one_point,
        .expr = t.expr,
        .primed = false,
        .aux1 = cidx,
    };
}

pub fn try_compile_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (t.primed) return false;
    const is_forall = ci.tags[t.expr] == .quant_all;
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    const guard_root: ExprId = if (is_forall) blk: {
        if (ci.tags[body] != .op or ci.op_of(body) != .imp) return false;
        const args = ci.ids_slice(ci.b[body], ci.c[body]);
        if (args.len != 2) return false;
        break :blk args[0];
    } else body;
    const eq_expr = find_one_point_eq(self, guard_root, q_sym, self.allow_nxt_reads) orelse
        return false;
    try push_one_point(self, ti, is_forall, false, q_sym, set_expr, eq_expr, body);
    return true;
}

pub fn try_compile_action_powerset_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    assert(ci.tags[t.expr] == .quant_ex);
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (self.unwrap_powerset_base(set_expr) == null) return false;
    const eq_expr = find_one_point_eq(self, body, q_sym, false) orelse return false;
    try push_one_point(self, ti, false, true, q_sym, set_expr, eq_expr, body);
    return true;
}

pub fn step_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .quant_one_point);
    assert(cidx < self.op_ctxs.items.len);
    const ctx = &self.op_ctxs.items[cidx];
    switch (t.step) {
        0 => {
            ctx.saved_local = self.next_local;
            ctx.set_slot = self.alloc_locals(2) orelse return;
            ctx.val_slot = ctx.set_slot + 1;
            self.tasks.items[ti].step = 1;
            try self.push_expr_lazy(ctx.set_expr, false, false, ctx.bind_limit);
        },
        1 => {
            _ = try self.emit(.{ .op = .check_set, .flags = 3 }, t.expr);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.expr);
            self.tasks.items[ti].step = 2;
            try self.push_expr_lazy(ctx.eq_expr, false, false, ctx.eq_bind);
        },
        2 => {
            _ = try self.emit(.{ .op = .dup }, t.expr);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.val_slot }, t.expr);
            _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.expr);
            _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.expr);
            if (ctx.is_action) {
                _ = try self.emit(.{ .op = .guard_check }, t.expr);
            } else {
                const skip_op: Op = if (ctx.is_forall) .imp_check else .jmp_false_keep;
                ctx.skip_pc = try self.emit(.{ .op = skip_op }, t.expr);
            }
            ctx.bind_base = @intCast(self.binds.items.len);
            const head = (try self.bind_slot(
                ctx.bound_sym,
                ctx.bind_limit,
                ctx.val_slot,
            )) orelse return;
            self.tasks.items[ti].step = 3;
            const kind: ir_comp_ctx.TaskKind = if (ctx.is_action) .action else .expr;
            try self.push_at(kind, ctx.body_expr, false, head);
        },
        else => {
            self.binds.shrinkRetainingCapacity(ctx.bind_base);
            if (!ctx.is_action) {
                _ = try self.emit(.{ .op = .to_bool }, t.expr);
                self.code.items[ctx.skip_pc].a = self.rel_pc();
            }
            self.pop_ctx_task(&self.op_ctxs, cidx, ctx.saved_local);
        },
    }
}

fn try_quant_opts(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    q_sym: SymId,
    set_expr: ExprId,
    body: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(set_expr < self.ir().tags.len);
    const mod_proof = @import("general_ir_comp_mod_proof.zig");
    if (try mod_proof.try_prove_const_quant(self, ti, is_forall, q_sym, set_expr, body)) {
        return true;
    }
    const unroll = @import("general_ir_comp_unroll.zig");
    if (try self.try_compile_quant_hoisted_guard(ti, is_forall, q_sym, body)) return true;
    if (try self.try_compile_quant_one_point(ti)) return true;
    if (try self.try_compile_quant_filter(ti, is_forall, q_sym, set_expr, body)) return true;
    if (try self.try_compile_quant_diff(ti, is_forall, q_sym, set_expr, body)) return true;
    if (try unroll.try_unroll_bitset_quant(self, ti, is_forall, false, q_sym, set_expr, body)) {
        return true;
    }
    return unroll.try_unroll_const_dep_quant(self, ti, is_forall, false, q_sym, set_expr, body);
}

pub fn compile_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .quant_all or ci.tags[t.expr] == .quant_ex);
    const is_forall = ci.tags[t.expr] == .quant_all;
    const qflag: u8 = @intFromBool(is_forall);
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (t.step == 0) {
        if (try try_quant_opts(self, ti, is_forall, q_sym, set_expr, body)) return;
        const is_dom = ci.tags[set_expr] == .op and ci.op_of(set_expr) == .domain and
            ci.ids_slice(ci.b[set_expr], ci.c[set_expr]).len == 1;
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].aux2 = @intFromBool(is_dom);
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(
            if (is_dom) ci.ids_slice(ci.b[set_expr], ci.c[set_expr])[0] else set_expr,
            t.primed,
            is_dom,
            t.bind_limit,
        );
        return;
    }
    if (t.step == 1) {
        const is_dom = t.aux2 != 0;
        const flags: u8 = qflag | (if (is_dom) @as(u8, 0x80) else 0);
        const ipc = try self.emit(.{ .op = .quant_init, .flags = flags, .a = t.slot }, t.expr);
        const body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(q_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = ipc;
        self.tasks.items[ti].aux3 = body_rel;
        self.tasks.items[ti].aux4 = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(body, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux4);
    const npc = try self.emit(
        .{ .op = .quant_next, .flags = qflag, .b = @intCast(t.aux3) },
        t.expr,
    );
    const end_rel = self.rel_pc();
    self.code.items[t.aux2].b = end_rel;
    self.code.items[npc].a = end_rel;
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

comptime {
    _ = invalid;
    _ = ir_types;
}
