//! CoreIR compiler invariant clause matching and bounded set upper bounds.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const CompiledInvClause = ir_types.CompiledInvClause;
const CompiledPred = ir_types.CompiledPred;
const ClauseItem = ir_comp_ctx.ClauseItem;
const SeenClause = ir_comp_ctx.SeenClause;
const invalid = core_ir.invalid_id;
const invalid_pc = ir_types.invalid_pc;
const none = value.none;
const max_mask_vars = general_ir.max_mask_vars;

pub fn compile_one_clause_item(
    self: *Compiler,
    it: ClauseItem,
    any_special: *bool,
) error{OutOfMemory}!?CompiledInvClause {
    assert(it.expr < self.ir().tags.len);
    assert(it.q_arity <= 2);
    const cmi = if (it.q_arity > 0)
        self.analyze_mask_bounds(it.expr, false, it.q_syms[0..it.q_arity])
    else
        self.analyze_mask(it.expr, false);
    if (!cmi.parallel_safe or !cmi.closed or !cmi.pure_total) return null;
    const centry = if (it.q_arity > 0)
        try self.compile_unit_forall_const(
            it.expr,
            it.q_syms[0..it.q_arity],
            it.q_doms[0..it.q_arity],
            it.q_span,
        )
    else
        try self.compile_unit_expr(it.expr, false, true);
    if (centry == invalid_pc) return null;
    const clen: u32 = @as(u32, @intCast(self.code.items.len)) - centry;
    var cl: CompiledInvClause = .{
        .entry = centry,
        .code_len = clen,
        .read_cur_mask = cmi.read_cur,
        .masks_closed = true,
        .is_pure_total = true,
    };
    if (it.q_arity > 0) {
        if (try self.match_forall_parts_clause(
            &cl,
            it.expr,
            it.q_arity,
            it.q_syms,
            it.q_doms[0],
            it.q_doms[1],
        )) any_special.* = true;
    } else if (try self.match_fcn_set_clause(&cl, it)) {
        any_special.* = true;
    } else if (try self.match_subset_univ_clause(&cl, it)) {
        any_special.* = true;
    } else if (try self.match_forall_fcn_clause(&cl, it)) {
        any_special.* = true;
    } else if (try self.match_forall_set_grow_clause(&cl, it)) {
        any_special.* = true;
    }
    return cl;
}

pub fn compile_pred_clauses(
    self: *Compiler,
    cp: *CompiledPred,
    root: ExprId,
    seen: ?*std.ArrayList(SeenClause),
) error{OutOfMemory}!void {
    assert(cp.entry != invalid_pc);
    assert(cp.masks_closed);
    assert(cp.is_pure_total);
    var items: [32]ClauseItem = undefined;
    const n = (try self.expand_pred_items(root, &items)) orelse return;
    const base = self.inv_clauses.items.len;
    var any_special = false;
    var skipped: usize = 0;
    for (items[0..n]) |it| {
        if (seen) |sv| {
            if (it.q_arity == 0 and Compiler.has_seen_clause(sv.items, it.expr)) {
                skipped += 1;
                continue;
            }
        }
        const cl = (try self.compile_one_clause_item(it, &any_special)) orelse {
            self.inv_clauses.shrinkRetainingCapacity(base);
            return;
        };
        try self.inv_clauses.append(self.gpa, cl);
    }
    if (seen) |sv| {
        for (items[0..n]) |it| {
            if (it.q_arity == 0 and sv.items.len < 1024 and
                !Compiler.has_seen_clause(sv.items, it.expr))
            {
                try sv.append(self.gpa, .{ .expr = it.expr });
            }
        }
    }
    const added = self.inv_clauses.items.len - base;
    if (added == 0 and skipped > 0) {
        cp.all_covered = true;
        return;
    }
    if (added == 1 and skipped == 0 and !any_special) {
        self.inv_clauses.shrinkRetainingCapacity(base);
        return;
    }
    cp.clause_start = @intCast(base);
    cp.clause_len = @intCast(added);
}

pub fn match_clause_var_bin(
    self: *const Compiler,
    it: ClauseItem,
    allow_subseteq: bool,
) ?struct { vi: u16, op: CoreOp, rhs: ExprId } {
    const ci = self.ir();
    assert(it.expr < ci.tags.len);
    if (ci.tags[it.expr] != .op) return null;
    const op = ci.op_of(it.expr);
    if (op != .in_set and (!allow_subseteq or op != .subseteq)) return null;
    const args = ci.ids_slice(ci.b[it.expr], ci.c[it.expr]);
    if (args.len != 2) return null;
    const vi = self.as_cur_var_id(args[0]) orelse return null;
    if (vi >= max_mask_vars) return null;
    return .{ .vi = @intCast(vi), .op = op, .rhs = args[1] };
}

fn eval_promoted_range_set(self: *Compiler, expr: ExprId) error{OutOfMemory}!?ValueId {
    assert(expr < self.ir().tags.len);
    assert(self.pool.consistent());
    const raw = (try self.eval_pure_const_expr(expr)) orelse return null;
    if (!self.pool.is_set(raw)) return null;
    if (!self.safe_to_promote_const(raw, true)) return null;
    return self.promote_const_or_null_mode(raw, true);
}

pub fn match_fcn_set_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(cl.entry != invalid_pc);
    assert(it.expr < ci.tags.len);
    const m = self.match_clause_var_bin(it, false) orelse return false;
    const rhs = self.unwrap_pure_expr(m.rhs);
    if (ci.tags[rhs] != .op or ci.op_of(rhs) != .fcn_set) return false;
    const fargs = ci.ids_slice(ci.b[rhs], ci.c[rhs]);
    if (fargs.len != 2) return false;
    const dom1 = (try self.eval_promoted_const(fargs[0])) orelse return false;
    const inner = self.unwrap_pure_expr(fargs[1]);
    if (ci.tags[inner] == .op and ci.op_of(inner) == .fcn_set) {
        const f2 = ci.ids_slice(ci.b[inner], ci.c[inner]);
        if (f2.len == 2) {
            if (try self.eval_promoted_const(f2[0])) |dom2| {
                if (try eval_promoted_range_set(self, f2[1])) |rset| {
                    cl.kind = .fcn_set2;
                    cl.target_var = m.vi;
                    cl.dom1 = dom1;
                    cl.dom2 = dom2;
                    cl.range_set = rset;
                    cl.range_cache_idx = try self.intern_range_set(rset);
                    return true;
                }
            }
        }
    }
    const rset = (try eval_promoted_range_set(self, fargs[1])) orelse return false;
    cl.kind = .fcn_set1;
    cl.target_var = m.vi;
    cl.dom1 = dom1;
    cl.range_set = rset;
    cl.range_cache_idx = try self.intern_range_set(rset);
    return true;
}

pub fn product_set_upper(pool: *const ValuePool, id: ValueId, cap: u64) ?u64 {
    assert(id != none);
    assert(cap > 0);
    const e = pool.get(id);
    assert(e.tag == .rec_set or e.tag == .cross);
    if (e.i >= 0) {
        const u: u64 = @intCast(e.i);
        return if (u <= cap) u else null;
    }
    const off: u32 = if (e.tag == .rec_set) e.n else 0;
    var prod: u64 = 1;
    for (0..e.n) |k| {
        const comp = pool.kid(id, off + @as(u32, @intCast(k)));
        const cu = flat_set_upper(pool, comp, cap) orelse return null;
        if (cu == 0) return 0;
        if (prod > cap / cu) return null;
        prod *= cu;
    }
    return prod;
}

const SetLeafWalk = struct {
    stk: [64]ValueId = undefined,
    sp: usize = 1,
    cap_sp: usize,
    max_steps: u32,
    steps: u32 = 0,
    overflow: bool = false,

    pub fn init(root: ValueId, cap_sp: usize, max_steps: u32) SetLeafWalk {
        assert(root != none);
        assert(cap_sp <= 64);
        var w: SetLeafWalk = .{ .cap_sp = cap_sp, .max_steps = max_steps };
        w.stk[0] = root;
        return w;
    }

    pub fn push(w: *SetLeafWalk, id: ValueId) void {
        assert(w.sp < w.cap_sp);
        w.stk[w.sp] = id;
        w.sp += 1;
    }

    pub fn next(w: *SetLeafWalk, pool: *const ValuePool) ?ValueId {
        assert(w.sp <= w.cap_sp);
        while (w.sp > 0) {
            if (w.steps >= w.max_steps) break;
            w.steps += 1;
            w.sp -= 1;
            const id = w.stk[w.sp];
            const e = pool.get(id);
            const kids: usize = switch (e.tag) {
                .cup => 2,
                .diff, .cap => 1,
                .union_set => e.n,
                else => return id,
            };
            if (w.sp + kids > w.cap_sp) {
                w.overflow = true;
                return null;
            }
            switch (e.tag) {
                .cup => {
                    w.push(e.a);
                    w.push(e.b);
                },
                .diff, .cap => w.push(e.a),
                else => for (0..e.n) |k| w.push(pool.kid(id, @intCast(k))),
            }
        }
        w.overflow = w.sp > 0;
        return null;
    }
};

pub fn leaf_set_upper(pool: *const ValuePool, id: ValueId) ?u64 {
    assert(id != none);
    assert(pool.consistent());
    const e = pool.get(id);
    if (e.tag == .set_enum) return e.n;
    const sz = pool.known_size(id);
    if (sz < 0) return null;
    return @as(u64, @intCast(sz));
}

pub fn set_upper_impl(pool: *const ValuePool, root: ValueId, cap: u64) ?u64 {
    assert(root != none);
    assert(cap > 0);
    var w: SetLeafWalk = .init(root, 64, 256);
    var total: u64 = 0;
    while (w.next(pool)) |id| {
        const tag = pool.get(id).tag;
        const u = (if (tag == .rec_set or tag == .cross)
            product_set_upper(pool, id, cap)
        else
            leaf_set_upper(pool, id)) orelse return null;
        if (u > cap or total + u > cap) return null;
        total += u;
    }
    return if (w.overflow) null else total;
}

pub fn flat_set_upper(pool: *const ValuePool, root: ValueId, cap: u64) ?u64 {
    assert(root != none);
    assert(cap > 0);
    var w: SetLeafWalk = .init(root, 32, 128);
    var total: u64 = 0;
    while (w.next(pool)) |id| {
        const u = leaf_set_upper(pool, id) orelse return null;
        if (u > cap or total + u > cap) return null;
        total += u;
    }
    return if (w.overflow) null else total;
}

pub fn bounded_set_upper(pool: *const ValuePool, root: ValueId, cap: u64) ?u64 {
    assert(root != none);
    assert(cap > 0);
    return set_upper_impl(pool, root, cap);
}

pub fn match_subset_univ_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(cl.entry != invalid_pc);
    const m = self.match_clause_var_bin(it, true) orelse return false;
    var u_expr = m.rhs;
    if (m.op == .in_set) {
        const rhs = self.unwrap_pure_expr(m.rhs);
        if (ci.tags[rhs] != .op or ci.op_of(rhs) != .powerset) return false;
        const pargs = ci.ids_slice(ci.b[rhs], ci.c[rhs]);
        if (pargs.len != 1) return false;
        u_expr = pargs[0];
    }
    const u_set = (try self.eval_promoted_const_set(u_expr, packed_row.max_bitset_elems)) orelse
        return false;
    cl.kind = .subset_univ;
    cl.target_var = m.vi;
    cl.range_set = u_set;
    const prev = self.var_subset_univ[m.vi];
    if (prev == none or self.pool.get(u_set).n < self.pool.get(prev).n) {
        self.var_subset_univ[m.vi] = u_set;
    }
    return true;
}

pub const QuantParts = struct {
    arity: u8,
    syms: [2]SymId,
    sets: [2]ExprId,
    body: ExprId,
};

pub fn extract_forall_parts(self: *const Compiler, it: ClauseItem) ?QuantParts {
    const ci = self.ir();
    assert(it.expr < ci.tags.len);
    const e1 = self.unwrap_pure_expr(it.expr);
    if (ci.tags[e1] != .quant_all) return null;
    const s1 = ci.a[e1];
    const set1 = ci.b[e1];
    const body1 = ci.c[e1];
    const e2 = self.unwrap_pure_expr(body1);
    if (ci.tags[e2] == .quant_all) {
        return .{
            .arity = 2,
            .syms = .{ s1, ci.a[e2] },
            .sets = .{ set1, ci.b[e2] },
            .body = ci.c[e2],
        };
    }
    return .{
        .arity = 1,
        .syms = .{ s1, invalid },
        .sets = .{ set1, invalid },
        .body = body1,
    };
}

pub fn match_forall_parts_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    body: ExprId,
    arity: u8,
    syms: [2]SymId,
    dom1: ValueId,
    dom2: ValueId,
) error{OutOfMemory}!bool {
    assert(arity >= 1);
    assert(arity <= 2);
    assert(body < self.ir().tags.len);
    const tgt = self.find_indexed_target(body, syms[0..arity]) orelse return false;
    const se = try self.compile_unit_expr_with_locals(body, syms[0..arity]);
    if (se == invalid_pc) return false;
    cl.kind = if (arity == 2) (if (tgt.is_pair) .forall_pair else .forall_fcn2) else .forall_fcn1;
    cl.single_entry = se;
    cl.single_len = @as(u32, @intCast(self.code.items.len)) - se;
    cl.target_var = tgt.var_idx;
    cl.target_mask = tgt.target_mask;
    cl.dom1 = dom1;
    cl.dom2 = dom2;
    cl.value_only = tgt.value_only;
    return true;
}

pub fn eval_forall_doms(
    self: *Compiler,
    sets: [2]ExprId,
    arity: u8,
) error{OutOfMemory}!?[2]ValueId {
    assert(arity >= 1);
    assert(arity <= 2);
    const dom1 = (try self.eval_promoted_const(sets[0])) orelse return null;
    if (!self.pool.is_set(dom1) or !self.pool.enumerable(dom1)) return null;
    var dom2: ValueId = none;
    if (arity == 2) {
        dom2 = (try self.eval_promoted_const(sets[1])) orelse return null;
        if (!self.pool.is_set(dom2) or !self.pool.enumerable(dom2)) return null;
    }
    return .{ dom1, dom2 };
}

pub fn match_forall_fcn_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    assert(cl.entry != invalid_pc);
    assert(it.expr < self.ir().tags.len);
    const qp = self.extract_forall_parts(it) orelse return false;
    if (try eval_forall_doms(self, qp.sets, qp.arity)) |doms| {
        if (try self.match_forall_parts_clause(
            cl,
            qp.body,
            qp.arity,
            qp.syms,
            doms[0],
            doms[1],
        )) return true;
    }
    if (qp.arity != 2) return false;
    // Nested `\A p \in ConstSet : \A i \in f(v[p]) : P(v[p][i])` falls back to arity-1
    // so dirty-slot incremental checks and LeafPredCache still apply to the outer binder.
    const ci = self.ir();
    const e1 = self.unwrap_pure_expr(it.expr);
    assert(ci.tags[e1] == .quant_all);
    const doms1 = (try eval_forall_doms(self, .{ ci.b[e1], invalid }, 1)) orelse return false;
    return self.match_forall_parts_clause(
        cl,
        ci.c[e1],
        1,
        .{ ci.a[e1], invalid },
        doms1[0],
        none,
    );
}

pub fn body_is_mono_wrt_vars(self: *const Compiler, root: ExprId, var_mask: u64) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    if (var_mask == 0) return false;
    var stk: [64]struct { expr: ExprId, neg: bool } = undefined;
    var sp: usize = 1;
    stk[0] = .{ .expr = root, .neg = false };
    var saw_var = false;
    var steps: u32 = 0;
    while (sp > 0 and steps < 256) : (steps += 1) {
        sp -= 1;
        const cur = stk[sp];
        const e = cur.expr;
        switch (ci.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .local_ref => {},
            .state_var => {
                const bit = @as(u64, 1) << @intCast(ci.a[e] & 63);
                if ((var_mask & bit) != 0) {
                    if (!cur.neg) return false;
                    saw_var = true;
                }
            },
            .op => {
                const op = ci.op_of(e);
                const args = ci.ids_slice(ci.b[e], ci.c[e]);
                switch (op) {
                    .and_, .or_ => {
                        if (sp + args.len > stk.len) return false;
                        for (args) |a| {
                            stk[sp] = .{ .expr = a, .neg = cur.neg };
                            sp += 1;
                        }
                    },
                    .in_set, .subseteq => {
                        if (args.len != 2 or cur.neg) return false;
                        if ((self.analyze_mask(args[0], false).read_cur & var_mask) != 0)
                            return false;
                        if (sp >= stk.len) return false;
                        stk[sp] = .{ .expr = args[1], .neg = true };
                        sp += 1;
                    },
                    .eq => {
                        if (self.analyze_mask(e, false).read_cur & var_mask != 0) return false;
                    },
                    else => {
                        if (self.analyze_mask(e, false).read_cur & var_mask != 0) return false;
                    },
                }
            },
            .tuple_proj => {
                if (self.analyze_mask(e, false).read_cur & var_mask != 0) return false;
            },
            else => {
                if (self.analyze_mask(e, false).read_cur & var_mask != 0) return false;
            },
        }
    }
    return sp == 0 and saw_var;
}

pub fn match_forall_set_grow_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(cl.entry != invalid_pc);
    const e = self.unwrap_pure_expr(it.expr);
    if (ci.tags[e] != .quant_all) return false;
    const sym = ci.a[e];
    const set_expr = ci.b[e];
    const body = ci.c[e];
    const vi = self.as_cur_var_id(set_expr) orelse return false;
    if (vi >= max_mask_vars) return false;
    const vbit = @as(u64, 1) << @intCast(vi);
    const other_mask = cl.read_cur_mask & ~vbit;
    if (other_mask == 0) {
        const bm = self.analyze_mask_bounds(body, false, &.{sym});
        if (!bm.closed or !bm.pure_total or !bm.parallel_safe or
            bm.read_cur != 0 or bm.read_nxt != 0 or bm.write != 0)
        {
            return false;
        }
    } else if (!self.body_is_mono_wrt_vars(body, other_mask)) {
        return false;
    }
    const se = try self.compile_unit_expr_with_locals(body, &.{sym});
    if (se == invalid_pc) return false;
    cl.kind = .forall_set_grow;
    cl.single_entry = se;
    cl.single_len = @as(u32, @intCast(self.code.items.len)) - se;
    cl.target_var = @intCast(vi);
    cl.target_mask = vbit;
    cl.other_read_mask = other_mask;
    return true;
}
