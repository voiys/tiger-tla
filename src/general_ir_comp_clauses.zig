//! Compiler invariant clause matching and bounded set upper bounds.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const invalid_pc = ir_types.invalid_pc;
const CompiledInvClause = ir_types.CompiledInvClause;
const CompiledPred = ir_types.CompiledPred;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_model = @import("general_ir_comp_model.zig");
const ClauseItem = ir_comp_model.ClauseItem;
const SeenClause = ir_comp_model.SeenClause;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const has_seen_clause = Compiler.has_seen_clause;
const init = Compiler.init;

pub fn compile_one_clause_item(
    self: *Compiler,
    it: ClauseItem,
    any_special: *bool,
) error{OutOfMemory}!?CompiledInvClause {
    assert(it.node != invalid);
    assert(it.q_arity <= 2);
    const cmi = if (it.q_arity > 0)
        self.note_mask(MaskAnalyzer.analyze_with_bounds(
            self.env,
            it.node,
            it.env,
            false,
            it.q_names[0..it.q_arity],
        ))
    else
        self.note_mask(MaskAnalyzer.analyze(self.env, it.node, it.env, false));
    if (!cmi.parallel_safe or !cmi.closed or !cmi.pure_total) return null;
    const centry = if (it.q_arity > 0)
        try self.compile_unit_forall_const(
            it.node,
            it.env,
            it.q_names[0..it.q_arity],
            it.q_doms[0..it.q_arity],
            it.q_span,
        )
    else
        try self.compile_unit_expr(it.node, it.env, false, true);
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
            .{ .node = it.node, .env = it.env },
            it.q_arity,
            it.q_names,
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
    root: NodeId,
    root_env: u32,
    seen: ?*std.ArrayList(SeenClause),
) error{OutOfMemory}!void {
    assert(cp.entry != invalid_pc);
    assert(cp.masks_closed);
    assert(cp.is_pure_total);
    var items: [32]ClauseItem = undefined;
    const n = (try self.expand_pred_items(root, root_env, &items)) orelse return;
    const base = self.inv_clauses.items.len;
    var any_special = false;
    var skipped: usize = 0;
    for (items[0..n]) |it| {
        if (seen) |sv| {
            if (it.q_arity == 0 and has_seen_clause(sv.items, it.node, it.env)) {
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
                !has_seen_clause(sv.items, it.node, it.env))
            {
                try sv.append(self.gpa, .{ .node = it.node, .env = it.env });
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
    self: *Compiler,
    it: ClauseItem,
    allow_subseteq: bool,
) error{OutOfMemory}!?struct { vi: u16, kind: ast.OpKind, rhs: NodeId } {
    assert(it.node != invalid);
    assert(it.env < self.env.cells.items.len);
    const e = self.env.node(it.node);
    if (e != .op or (e.op.kind != .in_set and (!allow_subseteq or e.op.kind != .subseteq))) {
        return null;
    }
    const args = self.env.node_ids(e.op.args);
    if (args.len != 2) return null;
    const lhs = try self.unwrap_pure_node(args[0], it.env);
    const le = self.env.node(lhs.node);
    if (le != .ident) return null;
    const vi = (try self.resolve_var_id(le.ident.name, le.ident.module_alias, lhs.env)) orelse
        return null;
    if (vi >= max_mask_vars) return null;
    return .{ .vi = @intCast(vi), .kind = e.op.kind, .rhs = args[1] };
}

pub fn match_fcn_set_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    assert(cl.entry != invalid_pc);
    assert(it.node != invalid);
    const m = (try self.match_clause_var_bin(it, false)) orelse return false;
    const rhs = try self.unwrap_pure_node(m.rhs, it.env);
    const re = self.env.node(rhs.node);
    if (re != .op or re.op.kind != .fcn_set) return false;
    const fargs = self.env.node_ids(re.op.args);
    if (fargs.len != 2) return false;
    const dom1 = (try self.eval_promoted_const(fargs[0], rhs.env)) orelse return false;
    const inner = try self.unwrap_pure_node(fargs[1], rhs.env);
    const ie = self.env.node(inner.node);
    if (ie == .op and ie.op.kind == .fcn_set) {
        const f2 = self.env.node_ids(ie.op.args);
        if (f2.len == 2) {
            if (try self.eval_promoted_const(f2[0], inner.env)) |dom2| {
                if (try self.eval_promoted_const(f2[1], inner.env)) |rset| {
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
    const rset = (try self.eval_promoted_const(fargs[1], rhs.env)) orelse return false;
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

/// Explicit-stack walk of a set-algebra tree (`cup`, `diff`, `cap`, `union_set`) that
/// yields its leaf sets; the sum of their sizes bounds the tree's cardinality.
const SetLeafWalk = struct {
    stk: [64]ValueId = undefined,
    sp: usize = 1,
    /// Stack slots and pops this walk may use; exceeding either sets `overflow`.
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
        assert(w.cap_sp <= w.stk.len);
        w.stk[w.sp] = id;
        w.sp += 1;
    }

    /// The next leaf set, or null when the walk ends (check `overflow` then).
    pub fn next(w: *SetLeafWalk, pool: *const ValuePool) ?ValueId {
        assert(w.sp <= w.cap_sp);
        assert(w.cap_sp <= w.stk.len);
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

/// Known size of a non-algebra leaf set, or null when it is unknown.
pub fn leaf_set_upper(pool: *const ValuePool, id: ValueId) ?u64 {
    assert(id != none);
    assert(pool.consistent());
    const e = pool.get(id);
    if (e.tag == .set_enum) return e.n;
    const sz = pool.known_size(id);
    if (sz < 0) return null;
    return @as(u64, @intCast(sz));
}

/// Upper bound on the cardinality of a set-algebra tree, or null when it exceeds `cap`;
/// also bounds `rec_set` / `cross` leaves through `product_set_upper`.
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

/// `set_upper_impl` without product leaves: the bound `product_set_upper` uses per factor.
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

pub fn eval_promoted_const_set(
    self: *Compiler,
    node: NodeId,
    env_id: u32,
    max_elems: u16,
) error{OutOfMemory}!?ValueId {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    const raw = (try self.eval_pure_const_node(node, env_id)) orelse return null;
    if (!self.env.pool.is_set(raw) or !self.env.pool.enumerable(raw)) return null;
    const ub = bounded_set_upper(&self.env.pool, raw, max_elems) orelse return null;
    if (ub == 0) return null;
    const en = self.env.pool.elems(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.env.pool.err_msg.clearRetainingCapacity();
            return null;
        },
    };
    const cnt = self.env.pool.elem_count(en);
    if (cnt == 0 or cnt > max_elems) return null;
    return self.promote_const_or_null(en);
}

pub fn match_subset_univ_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    assert(cl.entry != invalid_pc);
    assert(it.node != invalid);
    const m = (try self.match_clause_var_bin(it, true)) orelse return false;
    var u_node = m.rhs;
    var u_env = it.env;
    if (m.kind == .in_set) {
        const rhs = try self.unwrap_pure_node(m.rhs, it.env);
        const re = self.env.node(rhs.node);
        if (re != .op or re.op.kind != .powerset) return false;
        const pargs = self.env.node_ids(re.op.args);
        if (pargs.len != 1) return false;
        u_node = pargs[0];
        u_env = rhs.env;
    }
    const u_set = (try self.eval_promoted_const_set(
        u_node,
        u_env,
        packed_row.max_bitset_elems,
    )) orelse return false;
    cl.kind = .subset_univ;
    cl.target_var = m.vi;
    cl.range_set = u_set;
    const prev = self.var_subset_univ[m.vi];
    if (prev == none or self.env.pool.get(u_set).n < self.env.pool.get(prev).n) {
        self.var_subset_univ[m.vi] = u_set;
    }
    return true;
}

const QuantParts = struct {
    arity: u8,
    names: [2]StrId,
    sets: [2]ClauseItem,
    body: ClauseItem,
};

pub fn extract_forall_parts(
    self: *Compiler,
    it: ClauseItem,
) error{OutOfMemory}!?QuantParts {
    assert(it.node != invalid);
    assert(it.env < self.env.cells.items.len);
    const e = self.env.node(it.node);
    if (e != .quant or !e.quant.is_forall) return null;
    const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, e.quant.bounds);
    if (bs.len == 1) {
        const b = bs[0];
        if (b.is_tuple or b.set_node == invalid) return null;
        const nms = self.env.str_ids(b.names);
        if (nms.len == 2) {
            if (nms[0] == nms[1]) return null;
            return .{
                .arity = 2,
                .names = .{ nms[0], nms[1] },
                .sets = .{
                    .{ .node = b.set_node, .env = it.env },
                    .{ .node = b.set_node, .env = it.env },
                },
                .body = .{ .node = e.quant.body, .env = it.env },
            };
        }
        if (nms.len != 1) return null;
        const b2 = try self.unwrap_pure_node(e.quant.body, it.env);
        const e2 = self.env.node(b2.node);
        if (e2 == .quant and e2.quant.is_forall) {
            const bs2 = AstStore.get_slice(ast.Bound, &self.env.store.bounds, e2.quant.bounds);
            if (bs2.len == 1 and !bs2[0].is_tuple and bs2[0].set_node != invalid) {
                const nms2 = self.env.str_ids(bs2[0].names);
                if (nms2.len == 1 and nms2[0] != nms[0]) {
                    return .{
                        .arity = 2,
                        .names = .{ nms[0], nms2[0] },
                        .sets = .{
                            .{ .node = b.set_node, .env = it.env },
                            .{ .node = bs2[0].set_node, .env = b2.env },
                        },
                        .body = .{ .node = e2.quant.body, .env = b2.env },
                    };
                }
            }
        }
        return .{
            .arity = 1,
            .names = .{ nms[0], invalid },
            .sets = .{ .{ .node = b.set_node, .env = it.env }, .{ .node = invalid, .env = 0 } },
            .body = .{ .node = e.quant.body, .env = it.env },
        };
    }
    if (bs.len == 2) {
        if (bs[0].is_tuple or bs[1].is_tuple or
            bs[0].set_node == invalid or bs[1].set_node == invalid) return null;
        const n0 = self.env.str_ids(bs[0].names);
        const n1 = self.env.str_ids(bs[1].names);
        if (n0.len != 1 or n1.len != 1 or n0[0] == n1[0]) return null;
        return .{
            .arity = 2,
            .names = .{ n0[0], n1[0] },
            .sets = .{
                .{ .node = bs[0].set_node, .env = it.env },
                .{ .node = bs[1].set_node, .env = it.env },
            },
            .body = .{ .node = e.quant.body, .env = it.env },
        };
    }
    return null;
}

pub fn promote_small_enum_set(self: *Compiler, raw: ValueId, cap: u32) error{OutOfMemory}!?ValueId {
    assert(raw != none);
    assert(cap > 0);
    const pool = &self.env.pool;
    if (!pool.is_set(raw) or !pool.enumerable(raw)) return null;
    const ub = bounded_set_upper(pool, raw, cap) orelse return null;
    if (ub == 0) return null;
    const en = pool.elems(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            pool.err_msg.clearRetainingCapacity();
            return null;
        },
    };
    const cnt = pool.elem_count(en);
    if (cnt == 0 or cnt > cap) return null;
    return pool.promote(en) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => blk: {
            pool.err_msg.clearRetainingCapacity();
            break :blk null;
        },
    };
}

pub fn match_forall_parts_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    body: ClauseItem,
    arity: u8,
    in_names: [2]StrId,
    in_dom1: ValueId,
    in_dom2: ValueId,
) error{OutOfMemory}!bool {
    assert(cl.entry != invalid_pc);
    assert(body.node != invalid);
    assert(arity == 1 or arity == 2);
    const tgt = (try self.find_indexed_target(body, arity, in_names)) orelse return false;
    var names = in_names;
    var dom1 = in_dom1;
    var dom2 = in_dom2;
    if (arity == 2 and tgt.is_pair) {
        const d1 = (try self.promote_small_enum_set(dom1, 32)) orelse return false;
        const d2 = (try self.promote_small_enum_set(dom2, 32)) orelse return false;
        if (@as(u32, self.env.pool.get(d1).n) * @as(u32, self.env.pool.get(d2).n) < 25) {
            return false;
        }
        const single = try self.compile_unit_expr_with_locals(body.node, body.env, names[0..2]);
        if (single == invalid_pc) return false;
        cl.kind = .forall_pair;
        cl.single_entry = single;
        cl.single_len = @as(u32, @intCast(self.code.items.len)) - single;
        cl.target_var = tgt.var_idx;
        cl.target_mask = tgt.target_mask;
        cl.target_mask2 = tgt.target_mask2;
        cl.other_read_mask = cl.read_cur_mask & ~(tgt.target_mask | tgt.target_mask2);
        cl.dom1 = d1;
        cl.dom2 = d2;
        cl.value_only = false;
        return true;
    }
    if (arity == 2 and tgt.swapped) {
        const tn = names[0];
        names[0] = names[1];
        names[1] = tn;
        const td = dom1;
        dom1 = dom2;
        dom2 = td;
    }
    if (arity == 1 and @popCount(tgt.target_mask) > 1) {
        const ub = bounded_set_upper(&self.env.pool, dom1, 64) orelse 0;
        if (ub < 5) return false;
    }
    const single = try self.compile_unit_expr_with_locals(body.node, body.env, names[0..arity]);
    if (single == invalid_pc) return false;
    cl.kind = if (arity == 1) .forall_fcn1 else .forall_fcn2;
    cl.single_entry = single;
    cl.single_len = @as(u32, @intCast(self.code.items.len)) - single;
    cl.target_var = tgt.var_idx;
    const tmask = if (arity == 1) tgt.target_mask else (@as(u64, 1) << @intCast(tgt.var_idx));
    cl.target_mask = tmask;
    cl.other_read_mask = cl.read_cur_mask & ~tmask;
    cl.dom1 = dom1;
    cl.dom2 = dom2;
    cl.value_only = tgt.value_only and cl.other_read_mask == 0 and @popCount(tmask) == 1;
    return true;
}

pub fn match_forall_fcn_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    assert(cl.entry != invalid_pc);
    assert(it.node != invalid);
    const qp = (try self.extract_forall_parts(it)) orelse return false;
    const dom1 = (try self.eval_promoted_const(qp.sets[0].node, qp.sets[0].env)) orelse
        return false;
    var dom2: ValueId = none;
    if (qp.arity == 2) {
        dom2 = (try self.eval_promoted_const(qp.sets[1].node, qp.sets[1].env)) orelse
            return false;
    }
    return self.match_forall_parts_clause(cl, qp.body, qp.arity, qp.names, dom1, dom2);
}

pub fn body_is_mono_wrt_vars(
    self: *Compiler,
    body: NodeId,
    env_id: u32,
    bound_name: StrId,
    other_mask: u64,
) error{OutOfMemory}!bool {
    assert(body != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(bound_name != invalid);
    assert(self.env.frozen);
    if (other_mask == 0) return true;
    var items: [32]ClauseItem = undefined;
    const n = (try self.collect_pred_conjuncts(body, env_id, &items)) orelse return false;
    for (items[0..n]) |c| {
        const mi = self.note_mask(
            MaskAnalyzer.analyze_with_bound(self.env, c.node, c.env, bound_name),
        );
        if (!mi.closed or !mi.pure_total) return false;
        if ((mi.read_cur & other_mask) == 0) continue;
        const ce = self.env.node(c.node);
        if (ce != .op or (ce.op.kind != .subseteq and ce.op.kind != .in_set)) return false;
        const ca = self.env.node_ids(ce.op.args);
        if (ca.len != 2) return false;
        const lmi = self.note_mask(
            MaskAnalyzer.analyze_with_bound(self.env, ca[0], c.env, bound_name),
        );
        if (!lmi.closed or (lmi.read_cur & other_mask) != 0) return false;
        const rhs = try self.unwrap_pure_node(ca[1], c.env);
        const re = self.env.node(rhs.node);
        if (re != .ident) return false;
        const wvi = (try self.resolve_var_id(re.ident.name, re.ident.module_alias, rhs.env)) orelse
            return false;
        if (wvi >= max_mask_vars) return false;
    }
    return true;
}

pub fn match_forall_set_grow_clause(
    self: *Compiler,
    cl: *CompiledInvClause,
    it: ClauseItem,
) error{OutOfMemory}!bool {
    assert(cl.entry != invalid_pc);
    assert(it.node != invalid);
    const qp = (try self.extract_forall_parts(it)) orelse return false;
    if (qp.arity != 1) return false;
    const sn = try self.unwrap_pure_node(qp.sets[0].node, qp.sets[0].env);
    var vi: u32 = invalid;
    var excl: ValueId = none;
    switch (self.env.node(sn.node)) {
        .ident => |id| {
            vi = (try self.resolve_var_id(id.name, id.module_alias, sn.env)) orelse return false;
        },
        .op => |o| {
            if (o.kind != .set_diff) return false;
            const da = self.env.node_ids(o.args);
            if (da.len != 2) return false;
            const lhs = try self.unwrap_pure_node(da[0], sn.env);
            const le = self.env.node(lhs.node);
            if (le != .ident) return false;
            vi = (try self.resolve_var_id(le.ident.name, le.ident.module_alias, lhs.env)) orelse
                return false;
            excl = (try self.eval_promoted_const(da[1], sn.env)) orelse return false;
        },
        else => return false,
    }
    if (vi >= max_mask_vars) return false;
    const other = cl.read_cur_mask & ~(@as(u64, 1) << @intCast(vi));
    if (!try self.body_is_mono_wrt_vars(qp.body.node, qp.body.env, qp.names[0], other)) {
        return false;
    }
    const single = try self.compile_unit_expr_with_locals(
        qp.body.node,
        qp.body.env,
        qp.names[0..1],
    );
    if (single == invalid_pc) return false;
    cl.kind = .forall_set_grow;
    cl.single_entry = single;
    cl.single_len = @as(u32, @intCast(self.code.items.len)) - single;
    cl.target_var = @intCast(vi);
    cl.other_read_mask = other;
    cl.dom1 = excl;
    return true;
}
