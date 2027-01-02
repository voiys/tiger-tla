//! General expression-lowering optimizations for `ExtCompiler`:
//!   1. Multi-bound filtered-constant-set quantifiers (`\A x, y \in {u \in S : P(u)} : ...`).
//!   2. 1-arg pure narrow-set operator LUTs (`f(narrow_set)` with `|univ| <= 8`).
//!   3. 2D Cartesian integer-range function indexing (`f[a, b]` via single `fcn_index`).
//!   4. Smallest-greater-than-key narrow `CHOOSE` and invariant-inequality `CHOOSE` hoisting.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero runtime recursion.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const tailrec_mod = @import("gpu_lower_tailrec.zig");
const setmap_mod = @import("gpu_lower_setmap.zig");
const lower_types = @import("gpu_lower_types.zig");
const lower = @import("gpu_lower.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const ir = @import("bitpack_ir.zig");
const intern = @import("intern.zig");
const core_ir = @import("core_ir.zig");
const apply_mod = @import("gpu_lower_apply.zig");
const ExprWork = std.ArrayList(lower_types.ExprTask);

const ExtCompiler = lower.ExtCompiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Id = value.ValueId;
const none = intern.invalid_id;
const Err = lower_types.Err;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;

const max_pure_lut_univ: usize = 8;

/// Lowers the outer layer of a nested quantifier whose domain is a filtered constant set
/// (`\A x \in {u \in CONST : P(u)} : \A y \in ... : Body`) so multi-bound filtered quantifiers
/// do not fall back to host regions.
pub fn try_compile_filtered_quant_layer(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    is_forall: bool,
    bound: lower_types.CoreBound,
    body_id: ExprId,
    last_kind: *ValKind,
) Err!bool {
    assert(body_id < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    if (bound.set_node == none or self.prime_depth > 0) return false;
    const body_n = self.ctx.expr(t.with(body_id));
    if (body_n != .quant or body_n.quant.is_forall != is_forall) return false;
    const set_t = try self.ctx.expand(t.with(bound.set_node));
    const sn = self.ctx.expr(set_t);
    if (sn != .set_filter or sn.set_filter.bound.set_node == none) return false;
    const sf = sn.set_filter;
    const elems = (try self.resolve_const_set_elems(set_t.with(sf.bound.set_node), 64)) orelse
        return false;
    var prog = try self.new_prog();
    const exit_jop: lower_types.JumpOp = if (is_forall) .if_false else .if_true;
    for (elems) |el| {
        const ft = try self.ctx.bind_bound(set_t, sf.bound, el);
        const st = try self.eval_static_filter(ft.with(sf.pred));
        if (st) |ok| {
            if (!ok) continue;
        } else {
            try prog.sub(ft.with(sf.pred), .boolean, .boolean);
            try prog.jump(1, .if_false);
        }
        const bt = try self.ctx.bind_bound(t, bound, el);
        try prog.sub(bt.with(body_id), .boolean, .boolean);
        try prog.jump(0, exit_jop);
        if (st == null) try prog.patch(1);
    }
    try prog.quant_end(0, is_forall);
    try self.push_prog(work, &prog);
    last_kind.* = .boolean;
    return true;
}

/// Peels `.local_ref` thunks / aliases to catch 1-arg pure narrow-set ops (`Max(keys)`,
/// `PivotOf(keys)`) before `ctx.expand` inlines their body.
pub fn try_compile_narrow_op_lut_root(
    self: *ExtCompiler,
    work: *ExprWork,
    root: Term,
    last_kind: *ValKind,
) Err!bool {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    var cur = root;
    for (0..16) |_| {
        const n = self.ctx.expr(cur);
        if (n == .op_call and n.op_call.args.len == 1) {
            return try_compile_narrow_op_lut(
                self,
                work,
                cur,
                n.op_call.sym,
                n.op_call.args[0],
                last_kind,
            );
        }
        if (n != .local_ref) return false;
        const sym = n.local_ref;
        if (self.lookup_sym_id(sym)) |sb| {
            if (sb.kind == .term_alias) {
                cur = sb.kind.term_alias;
                continue;
            }
            return false;
        }
        if (self.ctx.lookup_local(cur, sym)) |ci| {
            const c = self.ctx.cells.items[ci];
            if (c.kind == .thunk) {
                cur = .{ .node = c.a, .env = c.b };
                continue;
            }
        }
        return false;
    }
    return false;
}

/// Lowers `F(S)` where `F` is a 1-arg pure top-level user definition (reads no `state_var`)
/// and `S` is a `<= 8`-bit `narrow_set` into a single partial/total `lut_lookup`.
fn subset_from_bitmask(ctx: lower.ExtCtx, univ: []const Id, mask: usize) Err!Id {
    assert(univ.len <= max_pure_lut_univ);
    assert(mask < (@as(usize, 1) << @intCast(univ.len)));
    var elems: [max_pure_lut_univ]Id = undefined;
    var count: usize = 0;
    var rem = mask;
    while (rem != 0) : (rem &= rem - 1) {
        elems[count] = univ[@ctz(rem)];
        count += 1;
    }
    return ctx.mk_set(elems[0..count]);
}

pub fn try_compile_narrow_op_lut(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    sym: SymId,
    arg_node: ExprId,
    last_kind: *ValKind,
) Err!bool {
    assert(arg_node < self.ctx.node_count());
    assert(sym < self.ctx.model.ir.syms.len);
    const si = self.ctx.sym_info(sym);
    if (si.kind != .user_def or si.def_idx == none) return false;
    if (self.ctx.lookup_local(t, sym) != null or self.lookup_sym_id(sym) != null) return false;
    const d = self.ctx.def_at(si.def_idx);
    const params = self.ctx.def_params(d);
    if (d.is_recursive or params.len != 1) return false;
    if (try tailrec_mod.def_body_reads_state_var(self.ctx, d.body)) return false;
    const arg_t = t.with(arg_node);
    const univ = (try setmap_mod.peek_narrow_set_univ(self, arg_t)) orelse return false;
    if (univ.len == 0 or univ.len > max_pure_lut_univ) return false;
    const count: usize = @as(usize, 1) << @intCast(univ.len);
    const results = try self.ctx.gpa.alloc(?Id, count);
    var valid: std.ArrayList(Id) = .empty;
    var valid_mask: u64 = 0;
    for (0..count) |mask| {
        const set_id = try subset_from_bitmask(self.ctx, univ, mask);
        const cell = try self.ctx.emit_cell(0, params[0], .val, set_id, 0);
        const val_opt = self.ctx.eval_const(.{ .node = d.body, .env = cell }) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => null,
            };
        results[mask] = val_opt;
        if (val_opt) |v| {
            try valid.append(self.ctx.gpa, v);
            if (mask < 64) valid_mask |= @as(u64, 1) << @intCast(mask);
        }
    }
    if (valid.items.len == 0) return false;
    const out_kind = layout_mod.infer_slice_val_kind(
        self.ctx.gpa,
        self.ctx.pool,
        valid.items,
    ) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    const nk: ValKind = .{ .narrow_set = univ };
    try tailrec_mod.emit_partial_lut_prog(
        self,
        work,
        arg_t,
        nk,
        results,
        valid.items,
        valid_mask,
        out_kind,
    );
    last_kind.* = out_kind;
    return true;
}

const Grid2D = struct {
    a_lo: i32,
    a_hi: i32,
    b_lo: i32,
    b_hi: i32,
    b_len: i32,
};

fn match_cartesian_int_grid(p: *const value.ValuePool, keys: []const Id) ?Grid2D {
    assert(keys.len > 0);
    assert(p.consistent());
    if (p.tag(keys[0]) != .tuple or p.get(keys[0]).n != 2) return null;
    const a0_id = p.kid(keys[0], 0);
    const b0_id = p.kid(keys[0], 1);
    if (p.tag(a0_id) != .int_v or p.tag(b0_id) != .int_v) return null;
    const a_lo = std.math.cast(i32, p.int_of(a0_id)) orelse return null;
    const b_lo = std.math.cast(i32, p.int_of(b0_id)) orelse return null;
    var b_len: usize = 0;
    while (b_len < keys.len) : (b_len += 1) {
        const kv = keys[b_len];
        if (p.tag(kv) != .tuple or p.get(kv).n != 2) return null;
        const ka = p.kid(kv, 0);
        const kb = p.kid(kv, 1);
        if (p.tag(ka) != .int_v or p.tag(kb) != .int_v) return null;
        if (p.int_of(ka) != a_lo) break;
        if (p.int_of(kb) != @as(i64, b_lo) + @as(i64, @intCast(b_len))) return null;
    }
    if (b_len == 0 or keys.len % b_len != 0) return null;
    const a_len = keys.len / b_len;
    for (keys, 0..) |kv, idx| {
        if (p.tag(kv) != .tuple or p.get(kv).n != 2) return null;
        const ka = p.kid(kv, 0);
        const kb = p.kid(kv, 1);
        if (p.tag(ka) != .int_v or p.tag(kb) != .int_v) return null;
        const exp_a: i64 = @as(i64, a_lo) + @as(i64, @intCast(idx / b_len));
        const exp_b: i64 = @as(i64, b_lo) + @as(i64, @intCast(idx % b_len));
        if (p.int_of(ka) != exp_a or p.int_of(kb) != exp_b) return null;
    }
    const a_hi = std.math.cast(i32, @as(i64, a_lo) + @as(i64, @intCast(a_len)) - 1) orelse
        return null;
    const b_hi = std.math.cast(i32, @as(i64, b_lo) + @as(i64, @intCast(b_len)) - 1) orelse
        return null;
    return .{
        .a_lo = a_lo,
        .a_hi = a_hi,
        .b_lo = b_lo,
        .b_hi = b_hi,
        .b_len = @intCast(b_len),
    };
}

fn emit_grid_coord_checked(
    prog: anytype,
    coord_t: Term,
    lo: i32,
    hi: i32,
    lbl: u8,
) Err!void {
    assert(lo <= hi);
    assert(lbl < 8);
    const kind: ValKind = .{ .int = .{ .lo = lo, .hi = hi } };
    try prog.sub(coord_t, kind, kind);
    try prog.op(.dup);
    try prog.op(.{ .int_in_range = .{ .lo = lo, .hi = hi } });
    try prog.jump(lbl, .if_true);
    try prog.op(.bail);
    try prog.patch(lbl);
    if (lo != 0) {
        try prog.op(.{ .push = ir.int_value(lo) });
        try prog.op(.int_sub);
    }
}

/// Lowers `f[a, b]` on a function place whose keys form a row-major Cartesian product of two
/// integer ranges `(a_lo..a_hi) \X (b_lo..b_hi)` into a single range-checked `fcn_index`.
pub fn try_compile_2d_fcn_index(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fcn: ExprId,
    fargs: []const ExprId,
    last_kind: *ValKind,
) Err!bool {
    assert(fcn < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    if (fargs.len != 2) return false;
    const pl = (try self.resolve_place(t.with(fcn))) orelse return false;
    if (pl.source != .current or self.prime_depth > 0) return false;
    const dn = self.pool.nodes.items[pl.dom];
    if (dn.kind != .function) return false;
    const fdom = dn.kind.function;
    const entry = self.tables.find_fcn_entry(pl.off) orelse return false;
    const fc = self.tables.functions.items[entry.layout_id];
    if (entry.key_kind != .enum_vals or fc.key_base != 0 or fc.keys != null) return false;
    const grid = match_cartesian_int_grid(self.ctx.pool, fdom.keys) orelse return false;
    const out_kind = try self.val_kind_of_dom(fdom.elem);

    var prog = try self.new_prog();
    try emit_grid_coord_checked(&prog, t.with(fargs[0]), grid.a_lo, grid.a_hi, 0);
    if (grid.b_len != 1) {
        try prog.op(.{ .push = ir.int_value(grid.b_len) });
        try prog.op(.int_mul);
    }
    try emit_grid_coord_checked(&prog, t.with(fargs[1]), grid.b_lo, grid.b_hi, 1);
    try prog.op(.int_add);
    try prog.op(.{ .fcn_index = .{ .layout = entry.layout_id, .source = pl.source } });
    try prog.add(.{ .set_kind = out_kind });
    try self.push_prog(work, &prog);
    last_kind.* = out_kind;
    return true;
}

fn is_gt_pair(ctx: lower.ExtCtx, t: Term, expr_id: ExprId, hi_sym: SymId, lo_node: *ExprId) bool {
    assert(expr_id < ctx.node_count());
    assert(hi_sym < ctx.model.ir.syms.len);
    const n = ctx.expr(t.with(expr_id));
    if (n != .op or n.op.args.len != 2) return false;
    const l = ctx.expr(t.with(n.op.args[0]));
    const r = ctx.expr(t.with(n.op.args[1]));
    if (n.op.kind == .gt and l == .local_ref and l.local_ref == hi_sym) {
        lo_node.* = n.op.args[1];
        return true;
    }
    if (n.op.kind == .lt and r == .local_ref and r.local_ref == hi_sym) {
        lo_node.* = n.op.args[0];
        return true;
    }
    return false;
}

fn is_set_diff_singleton(ctx: lower.ExtCtx, set_t: Term, base_set: Term, sym: SymId) Err!bool {
    assert(set_t.node < ctx.node_count());
    assert(base_set.node < ctx.node_count());
    const sn = ctx.expr(set_t);
    if (sn != .op or sn.op.kind != .set_diff or sn.op.args.len != 2) return false;
    const a_t = try ctx.expand(set_t.with(sn.op.args[0]));
    if (a_t.node != base_set.node or a_t.env != base_set.env) return false;
    const b_n = ctx.expr(try ctx.expand(set_t.with(sn.op.args[1])));
    if (b_n != .op or b_n.op.kind != .set_enum or b_n.op.args.len != 1) return false;
    const el = ctx.expr(set_t.with(b_n.op.args[0]));
    return el == .local_ref and el.local_ref == sym;
}

fn match_no_between_exists(
    ctx: lower.ExtCtx,
    t: Term,
    not_arm: ExprId,
    base_set: Term,
    k_sym: SymId,
    key_t: Term,
) Err!bool {
    assert(not_arm < ctx.node_count());
    assert(k_sym < ctx.model.ir.syms.len);
    const nn = ctx.expr(t.with(not_arm));
    if (nn != .op or nn.op.kind != .not_op or nn.op.args.len != 1) return false;
    const qn = ctx.expr(t.with(nn.op.args[0]));
    if (qn != .quant or qn.quant.is_forall or qn.quant.bound.set_node == none) return false;
    const j_sym = qn.quant.bound.sym;
    if (j_sym == k_sym) return false;
    const qset_t = try ctx.expand(t.with(qn.quant.bound.set_node));
    if (!try is_set_diff_singleton(ctx, qset_t, base_set, k_sym)) return false;
    const qbody = ctx.expr(t.with(qn.quant.body));
    if (qbody != .op or qbody.op.kind != .and_ or qbody.op.args.len != 2) return false;
    var lo_id: ExprId = none;
    var hi_id: ExprId = none;
    const c0 = qbody.op.args[0];
    const c1 = qbody.op.args[1];
    if (is_gt_pair(ctx, t, c0, j_sym, &lo_id) and is_gt_pair(ctx, t, c1, k_sym, &hi_id)) {
        const hi_e = ctx.expr(t.with(hi_id));
        const lo_t = try ctx.expand(t.with(lo_id));
        return hi_e == .local_ref and hi_e.local_ref == j_sym and
            lo_t.node == key_t.node and lo_t.env == key_t.env;
    }
    return false;
}

fn match_choose_and2(
    self: *const ExtCompiler,
    t: Term,
    bound: lower_types.CoreBound,
    body: ExprId,
) ?[2]ExprId {
    assert(body < self.ctx.node_count());
    assert(self.next_local <= 16);
    if (bound.set_node == none or self.next_local >= 14) return null;
    const bn = self.ctx.expr(t.with(body));
    if (bn != .op or bn.op.kind != .and_ or bn.op.args.len != 2) return null;
    return .{ bn.op.args[0], bn.op.args[1] };
}

fn finish_choose_prog(
    self: *ExtCompiler,
    work: *ExprWork,
    prog: anytype,
    out_kind: ValKind,
    first_slot: u4,
    n_slots: u4,
    done_lbl: u8,
    last_kind: *ValKind,
) Err!bool {
    assert(n_slots >= 1);
    assert(@as(u8, first_slot) + n_slots <= 16);
    try prog.op(.bail);
    try prog.patch(done_lbl);
    try prog.add(.{ .set_kind = out_kind });
    try prog.free_locals(self.binds.items.len, first_slot);
    try self.push_prog(work, prog);
    self.next_local = first_slot + n_slots;
    last_kind.* = out_kind;
    return true;
}

/// Matches `CHOOSE k \in narrow_int_set : k > key /\ ~(\E j \in S \ {k} : j > key /\ j < k)`
/// and emits a compact sorted ascending scan over `univ` (O(|univ|) ops instead of O(|univ|^2)).
pub fn try_compile_next_gt_choose(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    bound: lower_types.CoreBound,
    body: ExprId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!bool {
    assert(body < self.ctx.node_count());
    const arms = match_choose_and2(self, t, bound, body) orelse return false;
    var key_node: ExprId = none;
    var not_arm: ExprId = none;
    if (is_gt_pair(self.ctx, t, arms[0], bound.sym, &key_node)) {
        not_arm = arms[1];
    } else if (is_gt_pair(self.ctx, t, arms[1], bound.sym, &key_node)) {
        not_arm = arms[0];
    } else return false;
    if (try apply_mod.expr_mentions_syms(self.ctx, key_node, &.{bound.sym})) return false;
    const set_t = try self.ctx.expand(t.with(bound.set_node));
    const key_t = try self.ctx.expand(t.with(key_node));
    if (!try match_no_between_exists(self.ctx, t, not_arm, set_t, bound.sym, key_t)) return false;
    const univ = (try setmap_mod.peek_narrow_set_univ(self, set_t)) orelse return false;
    if (univ.len == 0 or univ.len > 64) return false;
    const p = self.ctx.pool;
    var vals: [64]i32 = undefined;
    var order: [64]u8 = undefined;
    for (univ, 0..) |ev, i| {
        if (p.tag(ev) != .int_v) return false;
        vals[i] = std.math.cast(i32, p.int_of(ev)) orelse return false;
        order[i] = @intCast(i);
    }
    for (1..univ.len) |i| {
        const k = order[i];
        var j = i;
        while (j > 0 and vals[k] < vals[order[j - 1]]) : (j -= 1) order[j] = order[j - 1];
        order[j] = k;
    }
    return emit_next_gt_prog(
        self,
        work,
        set_t,
        key_t,
        univ,
        &vals,
        order[0..univ.len],
        hint,
        last_kind,
    );
}

fn emit_next_gt_prog(
    self: *ExtCompiler,
    work: *ExprWork,
    set_t: Term,
    key_t: Term,
    univ: []const Id,
    vals: *const [64]i32,
    order: []const u8,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!bool {
    assert(order.len == univ.len);
    assert(self.next_local < 14);
    const out_kind = hint orelse
        try layout_mod.infer_slice_val_kind(self.ctx.gpa, self.ctx.pool, univ);
    const s_slot = self.next_local;
    const k_slot = self.next_local + 1;
    const nk: ValKind = .{ .narrow_set = univ };
    var prog = try self.new_prog();
    try prog.sub(set_t, nk, nk);
    try prog.op(.{ .store_local = s_slot });
    try prog.sub(key_t, layout_mod.any_int_kind, layout_mod.any_int_kind);
    try prog.op(.{ .store_local = k_slot });
    for (order) |idx| {
        try prog.local_bit_test(s_slot, @as(u64, 1) << @intCast(idx));
        try prog.jump(0, .if_false);
        try prog.op(.{ .push = ir.int_value(vals[idx]) });
        try prog.op(.{ .load_local = k_slot });
        try prog.op(.{ .int_cmp = .gt });
        try prog.jump(0, .if_false);
        try prog.op(.{ .push = try self.encode_const_for_kind(univ[idx], out_kind) });
        try prog.jump(1, .always);
        try prog.patch(0);
    }
    return finish_choose_prog(self, work, &prog, out_kind, s_slot, 2, 1, last_kind);
}

/// Lowers `CHOOSE x \in CONST_SET : P(x) /\ (x # invariant_rhs)` by evaluating `invariant_rhs`
/// once into a local slot before iterating `x \in CONST_SET` (avoids O(|CONST_SET|) duplication).
pub fn try_compile_const_choose_ne_hoist(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    bound: lower_types.CoreBound,
    body: ExprId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!bool {
    assert(body < self.ctx.node_count());
    const arms = match_choose_and2(self, t, bound, body) orelse return false;
    const c1 = self.ctx.expr(t.with(arms[1]));
    if (c1 != .op or c1.op.kind != .ne or c1.op.args.len != 2) return false;
    const l = self.ctx.expr(t.with(c1.op.args[0]));
    const r = self.ctx.expr(t.with(c1.op.args[1]));
    const rhs_node: ExprId = if (l == .local_ref and l.local_ref == bound.sym)
        c1.op.args[1]
    else if (r == .local_ref and r.local_ref == bound.sym)
        c1.op.args[0]
    else
        return false;
    if (try apply_mod.expr_mentions_syms(self.ctx, rhs_node, &.{bound.sym})) return false;
    if (try self.ctx.eval_const(t.with(rhs_node)) != null) return false;
    const elems = (try self.resolve_const_set_elems(t.with(bound.set_node), 64)) orelse
        return false;
    if (elems.len == 0) return error.Bail;
    const elem_kind = try layout_mod.infer_slice_val_kind(self.ctx.gpa, self.ctx.pool, elems);
    const out_kind = hint orelse elem_kind;
    const rhs_slot = self.next_local;
    var prog = try self.new_prog();
    try prog.sub(t.with(rhs_node), elem_kind, elem_kind);
    try prog.op(.{ .store_local = rhs_slot });
    for (elems) |el| {
        const bt = try self.ctx.bind_bound(t, bound, el);
        const enc_el = try self.encode_const_for_kind(el, elem_kind);
        try prog.op(.{ .load_local = rhs_slot });
        try prog.op(.{ .push = enc_el });
        try prog.op(.eq);
        try prog.jump(1, .if_true);
        try prog.sub(bt.with(arms[0]), .boolean, .boolean);
        try prog.jump(1, .if_false);
        try prog.op(.{ .push = try self.encode_const_for_kind(el, out_kind) });
        try prog.jump(0, .always);
        try prog.patch(1);
    }
    return finish_choose_prog(self, work, &prog, out_kind, rhs_slot, 1, 0, last_kind);
}
