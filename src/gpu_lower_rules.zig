//! Stage 3A rule subsystems of the general GPU lowerer, split out of `gpu_lower.zig`:
//! post-pass `GpuBitRule`/`GpuDeltaRule` folding, reject-pattern invariant folding, recursive
//! `Sum` lowering, flat `SYMMETRY`/`VIEW` lowering, and the retained BTOR2 static layout.
//! Imports `gpu_lower.zig` for the shared compiler types (circular imports are fine in Zig).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const value = @import("value.zig");
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const dom_infer = @import("gpu_dom_infer.zig");
const lower = @import("gpu_lower.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuOp = gpu_ir.GpuOp;
const LowerDiag = gpu_ir.LowerDiag;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const ExtCompiler = lower.ExtCompiler;
const FoldVal = ExtCompiler.FoldVal;
const ValKind = lower.ValKind;
const DomPool = lower.DomPool;
const DomId = lower.DomId;
const DomKind = lower.DomKind;
const VarLayoutInfo = lower.VarLayoutInfo;
const LayoutTables = lower.LayoutTables;
const max_items = lower.max_items;
const max_work = lower.max_work;
const max_const_enum: u32 = 16_384;
const scan_domains = lower.scan_term_for_domains;
const map_eval_err = lower.map_eval_err;
const try_lower_extended = lower.try_lower_extended;

pub fn vars_trusted(vars: []const VarLayoutInfo) bool {
    assert(vars.len > 0 and vars.len <= 64);
    for (vars) |v| if (v.speculative) return false;
    assert(vars[0].dom != none);
    return true;
}

// ---- Recursive `Sum(f, S)` Set-Sum Lowering ----

fn sum_literal_int(store: *const ast.AstStore, node: ast.NodeId, n: i64) bool {
    assert(node < store.nodes.items.len);
    assert(n >= 0);
    const e = store.node(node);
    return e == .int_lit and e.int_lit == n;
}

fn sum_plain_ident(store: *const ast.AstStore, node: ast.NodeId, name: ast.StrId) bool {
    assert(node < store.nodes.items.len);
    assert(name != none);
    const e = store.node(node);
    return e == .ident and e.ident.name == name and e.ident.module_alias == none;
}

fn sum_match_op(ctx: ExtCtx, node: ast.NodeId, kind: ast.OpKind, len: u32) ?[]const ast.NodeId {
    assert(node < ctx.store.nodes.items.len);
    const n = ctx.store.node(node);
    if (n != .op or n.op.kind != kind or n.op.args.len != len) return null;
    const xs = ctx.args(n.op.args);
    assert(xs.len == len);
    return xs;
}

/// `CHOOSE x \in S : TRUE` over the second parameter `set_name`.
fn sum_choose(ctx: ExtCtx, node: ast.NodeId, set_name: ast.StrId) bool {
    assert(set_name < ctx.env.strings.count());
    const term = ctx.store.node(node);
    if (term != .choose) return false;
    const c = term.choose;
    if (c.bound.set_node == none or c.bound.is_tuple or c.bound.names.len != 1) return false;
    const predicate = ctx.store.node(c.body);
    assert(c.bound.set_node < ctx.store.nodes.items.len);
    return predicate == .bool_lit and predicate.bool_lit and
        sum_plain_ident(ctx.store, c.bound.set_node, set_name);
}

/// Matches `RECURSIVE Sum(_, _); Sum(f, S) == IF S = {} THEN 0
/// ELSE LET x == CHOOSE x \in S : TRUE IN f[x] + Sum(f, S \ {x})` structurally.
fn is_recursive_sum(ctx: ExtCtx, def: ast.DefNode) bool {
    assert(ctx.store.defs.items.len > 0);
    assert(def.name != none);
    if (!def.is_recursive or def.params.len != 2 or def.body == none) return false;
    const ps = ast.AstStore.get_slice(ast.Param, &ctx.store.params, def.params);
    if (ps[0].arity != 0 or ps[1].arity != 0 or ps[0].name == ps[1].name) return false;
    if (ps[0].name == def.name or ps[1].name == def.name) return false;
    const body = ctx.store.node(def.body);
    if (body != .if_expr or !sum_literal_int(ctx.store, body.if_expr.then_br, 0)) return false;
    const cond = sum_match_op(ctx, body.if_expr.cond, .eq, 2) orelse return false;
    if (!sum_plain_ident(ctx.store, cond[0], ps[1].name)) return false;
    if (sum_match_op(ctx, cond[1], .set_enum, 0) == null) return false;
    const let_ = ctx.store.node(body.if_expr.else_br);
    if (let_ != .let_in or let_.let_in.defs.len != 1 or let_.let_in.insts.len != 0) return false;
    const l = let_.let_in;
    const local = ctx.store.defs.items[ctx.store.def_ids.items[l.defs.start]];
    if (local.params.len != 0 or local.is_recursive or local.inst_id != none) return false;
    if (local.body == none or local.name == def.name) return false;
    if (local.name == ps[0].name or local.name == ps[1].name) return false;
    if (!sum_choose(ctx, local.body, ps[1].name)) return false;
    const plus = sum_match_op(ctx, l.body, .add, 2) orelse return false;
    const lookup = ctx.store.node(plus[0]);
    if (lookup != .fcn_apply or lookup.fcn_apply.args.len != 1) return false;
    if (!sum_plain_ident(ctx.store, lookup.fcn_apply.fcn, ps[0].name)) return false;
    if (!sum_plain_ident(ctx.store, ctx.args(lookup.fcn_apply.args)[0], local.name)) return false;
    return sum_recursive_step(ctx, plus[1], def.name, ps, local.name);
}

fn sum_recursive_step(
    ctx: ExtCtx,
    node: ast.NodeId,
    def_name: ast.StrId,
    ps: []const ast.Param,
    local_name: ast.StrId,
) bool {
    assert(ps.len == 2);
    assert(node < ctx.store.nodes.items.len);
    const step = ctx.store.node(node);
    if (step != .apply or step.apply.op_name != def_name) return false;
    if (step.apply.module_alias != none or step.apply.args.len != 2) return false;
    const actuals = ctx.args(step.apply.args);
    if (!sum_plain_ident(ctx.store, actuals[0], ps[0].name)) return false;
    const diff = sum_match_op(ctx, actuals[1], .set_diff, 2) orelse return false;
    const one = sum_match_op(ctx, diff[1], .set_enum, 1) orelse return false;
    return sum_plain_ident(ctx.store, diff[0], ps[1].name) and
        sum_plain_ident(ctx.store, one[0], local_name);
}

/// Whether `t` applies the user's structurally-matched recursive `Sum(f, S)` definition.
fn sum_definition(ctx: ExtCtx, t: Term) bool {
    const call = ctx.expr(t).apply;
    assert(t.env < ctx.env.cells.items.len);
    if (call.module_alias != none or call.args.len != 2) return false;
    if (ctx.lookup_local(t, call.op_name) != null) return false;
    const scope = ctx.env.scopes.items[ctx.env.cells.items[t.env].scope];
    const sym = ctx.env.mod_syms.items[scope.module].get(call.op_name) orelse return false;
    if (sym.kind != .def or sym.scope != none) return false;
    if (ctx.env.def_over.get(sym.id) != null) return false;
    assert(sym.id < ctx.store.defs.items.len);
    const def = ctx.store.defs.items[sym.id];
    assert(def.name == call.op_name);
    return is_recursive_sum(ctx, def);
}

const SumInd = struct { term: Term, positive: bool };

/// Pushes the operands of `not` / matching-polarity `/\` or `\/`; false if `n` is a leaf.
fn sum_push_junct(
    ctx: ExtCtx,
    work: *std.ArrayList(SumInd),
    t: Term,
    op: @FieldType(ast.Expr, "op"),
    item: SumInd,
) Err!bool {
    const xs = ctx.args(op.args);
    assert(t.env < ctx.env.cells.items.len);
    assert(work.items.len <= max_work);
    if (op.kind == .not_op and xs.len == 1) {
        try work.append(ctx.gpa, .{ .term = t.with(xs[0]), .positive = !item.positive });
        return true;
    }
    const all = op.kind == .and_op or op.kind == .conj_list;
    const any = op.kind == .or_op or op.kind == .disj_list;
    if (!((item.positive and all) or (!item.positive and any))) return false;
    for (xs) |id| try work.append(ctx.gpa, .{ .term = t.with(id), .positive = item.positive });
    return true;
}

/// `grid[key]` reading a boolean state bit of the current state: its bit offset.
fn sum_boolean_bit(self: *ExtCompiler, t: Term) Err!u16 {
    assert(self.prime_depth == 0);
    const pl = (try self.resolve_place(t)) orelse return error.Bail;
    if (pl.source != .current) return error.Bail;
    if (self.pool.nodes.items[pl.dom].kind != .boolean) return error.Bail;
    const field = self.pool.scalar_field(pl.dom, pl.off, null) orelse return error.Bail;
    assert(field.width == 1);
    return field.offset;
}

fn sum_indicator_bit(self: *ExtCompiler, term: Term, positive: bool) Err!?u16 {
    assert(term.node < self.ctx.store.nodes.items.len);
    assert(self.prime_depth == 0);
    const ctx = self.ctx;
    var work: std.ArrayList(SumInd) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .term = term, .positive = positive });
    var bit: ?u16 = null;
    var visits: u32 = 0;
    while (work.pop()) |item| {
        visits += 1;
        if (visits > max_work) return error.Bail;
        const t = try ctx.expand(item.term);
        if (try ctx.eval_const(t)) |id| {
            if (ctx.env.pool.tag(id) != .bool_v) return error.Bail;
            if (ctx.env.pool.bool_of(id) != item.positive) return error.Bail;
            continue;
        }
        const n = ctx.expr(t);
        if (n == .op and try sum_push_junct(ctx, &work, t, n.op, item)) continue;
        if (!item.positive or bit != null or n != .fcn_apply) return error.Bail;
        bit = try sum_boolean_bit(self, t);
    }
    return bit orelse error.Bail;
}

/// `f(key)` must be `IF c THEN 1 ELSE 0` / `CASE c -> 0 [] OTHER -> 1` over one state bit.
fn sum_indicator(
    self: *ExtCompiler,
    fn_term: Term,
    body_node: ast.NodeId,
    bound: ast.Bound,
    key: Id,
) Err!?u16 {
    assert(body_node != none);
    assert(key != none);
    const ctx = self.ctx;
    const t = try ctx.expand(try ctx.bind_bound(fn_term.with(body_node), bound, key));
    if (try ctx.eval_const(t)) |id| {
        const p = &ctx.env.pool;
        if (p.tag(id) == .int_v and p.int_of(id) == 0) return null;
        return error.Bail;
    }
    const cond, const positive = switch (ctx.expr(t)) {
        .if_expr => |b| pair: {
            if (sum_literal_int(ctx.store, b.then_br, 1) and
                sum_literal_int(ctx.store, b.else_br, 0)) break :pair .{ b.cond, true };
            if (sum_literal_int(ctx.store, b.then_br, 0) and
                sum_literal_int(ctx.store, b.else_br, 1)) break :pair .{ b.cond, false };
            return error.Bail;
        },
        .case_expr => |c| pair: {
            if (c.arms.len != 1 or c.other == none) return error.Bail;
            const arm = ctx.store.case_arms.items[c.arms.start];
            if (sum_literal_int(ctx.store, arm.body, 0) and
                sum_literal_int(ctx.store, c.other, 1)) break :pair .{ arm.guard, false };
            if (sum_literal_int(ctx.store, arm.body, 1) and
                sum_literal_int(ctx.store, c.other, 0)) break :pair .{ arm.guard, true };
            return error.Bail;
        },
        else => return error.Bail,
    };
    return sum_indicator_bit(self, t.with(cond), positive);
}

/// Lowers `Sum(f, keys)` into one `pop_count` over the indicator bits; false if not a Sum.
pub fn try_sum_pop_count(self: *ExtCompiler, t: Term, last_kind: *ValKind) Err!bool {
    const ctx = self.ctx;
    assert(ctx.expr(t) == .apply);
    if (self.prime_depth != 0 or !sum_definition(ctx, t)) return false;
    const args = ctx.args(ctx.expr(t).apply.args);
    const fn_term = try ctx.expand(t.with(args[0]));
    const fn_expr = ctx.expr(fn_term);
    if (fn_expr != .fcn_def or fn_expr.fcn_def.bounds.len != 1) return error.Bail;
    const f = fn_expr.fcn_def;
    const bound = ctx.store.bounds.items[f.bounds.start];
    if (bound.set_node == none) return error.Bail;
    const keys = (try ctx.eval_const(t.with(args[1]))) orelse return error.Bail;
    const domain = (try ctx.eval_const(fn_term.with(bound.set_node))) orelse return error.Bail;
    const wk = self.word_kind;
    var mask = gpu_ir.word_zero;
    for (try ctx.enumerate_set(keys, 63)) |key| {
        const inside = ctx.env.pool.contains(domain, key) catch |err| return map_eval_err(err);
        if (!inside) return error.Bail;
        const bit = (try sum_indicator(self, fn_term, f.body, bound, key)) orelse continue;
        if (bit >= self.total_bits or gpu_ir.word_test_bit(wk, mask, bit)) return error.Bail;
        mask = gpu_ir.word_set_bit(wk, mask, bit);
    }
    const ones = gpu_ir.word_popcount(wk, mask, mask);
    assert(ones < 64);
    try self.emit(.{ .pop_count = mask });
    last_kind.* = .{ .int = .{ .lo = 0, .hi = @intCast(ones) } };
    return true;
}

// ---- Post-Pass Rule Folding (`GpuAction` -> `GpuBitRule` / `GpuDeltaRule`) ----

const rule_fold_max: usize = 16;

/// Symbolic stack value tracked while walking a straight-line action tape.
const RuleFoldVal = union(enum) {
    constant: u64,
    field: ir.Field,
    delta: struct { field: ir.Field, step: i8 },
    head: u32,
};

fn fast_proven_by_post(
    wk: WordKind,
    fast: gpu_ir.GpuFastPred,
    post_mask: WordVal,
    post_val: WordVal,
    pat_masks: []const WordVal,
    pat_vals: []const WordVal,
) bool {
    assert(gpu_ir.word_eql(wk, gpu_ir.word_and(wk, post_mask, post_val), post_val));
    assert(pat_masks.len == pat_vals.len);
    switch (fast) {
        .constant => |c| return c,
        .reject_patterns => |rg| {
            const masks = pat_masks[rg.start..][0..rg.len];
            const vals = pat_vals[rg.start..][0..rg.len];
            const empty_w = gpu_ir.word_empty(wk);
            for (masks, vals) |pm, pv| {
                if (gpu_ir.word_eql(wk, pm, empty_w)) continue;
                const common = gpu_ir.word_and(wk, post_mask, pm);
                const lhs = gpu_ir.word_and(wk, post_val, common);
                const rhs = gpu_ir.word_and(wk, pv, common);
                if (gpu_ir.word_eql(wk, lhs, rhs)) return false;
            }
            return true;
        },
        .test_ => |t| {
            const m = switch (t) {
                .mask => |m| m,
                else => return false,
            };
            const common = gpu_ir.word_and(wk, post_mask, m.mask);
            if (m.negate) {
                const lhs = gpu_ir.word_and(wk, post_val, common);
                return !gpu_ir.word_eql(wk, lhs, gpu_ir.word_and(wk, m.value, common));
            }
            return gpu_ir.word_eql(wk, common, m.mask) and
                gpu_ir.word_eql(wk, gpu_ir.word_and(wk, post_val, m.mask), m.value);
        },
        else => return false,
    }
}

fn seq_fold_compatible(src: ir.Sequence, dst: ir.Sequence) bool {
    assert(src.len.width <= 64);
    assert(dst.len.width <= 64);
    if (src.first.width != dst.first.width or src.first.max_code != dst.first.max_code) {
        return false;
    }
    if (!std.meta.eql(src.first.int_base, dst.first.int_base)) return false;
    if (src.len.int_base != null or dst.len.int_base != null) return false;
    if (dst.capacity > ir.mask64(dst.len.width) or src.capacity > ir.mask64(src.len.width)) {
        return false;
    }
    return dst.len.max_code >= dst.capacity and src.len.max_code >= src.capacity;
}

const RuleFold = struct {
    comp: *const ExtCompiler,
    assigned: WordVal = gpu_ir.word_zero,
    write_keep: WordVal,
    write_set: WordVal = gpu_ir.word_zero,
    dynamic: WordVal = gpu_ir.word_zero,
    stack: [rule_fold_max]RuleFoldVal = undefined,
    stack_len: u8 = 0,
    updates: [rule_fold_max]gpu_ir.GpuRuleUpdate = undefined,
    update_len: u8 = 0,
    emitted: bool = false,

    fn push(self: *RuleFold, v: RuleFoldVal) bool {
        assert(self.stack_len <= rule_fold_max);
        assert(!self.emitted);
        if (self.stack_len == rule_fold_max) return false;
        self.stack[self.stack_len] = v;
        self.stack_len += 1;
        return true;
    }

    fn pop(self: *RuleFold) ?RuleFoldVal {
        assert(self.stack_len <= rule_fold_max);
        assert(!self.emitted);
        if (self.stack_len == 0) return null;
        self.stack_len -= 1;
        return self.stack[self.stack_len];
    }

    fn overlap(self: *const RuleFold, which: WordVal, m: WordVal) WordVal {
        const wk = self.comp.word_kind;
        assert(self.comp.total_bits < gpu_ir.kind_bits(wk));
        assert(self.stack_len <= rule_fold_max);
        return gpu_ir.word_and(wk, which, m);
    }

    /// Mask lies inside the state and is untouched so far (plain, non-patch write).
    fn can_assign(self: *const RuleFold, m: WordVal) bool {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const inside = gpu_ir.word_eql(wk, self.overlap(self.comp.state_mask, m), m);
        return inside and gpu_ir.word_eql(wk, self.overlap(self.assigned, m), gpu_ir.word_zero);
    }

    /// Mask lies inside the state, is fully assigned, and holds no dynamic update.
    fn can_patch(self: *const RuleFold, m: WordVal) bool {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const inside = gpu_ir.word_eql(wk, self.overlap(self.comp.state_mask, m), m);
        const covered = gpu_ir.word_eql(wk, self.overlap(self.assigned, m), m);
        return inside and covered and
            gpu_ir.word_eql(wk, self.overlap(self.dynamic, m), gpu_ir.word_zero);
    }

    fn record(self: *RuleFold, m: WordVal, keep: bool, set_bits: WordVal) void {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(gpu_ir.word_eql(wk, self.overlap(set_bits, m), set_bits));
        self.assigned = gpu_ir.word_or(wk, self.assigned, m);
        const kept_old = gpu_ir.word_and(wk, self.write_keep, gpu_ir.word_not(wk, m));
        self.write_keep = if (keep) gpu_ir.word_or(wk, kept_old, m) else kept_old;
        const set_old = gpu_ir.word_and(wk, self.write_set, gpu_ir.word_not(wk, m));
        self.write_set = gpu_ir.word_or(wk, set_old, set_bits);
    }

    fn field_ok(self: *const RuleFold, f: ir.Field) bool {
        assert(self.comp.total_bits < gpu_ir.kind_bits(self.comp.word_kind));
        assert(self.stack_len <= rule_fold_max);
        return f.width <= 64 and @as(u32, f.offset) + f.width <= self.comp.total_bits;
    }

    fn step(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.stack_len <= rule_fold_max);
        return switch (op) {
            .push, .read_field, .read_bit, .int_add, .int_sub, .seq_head => self.step_value(op),
            .unchanged, .copy_unchanged, .write_zero_mask => self.step_mask(op),
            .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => self.step_bit(op),
            .assign_field, .patch_field => self.step_field(op),
            .seq_tail, .seq_append => self.step_seq(op),
            .mark_assigned => true,
            .emit_state => self.finish(),
            else => false,
        };
    }

    fn finish(self: *RuleFold) bool {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        if (self.stack_len != 0) return false;
        if (!gpu_ir.word_eql(wk, self.assigned, self.comp.state_mask)) return false;
        self.emitted = true;
        return true;
    }

    fn step_value(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.stack_len <= rule_fold_max);
        switch (op) {
            .push => |c| return self.push(.{ .constant = c }),
            .read_bit => |b| {
                if (b >= self.comp.total_bits) return false;
                return self.push(.{ .field = .{ .offset = b, .width = 1 } });
            },
            .read_field => |rd| {
                if (rd.source != .current or rd.field.width == 0) return false;
                if (!self.field_ok(rd.field)) return false;
                return self.push(.{ .field = rd.field });
            },
            .seq_head => |rd| {
                if (rd.source != .current) return false;
                return self.push(.{ .head = rd.layout });
            },
            .int_add, .int_sub => return self.step_int(op == .int_add),
            else => return false,
        }
    }

    /// `field +/- constant` becomes a symbolic delta; anything else cannot fold.
    fn step_int(self: *RuleFold, add: bool) bool {
        assert(!self.emitted);
        assert(self.stack_len <= rule_fold_max);
        const rhs = self.pop() orelse return false;
        const lhs = self.pop() orelse return false;
        const f: ir.Field, const raw: u64, const field_left: bool = switch (lhs) {
            .field => |lf| switch (rhs) {
                .constant => |c| .{ lf, c, true },
                else => return false,
            },
            .constant => |c| switch (rhs) {
                .field => |rf| .{ rf, c, false },
                else => return false,
            },
            else => return false,
        };
        if (!add and !field_left) return false;
        if (f.int_base == null or f.width == 0) return false;
        const n = ir.as_int(raw) catch return false;
        const signed = if (add) n else std.math.negate(n) catch return false;
        const step_i8 = std.math.cast(i8, signed) orelse return false;
        return self.push(.{ .delta = .{ .field = f, .step = step_i8 } });
    }

    fn step_mask(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const m: WordVal = switch (op) {
            .unchanged => |m| m,
            .copy_unchanged => |c| c.mask,
            .write_zero_mask => |m| m,
            else => return false,
        };
        if (!self.can_assign(m)) return false;
        self.record(m, op != .write_zero_mask, gpu_ir.word_zero);
        return true;
    }

    fn step_bit(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const b: u16 = switch (op) {
            .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| b,
            else => return false,
        };
        if (b >= self.comp.total_bits) return false;
        const m = gpu_ir.word_set_bit(self.comp.word_kind, gpu_ir.word_zero, b);
        const patch = op == .patch_bit_set or op == .patch_bit_clear;
        if (patch) {
            if (!self.can_patch(m)) return false;
        } else if (!self.can_assign(m)) return false;
        const set = op == .or_bit or op == .patch_bit_set;
        self.record(m, false, if (set) m else gpu_ir.word_zero);
        return true;
    }

    fn add_update(self: *RuleFold, m: WordVal, upd: gpu_ir.GpuRuleUpdate) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        if (self.update_len == rule_fold_max) return false;
        self.updates[self.update_len] = upd;
        self.update_len += 1;
        self.record(m, false, gpu_ir.word_zero);
        self.dynamic = gpu_ir.word_or(self.comp.word_kind, self.dynamic, m);
        return true;
    }

    fn step_field(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const f: ir.Field = switch (op) {
            .assign_field, .patch_field => |f| f,
            else => return false,
        };
        if (!self.field_ok(f)) return false;
        const fm = self.comp.field_word_mask(f);
        const ok = if (op == .patch_field) self.can_patch(fm) else self.can_assign(fm);
        if (!ok) return false;
        const v = self.pop() orelse return false;
        const dyn_ok = f.width > 0 and f.max_code <= ir.mask64(f.width);
        switch (v) {
            .constant => |c| {
                const code = f.encode(c) catch return false;
                const bits = gpu_ir.word_set_field(
                    self.comp.word_kind,
                    gpu_ir.word_zero,
                    f.offset,
                    f.width,
                    code,
                );
                self.record(fm, false, bits);
                return true;
            },
            .delta => |d| {
                if (!dyn_ok or !std.meta.eql(d.field, f)) return false;
                const yes: ir.UpdateValue = .{ .delta = .{ .source = d.field, .step = d.step } };
                return self.add_update(fm, .{ .field = .{ .field = f, .yes = yes } });
            },
            .field => |src| {
                if (!dyn_ok or src.width != f.width) return false;
                if (!std.meta.eql(src.int_base, f.int_base)) return false;
                return self.add_update(fm, .{ .field = .{ .field = f, .yes = .{ .copy = src } } });
            },
            .head => return false,
        }
    }

    fn step_seq(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const w: ir.SequenceWrite = switch (op) {
            .seq_tail, .seq_append => |w| w,
            else => return false,
        };
        const seqs = self.comp.tables.sequences.items;
        if (w.from.source != .current or w.patch) return false;
        if (w.to >= seqs.len or w.from.layout >= seqs.len) return false;
        if (!seq_fold_compatible(seqs[w.from.layout], seqs[w.to])) return false;
        const sm = self.comp.seq_layout_mask(w.to);
        if (!self.can_assign(sm)) return false;
        const Operation = @FieldType(ir.SequenceUpdate, "operation");
        const operation: Operation = if (op == .seq_tail) .tail else switch (self.pop() orelse
            return false) {
            .constant => |c| .{ .append_constant = c },
            .head => |layout| blk: {
                if (layout >= seqs.len) return false;
                break :blk .{ .append_head = layout };
            },
            else => return false,
        };
        return self.add_update(sm, .{ .sequence = .{ .write = w, .operation = operation } });
    }
};

/// Post-pass: folds straight-line pure-write actions into flat `GpuBitRule`s and
/// `GpuDeltaRule`s. Any action that is not provably a total, conflict-free write set
/// (per `RuleFold`) is left untouched in `actions`.
pub fn fold_bit_and_delta_rules(self: *ExtCompiler, invs: []const gpu_ir.GpuInvariant) Err!void {
    assert(self.actions.items.len > 0);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    if (invs.len > 64) return;
    var kept: usize = 0;
    for (self.actions.items) |act| {
        if (try fold_action(self, act, invs)) continue;
        self.actions.items[kept] = act;
        kept += 1;
    }
    self.actions.shrinkRetainingCapacity(kept);
}

fn fold_action(
    self: *ExtCompiler,
    act: gpu_ir.GpuAction,
    invs: []const gpu_ir.GpuInvariant,
) Err!bool {
    assert(act.ops.start + act.ops.len <= self.ops.items.len);
    assert(invs.len <= 64);
    if (act.pop_grid != null or act.slow_guard != null) return false;
    if (act.except_layout != null or act.except_inv_mask != 0) return false;
    if (act.entry >= act.ops.len) return false;
    const ops = self.ops.items[act.ops.start..][act.entry..act.ops.len];
    var fold: RuleFold = .{ .comp = self, .write_keep = self.state_mask };
    for (ops, 0..) |op, i| {
        if (op == .emit_state and i + 1 != ops.len) return false;
        if (!fold.step(op)) return false;
    }
    if (!fold.emitted) return false;
    try emit_folded(self, act, &fold, invs);
    return true;
}

fn emit_folded(
    self: *ExtCompiler,
    act: gpu_ir.GpuAction,
    fold: *const RuleFold,
    invs: []const gpu_ir.GpuInvariant,
) Err!void {
    assert(fold.emitted);
    assert(fold.update_len <= rule_fold_max);
    const gpa = self.ctx.gpa;
    var rule: gpu_ir.GpuBitRule = .{
        .guard_mask = if (act.has_guard_mask) act.guard_mask else gpu_ir.word_zero,
        .guard_val = if (act.has_guard_mask) act.guard_val else gpu_ir.word_zero,
        .write_keep = fold.write_keep,
        .write_set = fold.write_set,
        .check_inv_mask = act.inv_mask,
        .action_id = act.action_id,
    };
    if (vars_trusted(self.vars)) {
        rule.check_inv_mask = prune_proven_invs(self, rule, fold.dynamic, invs);
    }
    if (fold.update_len == 0 and act.compact_len == 0) {
        try self.bit_rules.append(gpa, rule);
        return;
    }
    const start: u32 = @intCast(self.rule_updates.items.len);
    try self.rule_updates.appendSlice(gpa, fold.updates[0..fold.update_len]);
    try self.delta_rules.append(gpa, .{
        .rule = rule,
        .compact_start = act.compact_start,
        .compact_len = act.compact_len,
        .update_start = start,
        .update_len = fold.update_len,
    });
}

/// Clears invariant bits proven true by the rule's static post-state bits alone.
fn prune_proven_invs(
    self: *const ExtCompiler,
    rule: gpu_ir.GpuBitRule,
    dynamic: WordVal,
    invs: []const gpu_ir.GpuInvariant,
) u64 {
    assert(invs.len <= 64);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    const wk = self.word_kind;
    const static_bits = gpu_ir.word_and(wk, self.state_mask, gpu_ir.word_not(wk, dynamic));
    const kept = gpu_ir.word_and(wk, rule.write_keep, gpu_ir.word_not(wk, rule.write_set));
    const preserved = gpu_ir.word_and(wk, kept, static_bits);
    const from_guard = gpu_ir.word_and(wk, rule.guard_mask, preserved);
    const written = gpu_ir.word_or(wk, gpu_ir.word_not(wk, rule.write_keep), rule.write_set);
    const from_write = gpu_ir.word_and(wk, written, static_bits);
    const post_mask = gpu_ir.word_or(wk, from_guard, from_write);
    const post_val = gpu_ir.word_or(
        wk,
        gpu_ir.word_and(wk, rule.guard_val, from_guard),
        gpu_ir.word_and(wk, rule.write_set, from_write),
    );
    var mask = rule.check_inv_mask;
    var bits = mask;
    while (bits != 0) {
        const i: usize = @ctz(bits);
        bits &= bits - 1;
        if (i >= invs.len or invs[i].may_error) continue;
        const fast = invs[i].fast orelse continue;
        if (!fast_proven_by_post(
            wk,
            fast,
            post_mask,
            post_val,
            self.pattern_masks.items,
            self.pattern_values.items,
        )) continue;
        mask &= ~(@as(u64, 1) << @intCast(i));
    }
    return mask;
}

const PatCond = struct { term: Term, want: bool, next: ?*const PatCond = null };
const PatState = struct {
    mask: WordVal = gpu_ir.word_zero,
    val: WordVal = gpu_ir.word_zero,
};
const PatPath = struct { pending: ?*const PatCond, pat: PatState = .{} };

pub fn try_fold_reject_patterns(self: *ExtCompiler, root: Term) Err!?gpu_ir.GpuFastPred {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(self.pattern_masks.items.len == self.pattern_values.items.len);
    const start = self.pattern_masks.items.len;
    var ok = false;
    defer if (!ok) {
        self.pattern_masks.shrinkRetainingCapacity(start);
        self.pattern_values.shrinkRetainingCapacity(start);
    };
    var paths: std.ArrayList(PatPath) = .empty;
    defer paths.deinit(self.ctx.gpa);
    const init_c = try pat_push_cond(self, root, false, null);
    try paths.append(self.ctx.gpa, .{ .pending = init_c });
    var steps: u32 = 0;
    while (paths.pop()) |path| {
        steps += 1;
        if (steps > 2048 or self.pattern_masks.items.len - start > 256) return null;
        if (path.pending) |cond| {
            pat_step(self, cond, path.pat, &paths) catch |err| switch (err) {
                error.Bail => return null,
                error.OutOfMemory => return error.OutOfMemory,
            };
        } else {
            try self.pattern_masks.append(self.ctx.gpa, path.pat.mask);
            try self.pattern_values.append(self.ctx.gpa, path.pat.val);
        }
    }
    const count = self.pattern_masks.items.len - start;
    if (count == 0) return .{ .constant = true };
    if (count == 1) {
        return .{ .test_ = .{ .mask = .{
            .mask = self.pattern_masks.items[start],
            .value = self.pattern_values.items[start],
            .negate = true,
        } } };
    }
    ok = true;
    return .{ .reject_patterns = .{ .start = @intCast(start), .len = @intCast(count) } };
}

fn pat_push_cond(
    self: *ExtCompiler,
    t: Term,
    want: bool,
    next: ?*const PatCond,
) Allocator.Error!*const PatCond {
    assert(t.node < self.ctx.store.nodes.items.len);
    assert(t.env < self.ctx.env.cells.items.len);
    const item = try self.ctx.gpa.create(PatCond);
    item.* = .{ .term = t, .want = want, .next = next };
    return item;
}

const max_pat_paths: usize = 4096;

fn pat_push_path(
    self: *ExtCompiler,
    paths: *std.ArrayList(PatPath),
    item: PatPath,
) Err!void {
    assert(paths.items.len <= max_pat_paths);
    assert(self.pattern_masks.items.len == self.pattern_values.items.len);
    if (paths.items.len >= max_pat_paths) return error.Bail;
    try paths.append(self.ctx.gpa, item);
}

fn pat_bind_cartesian(
    self: *ExtCompiler,
    base: Term,
    names: []const ast.StrId,
    elems: []const Id,
    out: *std.ArrayList(Term),
) Err!void {
    assert(names.len > 0);
    assert(out.items.len <= 256);
    var acc: std.ArrayList(Term) = .empty;
    defer acc.deinit(self.ctx.gpa);
    var tmp: std.ArrayList(Term) = .empty;
    defer tmp.deinit(self.ctx.gpa);
    try acc.append(self.ctx.gpa, base);
    for (names) |nm| {
        tmp.clearRetainingCapacity();
        for (acc.items) |item| {
            for (elems) |el| {
                if (out.items.len + tmp.items.len >= 256) return error.Bail;
                const e = try self.ctx.emit_cell(item.env, nm, .val, el, 0);
                try tmp.append(self.ctx.gpa, .{ .node = item.node, .env = e });
            }
        }
        std.mem.swap(std.ArrayList(Term), &acc, &tmp);
    }
    try out.appendSlice(self.ctx.gpa, acc.items);
}

fn pat_bind_bound(
    self: *ExtCompiler,
    cur: *std.ArrayList(Term),
    next_list: *std.ArrayList(Term),
    b: ast.Bound,
) Err!void {
    assert(b.set_node != none);
    assert(cur.items.len <= 256);
    next_list.clearRetainingCapacity();
    const names = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, b.names);
    for (cur.items) |base| {
        const sv = (try self.ctx.eval_const(base.with(b.set_node))) orelse return error.Bail;
        const elems = try self.ctx.enumerate_set(sv, 64);
        if (b.is_tuple) {
            for (elems) |el| {
                if (next_list.items.len >= 256) return error.Bail;
                try next_list.append(self.ctx.gpa, try self.ctx.bind_bound(base, b, el));
            }
        } else {
            try pat_bind_cartesian(self, base, names, elems, next_list);
        }
    }
    std.mem.swap(std.ArrayList(Term), cur, next_list);
}

fn pat_expand_quant(
    self: *ExtCompiler,
    t: Term,
    q: @FieldType(ast.Expr, "quant"),
) Err![]const Term {
    const bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
    assert(bounds.len > 0);
    assert(q.body < self.ctx.store.nodes.items.len);
    var cur: std.ArrayList(Term) = .empty;
    defer cur.deinit(self.ctx.gpa);
    var next_list: std.ArrayList(Term) = .empty;
    defer next_list.deinit(self.ctx.gpa);
    try cur.append(self.ctx.gpa, t.with(q.body));
    for (bounds) |b| {
        if (b.set_node == none) return error.Bail;
        try pat_bind_bound(self, &cur, &next_list, b);
    }
    return try self.ctx.gpa.dupe(Term, cur.items);
}

fn pat_junction(
    self: *ExtCompiler,
    paths: *std.ArrayList(PatPath),
    pat: PatState,
    next: ?*const PatCond,
    terms: []const Term,
    want: bool,
    is_all: bool,
) Err!void {
    assert(terms.len <= 256);
    assert(paths.items.len <= max_pat_paths);
    if (want == is_all) {
        var chain = next;
        var i = terms.len;
        while (i > 0) {
            i -= 1;
            chain = try pat_push_cond(self, terms[i], want, chain);
        }
        return pat_push_path(self, paths, .{ .pending = chain, .pat = pat });
    }
    for (terms) |tm| {
        const c = try pat_push_cond(self, tm, want, next);
        try pat_push_path(self, paths, .{ .pending = c, .pat = pat });
    }
}

fn pat_step(
    self: *ExtCompiler,
    cond: *const PatCond,
    pat: PatState,
    paths: *std.ArrayList(PatPath),
) Err!void {
    assert(cond.term.node < self.ctx.store.nodes.items.len);
    assert(paths.items.len <= max_pat_paths);
    const t = try self.ctx.expand(cond.term);
    const n = self.ctx.expr(t);
    if (n == .quant) {
        const terms = try pat_expand_quant(self, t, n.quant);
        return pat_junction(self, paths, pat, cond.next, terms, cond.want, n.quant.is_forall);
    }
    if (n == .op) {
        const xs = self.ctx.args(n.op.args);
        switch (n.op.kind) {
            .not_op => {
                const c = try pat_push_cond(self, t.with(xs[0]), !cond.want, cond.next);
                return pat_push_path(self, paths, .{ .pending = c, .pat = pat });
            },
            .and_op, .conj_list, .or_op, .disj_list => {
                if (xs.len > 256) return error.Bail;
                const terms = try self.ctx.gpa.alloc(Term, xs.len);
                for (xs, terms) |a, *dst| dst.* = t.with(a);
                const is_all = n.op.kind == .and_op or n.op.kind == .conj_list;
                return pat_junction(self, paths, pat, cond.next, terms, cond.want, is_all);
            },
            .imp => {
                const right = try pat_push_cond(self, t.with(xs[1]), cond.want, cond.next);
                if (cond.want) {
                    try pat_push_path(self, paths, .{ .pending = right, .pat = pat });
                }
                const left_next = if (cond.want) cond.next else right;
                const left = try pat_push_cond(self, t.with(xs[0]), !cond.want, left_next);
                return pat_push_path(self, paths, .{ .pending = left, .pat = pat });
            },
            else => {},
        }
    }
    try pat_leaf_merge(self, t, cond.want, cond.next, pat, paths);
}

fn pat_leaf_merge(
    self: *ExtCompiler,
    t: Term,
    want: bool,
    next: ?*const PatCond,
    pat: PatState,
    paths: *std.ArrayList(PatPath),
) Err!void {
    assert(t.node < self.ctx.store.nodes.items.len);
    assert(paths.items.len <= max_pat_paths);
    const save = self.ops.items.len;
    const save_tape = self.tape_start;
    const save_host = self.host_regions.items.len;
    const save_reason = self.decline_reason;
    defer {
        self.ops.shrinkRetainingCapacity(save);
        self.tape_start = save_tape;
        self.host_regions.shrinkRetainingCapacity(save_host);
        self.decline_reason = save_reason;
    }
    self.begin_tape();
    try self.compile_bool_expr(t);
    const ops = self.ops.items[save..];
    var stack: [16]FoldVal = undefined;
    var sp: u8 = 0;
    for (ops) |op| {
        if (!self.fold_gpu_op(op, &stack, &sp)) return error.Bail;
    }
    if (sp != 1) return error.Bail;
    if (stack[0] == .constant) {
        if (stack[0].constant > 1) return error.Bail;
        if ((stack[0].constant == 1) == want) {
            try pat_push_path(self, paths, .{ .pending = next, .pat = pat });
        }
        return;
    }
    var mt = ExtCompiler.fold_val_to_mask_test(self.word_kind, stack[0]) orelse return error.Bail;
    mt.negate = mt.negate != !want;
    try pat_apply_mask(self, mt, next, pat, paths);
}

fn pat_apply_mask(
    self: *ExtCompiler,
    mt: gpu_ir.GpuMaskTest,
    next: ?*const PatCond,
    pat: PatState,
    paths: *std.ArrayList(PatPath),
) Err!void {
    const wk = self.word_kind;
    assert(gpu_ir.word_eql(wk, gpu_ir.word_and(wk, mt.mask, mt.value), mt.value));
    assert(paths.items.len <= max_pat_paths);
    if (!mt.negate) {
        var gm = pat.mask;
        var gv = pat.val;
        if (ExtCompiler.fold_mask_into_guard(wk, &gm, &gv, mt) == .merged) {
            try pat_push_path(self, paths, .{
                .pending = next,
                .pat = .{ .mask = gm, .val = gv },
            });
        }
        return;
    }
    var prefix = pat;
    const total = gpu_ir.kind_bits(wk);
    var b: u32 = 0;
    while (b < total) : (b += 1) {
        if (!gpu_ir.word_test_bit(wk, mt.mask, b)) continue;
        const bm = gpu_ir.word_set_bit(wk, gpu_ir.word_zero, b);
        const bv = if (gpu_ir.word_test_bit(wk, mt.value, b)) bm else gpu_ir.word_zero;
        const flip_v = gpu_ir.word_and(wk, gpu_ir.word_not(wk, bv), bm);
        var alt_m = prefix.mask;
        var alt_v = prefix.val;
        const alt_mt: gpu_ir.GpuMaskTest = .{ .mask = bm, .value = flip_v };
        if (ExtCompiler.fold_mask_into_guard(wk, &alt_m, &alt_v, alt_mt) == .merged) {
            try pat_push_path(self, paths, .{
                .pending = next,
                .pat = .{ .mask = alt_m, .val = alt_v },
            });
        }
        const cur_mt: gpu_ir.GpuMaskTest = .{ .mask = bm, .value = bv };
        if (ExtCompiler.fold_mask_into_guard(wk, &prefix.mask, &prefix.val, cur_mt) != .merged) {
            break;
        }
    }
}

// ---- Flat Symmetry, VIEW Mask and Permutation Helpers ----

pub const SymPair = struct { src: Id, dst: Id };
pub const SymPerm = []const SymPair;

fn sym_perm_lookup(ctx: ExtCtx, perm: SymPerm, id: Id) Err!?Id {
    assert(id != none);
    assert(perm.len <= max_items);
    for (perm) |pair| {
        if (try ctx.same(pair.src, id)) return pair.dst;
    }
    return null;
}

fn extract_sym_perm(ctx: ExtCtx, fid: Id) Err!SymPerm {
    assert(fid != none);
    const p = &ctx.env.pool;
    if (!p.is_fcn_like(fid)) return error.Bail;
    const n = p.fcn_len(fid);
    if (n > max_items) return error.Bail;
    var srcs: [max_items]Id = undefined;
    var seen: [max_items]bool = @splat(false);
    for (0..n) |k| {
        const src = p.fcn_dom_at(fid, @intCast(k)) catch |err| return map_eval_err(err);
        if (p.tag(src) != .model_v) return error.Bail;
        srcs[k] = src;
    }
    var out: std.ArrayList(SymPair) = .empty;
    for (0..n) |k| {
        const dst = p.fcn_val_at(fid, @intCast(k));
        if (p.tag(dst) != .model_v) return error.Bail;
        const idx = (try ctx.find_val(srcs[0..n], dst)) orelse return error.Bail;
        if (seen[idx]) return error.Bail;
        seen[idx] = true;
        if (idx != k) try out.append(ctx.gpa, .{ .src = srcs[k], .dst = dst });
    }
    assert(out.items.len <= n);
    return out.items;
}

fn compose_sym_perm(ctx: ExtCtx, a: SymPerm, b: SymPerm) Err!SymPerm {
    assert(a.len <= max_items and b.len <= max_items);
    var out: std.ArrayList(SymPair) = .empty;
    for (b) |bp| {
        const img = (try sym_perm_lookup(ctx, a, bp.dst)) orelse bp.dst;
        if (!try ctx.same(bp.src, img)) {
            try out.append(ctx.gpa, .{ .src = bp.src, .dst = img });
        }
    }
    for (a) |ap| {
        if (try sym_perm_lookup(ctx, b, ap.src) != null) continue;
        try out.append(ctx.gpa, ap);
    }
    if (out.items.len > max_items) return error.Bail;
    assert(out.items.len <= a.len + b.len);
    return out.items;
}

fn has_sym_perm(ctx: ExtCtx, list: []const SymPerm, cand: SymPerm) Err!bool {
    assert(cand.len <= max_items);
    assert(list.len <= lower.max_flat_sym_perms);
    for (list) |p| {
        if (p.len != cand.len) continue;
        var match = true;
        for (cand) |cp| {
            const dst = (try sym_perm_lookup(ctx, p, cp.src)) orelse {
                match = false;
                break;
            };
            if (!try ctx.same(dst, cp.dst)) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

pub fn load_sym_perms(
    ctx: ExtCtx,
    sp: eval.Pred,
    diag: *LowerDiag,
    limit: u32,
    reason: []const u8,
) Err![]const SymPerm {
    assert(sp.node < ctx.store.nodes.items.len);
    assert(limit > 0 and limit * 2 <= max_items);
    const set = ctx.env.eval_value(sp, null, null) catch |err| return map_eval_err(err);
    const gens = ctx.enumerate_set(set, limit * 2) catch |err| {
        if (err == error.Bail) diag.reason = reason;
        return err;
    };
    var perms: std.ArrayList(SymPerm) = .empty;
    for (gens) |fid| {
        const perm = try extract_sym_perm(ctx, fid);
        if (perm.len > 0 and !try has_sym_perm(ctx, perms.items, perm)) {
            if (perms.items.len >= limit) {
                diag.reason = reason;
                return error.Bail;
            }
            try perms.append(ctx.gpa, perm);
        }
    }
    const gen_count = perms.items.len;
    var i: usize = 0;
    while (i < perms.items.len) : (i += 1) {
        for (0..gen_count) |j| {
            const comp = try compose_sym_perm(ctx, perms.items[i], perms.items[j]);
            if (comp.len > 0 and !try has_sym_perm(ctx, perms.items, comp)) {
                if (perms.items.len >= limit) {
                    diag.reason = reason;
                    return error.Bail;
                }
                try perms.append(ctx.gpa, comp);
            }
        }
    }
    assert(perms.items.len <= limit);
    return perms.items;
}

fn rebuild_sym_val(p: *value.ValuePool, id: Id, kids: []const Id) Err!Id {
    const e = p.get(id);
    assert(id != none);
    return switch (e.tag) {
        .tuple => blk: {
            assert(kids.len == e.n);
            break :blk p.mk_tuple(kids) catch |err| return map_eval_err(err);
        },
        .set_enum => blk: {
            assert(kids.len == e.n);
            break :blk p.mk_set(kids) catch |err| return map_eval_err(err);
        },
        .record => blk: {
            assert(kids.len == e.n);
            var names: [max_items]ast.StrId = undefined;
            if (e.n > max_items) return error.Bail;
            for (0..e.n) |k| names[k] = p.kid(id, @intCast(k));
            break :blk p.mk_record(names[0..e.n], kids) catch |err| return map_eval_err(err);
        },
        .fcn => blk: {
            assert(kids.len == @as(usize, e.n) * 2);
            break :blk p.mk_fcn_pairs(kids[0..e.n], kids[e.n..]) catch |err|
                return map_eval_err(err);
        },
        else => unreachable,
    };
}

pub fn permute_sym_value(ctx: ExtCtx, perm: SymPerm, root: Id) Err!Id {
    assert(root != none);
    const p = &ctx.env.pool;
    if (try sym_perm_lookup(ctx, perm, root)) |mapped| return mapped;
    switch (p.get(root).tag) {
        .bool_v, .int_v, .str_v, .model_v, .interval => return root,
        else => {},
    }
    const Step = struct { id: Id, build: bool = false };
    var work: std.ArrayList(Step) = .empty;
    defer work.deinit(ctx.gpa);
    var vals: std.ArrayList(Id) = .empty;
    defer vals.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .id = root });
    var steps: u32 = 0;
    while (work.pop()) |step| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        const id = step.id;
        const e = p.get(id);
        if (!step.build) {
            if (try sym_perm_lookup(ctx, perm, id)) |mapped| {
                try vals.append(ctx.gpa, mapped);
                continue;
            }
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .model_v, .interval => try vals.append(ctx.gpa, id),
                .tuple, .set_enum, .record => {
                    try work.append(ctx.gpa, .{ .id = id, .build = true });
                    const off: u32 = if (e.tag == .record) e.n else 0;
                    var k = e.n;
                    while (k > 0) {
                        k -= 1;
                        try work.append(ctx.gpa, .{ .id = p.kid(id, off + k) });
                    }
                },
                .fcn => {
                    try work.append(ctx.gpa, .{ .id = id, .build = true });
                    const total: u32 = e.n * 2;
                    var k = total;
                    while (k > 0) {
                        k -= 1;
                        try work.append(ctx.gpa, .{ .id = p.kid(id, k) });
                    }
                },
                else => return error.Bail,
            }
            continue;
        }
        const cnt: usize = if (e.tag == .fcn) @as(usize, e.n) * 2 else e.n;
        assert(vals.items.len >= cnt);
        const start = vals.items.len - cnt;
        const built = try rebuild_sym_val(p, id, vals.items[start..]);
        vals.shrinkRetainingCapacity(start);
        try vals.append(ctx.gpa, built);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

const FlatSym = struct {
    ctx: ExtCtx,
    pool: *const DomPool,
    tables: *const LayoutTables,
    perms: []const SymPerm,
    wk: WordKind,
    invariant: WordVal,
    ops: std.ArrayList(ir.SymOp) = .empty,
    maps: std.ArrayList(u16) = .empty,

    /// Symmetric items of a scalar domain; empty for booleans and integers.
    fn scalar_items(self: *const FlatSym, dom: DomId) Err![]const Id {
        assert(dom < self.pool.nodes.items.len);
        assert(self.perms.len > 0);
        switch (self.pool.nodes.items[dom].kind) {
            .boolean, .integer => return &.{},
            .enumeration => |xs| return xs,
            .subset => |xs| {
                if (xs.len > 64) return error.Bail;
                return xs;
            },
            else => return error.Bail,
        }
    }

    fn clear_bits(self: *FlatSym, off: u16, width: u16) void {
        assert(@as(u32, off) + width < gpu_ir.kind_bits(self.wk));
        assert(width <= 512);
        var i: u32 = 0;
        while (i < width) : (i += 1) {
            self.invariant = gpu_ir.word_clear_bit(self.wk, self.invariant, off + i);
        }
    }

    /// Per-permutation image index of every item; null when every permutation fixes them.
    fn elem_map(self: *FlatSym, items: []const Id) Err!?u32 {
        assert(self.perms.len > 0);
        assert(items.len <= max_items);
        const gpa = self.ctx.gpa;
        const start: u32 = @intCast(self.maps.items.len);
        var changed = false;
        for (self.perms) |perm| {
            for (items, 0..) |id, i| {
                const img = try permute_sym_value(self.ctx, perm, id);
                const dst = (try self.ctx.find_val(items, img)) orelse return error.Bail;
                if (dst != i) changed = true;
                try self.maps.append(gpa, @intCast(dst));
            }
        }
        if (changed) return start;
        self.maps.shrinkRetainingCapacity(start);
        return null;
    }

    fn scalar_op(self: *FlatSym, dom: DomId, off: u16) Err!void {
        assert(off < 512);
        assert(self.perms.len > 0);
        const items = try self.scalar_items(dom);
        if (items.len == 0) return;
        const map_start = (try self.elem_map(items)) orelse return;
        const field = self.pool.scalar_field(dom, off, null) orelse return error.Bail;
        self.clear_bits(field.offset, field.width);
        const is_enum = self.pool.nodes.items[dom].kind == .enumeration;
        const op: ir.SymOp = if (is_enum) .{ .enum_field = .{
            .field = field,
            .table_start = map_start,
            .domain_len = @intCast(items.len),
        } } else .{ .subset_field = .{
            .field = field,
            .map_start = map_start,
            .len = @intCast(items.len),
        } };
        try self.ops.append(self.ctx.gpa, op);
    }

    fn fcn_op(self: *FlatSym, v: VarLayoutInfo, f: @FieldType(DomKind, "function")) Err!void {
        assert(f.keys.len > 0);
        assert(f.keys.len <= max_items);
        const kmap_opt = try self.elem_map(f.keys);
        const items = try self.scalar_items(f.elem);
        const emap_opt = if (items.len > 0) try self.elem_map(items) else null;
        if (kmap_opt == null and emap_opt == null) return;
        const first = self.pool.scalar_field(f.elem, v.offset, null) orelse return error.Bail;
        if (first.width == 0) return;
        if (first.width != f.elem_bits) return error.Bail;
        const kmap = kmap_opt orelse try self.identity_key_map(f.keys.len);
        self.clear_bits(v.offset, v.width);
        const is_enum = self.pool.nodes.items[f.elem].kind == .enumeration;
        const ekind: ir.SymElemKind = if (emap_opt == null)
            .identity
        else if (is_enum) .enum_val else .subset_val;
        try self.ops.append(self.ctx.gpa, .{ .fcn_permute = .{
            .first = first,
            .count = @intCast(f.keys.len),
            .key_map_start = kmap,
            .elem_kind = ekind,
            .elem_map_start = emap_opt orelse 0,
            .elem_len = if (emap_opt != null) @intCast(items.len) else 0,
        } });
    }

    fn identity_key_map(self: *FlatSym, count: usize) Err!u32 {
        assert(count > 0);
        assert(count <= max_items);
        const start: u32 = @intCast(self.maps.items.len);
        for (0..self.perms.len) |_| {
            for (0..count) |k| try self.maps.append(self.ctx.gpa, @intCast(k));
        }
        return start;
    }

    fn seq_op(self: *FlatSym, v: VarLayoutInfo, s: @FieldType(DomKind, "sequence")) Err!void {
        assert(s.capacity > 0);
        assert(v.offset < 512);
        const items = try self.scalar_items(s.elem);
        if (items.len == 0) return;
        const emap = (try self.elem_map(items)) orelse return;
        const lid = self.tables.find_seq(v.offset) orelse return error.Bail;
        self.clear_bits(v.offset, v.width);
        const is_enum = self.pool.nodes.items[s.elem].kind == .enumeration;
        try self.ops.append(self.ctx.gpa, .{ .seq_remap = .{
            .seq = self.tables.sequences.items[lid],
            .elem_kind = if (is_enum) .enum_val else .subset_val,
            .elem_map_start = emap,
            .elem_len = @intCast(items.len),
        } });
    }

    fn var_op(self: *FlatSym, v: VarLayoutInfo) Err!void {
        assert(v.dom < self.pool.nodes.items.len);
        assert(v.offset < 512);
        switch (self.pool.nodes.items[v.dom].kind) {
            .boolean, .integer => {},
            .enumeration, .subset => try self.scalar_op(v.dom, v.offset),
            .record => |fields| for (fields) |rf| {
                try self.scalar_op(rf.dom, v.offset + rf.rel_off);
            },
            .function => |f| try self.fcn_op(v, f),
            .sequence => |s| try self.seq_op(v, s),
        }
    }
};

pub fn compile_flat_sym(
    ctx: ExtCtx,
    pool: *const DomPool,
    tables: *const LayoutTables,
    vars: []const VarLayoutInfo,
    wk: WordKind,
    state_mask: WordVal,
    perms: []const SymPerm,
) Err!?gpu_ir.GpuSymmetrySpec {
    assert(perms.len > 0 and perms.len <= lower.max_flat_sym_perms);
    assert(ctx.env.view == null);
    var fs: FlatSym = .{
        .ctx = ctx,
        .pool = pool,
        .tables = tables,
        .perms = perms,
        .wk = wk,
        .invariant = state_mask,
    };
    for (vars) |v| try fs.var_op(v);
    if (fs.ops.items.len == 0) return null;
    return .{
        .invariant_mask = fs.invariant,
        .perm_count = @intCast(perms.len),
        .ops = fs.ops.items,
        .maps = fs.maps.items,
    };
}

fn var_bits_mask(wk: WordKind, v: VarLayoutInfo) WordVal {
    assert(@as(u32, v.offset) + v.width < gpu_ir.kind_bits(wk));
    var m = gpu_ir.word_zero;
    var i: u32 = 0;
    while (i < v.width) : (i += 1) m = gpu_ir.word_set_bit(wk, m, v.offset + i);
    assert(gpu_ir.word_popcount(wk, m, m) == v.width);
    return m;
}

/// `VIEW` over one state variable or a tuple of distinct state variables becomes a bit mask.
pub fn compile_view(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    wk: WordKind,
    diag: *LowerDiag,
) Err!?gpu_ir.GpuViewSpec {
    const vp = ctx.env.view orelse return null;
    assert(vars.len == ctx.env.var_count());
    const t = try ctx.expand(.{ .node = vp.node, .env = vp.env });
    const n = ctx.expr(t);
    const items: []const ast.NodeId = if (n == .op and n.op.kind == .tuple)
        ctx.args(n.op.args)
    else
        &.{t.node};
    var mask = gpu_ir.word_zero;
    var seen: u64 = 0;
    for (items) |id| {
        const vi = ctx.variable_of(try ctx.expand(t.with(id))) orelse {
            diag.reason = lower.view_sym_reason;
            return error.Bail;
        };
        const bit = @as(u64, 1) << @intCast(vi);
        if (seen & bit != 0) {
            diag.reason = lower.view_sym_reason;
            return error.Bail;
        }
        seen |= bit;
        mask = gpu_ir.word_or(wk, mask, var_bits_mask(wk, vars[vi]));
    }
    if (items.len == 0) {
        diag.reason = lower.view_sym_reason;
        return error.Bail;
    }
    assert(seen != 0);
    assert(vars.len >= @popCount(seen));
    return .{ .mask = mask };
}

// ---- Retained Static Layout for `btor2.zig` ----

pub fn compact_membership(m: ir.FieldMembership) ?ir.CompactGuard {
    assert(m.field.width <= 64);
    assert(@as(u32, m.field.offset) + m.field.width <= 512);
    if (m.field.width == 0 or m.field.width > 6 or m.field.max_code >= 64) return null;
    const f = m.field;
    const full = ir.mask64(@intCast(f.max_code + 1));
    const allowed = if (m.negate) (~m.codes & full) else (m.codes & full);
    return .{ .kind = .membership, .off_a = f.offset, .width_a = f.width, .imm = allowed };
}

pub fn compact_limit(l: ir.FieldLimit) ?ir.CompactGuard {
    if (l.field.width == 0 or l.field.width > 64) return null;
    assert(l.cutoff <= l.field.max_code);
    assert(@as(u32, l.field.offset) + l.field.width <= 512);
    const kind: ir.GuardKind = if (l.lower) .limit_lt else .limit_ge;
    return .{ .kind = kind, .off_a = l.field.offset, .width_a = l.field.width, .imm = l.cutoff };
}

pub fn compact_relation(r: ir.FieldRelation) ?ir.CompactGuard {
    assert(r.lhs.width <= 64);
    assert(r.rhs.width <= 64);
    if (r.lhs.width == 0 or r.rhs.width == 0) return null;
    if (!std.meta.eql(r.lhs.int_base, r.rhs.int_base)) return null;
    const kind: ir.GuardKind, const swap: bool = switch (r.cmp) {
        .eq => .{ .rel_eq, false },
        .ne => .{ .rel_ne, false },
        .lt => .{ .rel_lt, false },
        .le => .{ .rel_le, false },
        .gt => .{ .rel_lt, true },
        .ge => .{ .rel_le, true },
    };
    const a = if (swap) r.rhs else r.lhs;
    const b = if (swap) r.lhs else r.rhs;
    return .{
        .kind = kind,
        .off_a = a.offset,
        .off_b = b.offset,
        .width_a = a.width,
        .width_b = b.width,
    };
}

/// Transactional save/restore of the evaluator's mutable compile-time state.
pub const CompileScope = struct {
    cell_count: usize,
    scope_count: usize,
    scopes_frozen: u32,
    lazy_count: usize,
    epoch: u32,
    reads_cur: u64,
    reads_nxt: u64,
    step_budget: ?u64,
    enum_cap: u32,
    err_node: ast.NodeId,
    err_text: []const u8,
    assert_failed: bool,
    scratch_ids: usize,
    scratch_entries: []const value.Entry,
    scratch_enums: []const Id,
    scratch_fps: []const value.Fp128,

    pub fn begin(scratch: Allocator, env: *eval.ModelEnv) Allocator.Error!CompileScope {
        assert(env.frozen and env.frames.items.len == 0);
        assert(env.drivers.items.len == 0);
        const pool = &env.pool.arenas[1];
        const saved: CompileScope = .{
            .cell_count = env.cells.items.len,
            .scope_count = env.scopes.items.len,
            .scopes_frozen = env.scopes_frozen,
            .lazy_count = env.lazy_fns.items.len,
            .epoch = env.epoch,
            .reads_cur = env.reads_cur,
            .reads_nxt = env.reads_nxt,
            .step_budget = env.step_budget,
            .enum_cap = env.pool.enum_cap,
            .err_node = env.err_node,
            .err_text = try scratch.dupe(u8, env.pool.err_msg.items),
            .assert_failed = env.ctx.assert_failed,
            .scratch_ids = pool.ids.items.len,
            .scratch_entries = try scratch.dupe(value.Entry, pool.entries.items),
            .scratch_enums = try scratch.dupe(Id, pool.enums.items),
            .scratch_fps = try scratch.dupe(value.Fp128, pool.fps.items),
        };
        // Suppress new permanent definition-cache entries during speculative evaluation.
        env.scopes_frozen = 0;
        env.step_budget = lower.max_const_steps;
        env.pool.enum_cap = max_const_enum;
        return saved;
    }

    pub fn restore(self: CompileScope, env: *eval.ModelEnv) void {
        assert(self.cell_count >= env.cells_frozen);
        assert(self.scope_count >= self.scopes_frozen);
        assert(env.scopes_frozen == 0);
        env.scopes_frozen = self.scopes_frozen;
        env.step_budget = self.step_budget;
        env.pool.enum_cap = self.enum_cap;
        env.scratch_op_memo.clear();
        if (self.cell_count == env.cells_frozen and self.scope_count == env.scopes_frozen and
            self.lazy_count == env.lazy_frozen and self.scratch_entries.len == 0)
        {
            env.reset_scratch();
        } else {
            env.abort();
            env.cells.shrinkRetainingCapacity(self.cell_count);
            env.scopes.shrinkRetainingCapacity(self.scope_count);
            env.lazy_fns.shrinkRetainingCapacity(self.lazy_count);
            env.lazy_index.clear();
            env.memo.clear();
            env.goals.clearRetainingCapacity();
            env.scope_tmp.clear();
            for (env.cells.items[env.cells_frozen..]) |*cell| cell.cache = none;
            self.restore_values(&env.pool);
        }
        env.epoch = self.epoch;
        env.reads_cur = self.reads_cur;
        env.reads_nxt = self.reads_nxt;
        env.err_node = self.err_node;
        env.ctx.assert_failed = self.assert_failed;
        env.pool.err_msg.items.len = self.err_text.len;
        @memcpy(env.pool.err_msg.items, self.err_text);
    }

    fn restore_values(self: CompileScope, values: *value.ValuePool) void {
        const pool = &values.arenas[1];
        assert(self.scratch_entries.len == self.scratch_fps.len);
        assert(self.scratch_entries.len == self.scratch_enums.len);
        pool.ids.shrinkRetainingCapacity(self.scratch_ids);
        pool.entries.shrinkRetainingCapacity(self.scratch_entries.len);
        pool.enums.shrinkRetainingCapacity(self.scratch_enums.len);
        pool.fps.shrinkRetainingCapacity(self.scratch_fps.len);
        @memcpy(pool.entries.items, self.scratch_entries);
        @memcpy(pool.enums.items, self.scratch_enums);
        @memcpy(pool.fps.items, self.scratch_fps);
    }
};

pub const BtorScalar = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
};

pub const BtorRecField = struct {
    name: ast.StrId,
    scalar: BtorScalar,
};

pub const BtorVarDom = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
    function: struct { keys: []const Id, elem: BtorScalar },
    record: []const BtorRecField,
    sequence: struct { elem: BtorScalar, capacity: u16 },
};

/// Read-only finite-domain layout with a self-contained decoding value pool.
pub const RetainedBtorLayout = struct {
    vars: []const BtorVarDom,
    decode_pool: *value.ValuePool,
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *RetainedBtorLayout, gpa: Allocator) void {
        assert(self.vars.len > 0);
        assert(self.vars.len <= 64);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

fn btor_translate_name(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    name: ast.StrId,
) Err!ast.StrId {
    assert(name < src.strings.count());
    assert(src != dst);
    const text = src.strings.get(name);
    if (dst.strings.lookup(text)) |id| return id;
    if (dst.strings.read_only) return error.Bail;
    return dst.strings.intern(dst.gpa, text) catch return error.OutOfMemory;
}

fn btor_copy_leaf(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: Id,
    entry: value.Entry,
) Err!?Id {
    assert(src != dst);
    assert(id != none);
    return switch (entry.tag) {
        .bool_v => dst.mk_bool(entry.i != 0),
        .int_v => dst.mk_int(entry.i) catch |err| return map_eval_err(err),
        .str_v => dst.mk_str(try btor_translate_name(src, dst, entry.a)) catch |err|
            return map_eval_err(err),
        .model_v => dst.mk_model(try btor_translate_name(src, dst, entry.a)) catch |err|
            return map_eval_err(err),
        .interval => dst.mk_interval(entry.i, src.interval_hi(id)) catch |err|
            return map_eval_err(err),
        else => null,
    };
}

fn btor_build_value(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: Id,
    e: value.Entry,
    kids: []const Id,
) Err!Id {
    assert(src.tag(id) == e.tag);
    assert(kids.len == e.n or kids.len == 2 * e.n);
    switch (e.tag) {
        .tuple => return dst.mk_tuple(kids) catch |err| return map_eval_err(err),
        .set_enum => return dst.mk_set(kids) catch |err| return map_eval_err(err),
        .fcn => return dst.mk_fcn_pairs(kids[0..e.n], kids[e.n..]) catch |err|
            return map_eval_err(err),
        .record => {
            if (e.n > max_items) return error.Bail;
            var names: [max_items]ast.StrId = undefined;
            for (names[0..e.n], 0..) |*name, i| {
                name.* = try btor_translate_name(src, dst, src.kid(id, @intCast(i)));
            }
            return dst.mk_record(names[0..e.n], kids) catch |err| return map_eval_err(err);
        },
        else => return error.Bail,
    }
}

/// Iteratively imports `root` (and every nested value) from `src` into `dst`.
fn btor_copy_value(src: *const value.ValuePool, dst: *value.ValuePool, root: Id) Err!Id {
    assert(src != dst);
    if (try btor_copy_leaf(src, dst, root, src.get(root))) |leaf| return leaf;
    const Copy = struct { id: Id, build: bool = false };
    const gpa = dst.gpa;
    var work: std.ArrayList(Copy) = .empty;
    defer work.deinit(gpa);
    var vals: std.ArrayList(Id) = .empty;
    defer vals.deinit(gpa);
    try work.append(gpa, .{ .id = root });
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        const e = src.get(task.id);
        if (try btor_copy_leaf(src, dst, task.id, e)) |leaf| {
            try vals.append(gpa, leaf);
            continue;
        }
        if (e.tag != .tuple and e.tag != .record and e.tag != .set_enum and e.tag != .fcn) {
            return error.Bail;
        }
        const count: u32 = if (e.tag == .fcn) e.n * 2 else e.n;
        if (count > max_work or vals.items.len > max_work) return error.Bail;
        if (!task.build) {
            try work.append(gpa, .{ .id = task.id, .build = true });
            const first: u32 = if (e.tag == .record) e.n else 0;
            var k = count + first;
            while (k > first) {
                k -= 1;
                try work.append(gpa, .{ .id = src.kid(task.id, k) });
            }
            continue;
        }
        const base = vals.items.len - count;
        const built = try btor_build_value(src, dst, task.id, e, vals.items[base..]);
        vals.shrinkRetainingCapacity(base);
        try vals.append(gpa, built);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

fn btor_copy_ids(
    a: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    ids: []const Id,
) Err![]const Id {
    assert(ids.len <= max_items);
    assert(src != dst);
    const out = try a.alloc(Id, ids.len);
    for (out, ids) |*o, id| o.* = try btor_copy_value(src, dst, id);
    return out;
}

fn btor_copy_scalar(
    a: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    sc: BtorScalar,
) Err!BtorScalar {
    assert(src != dst);
    assert(sc != .enumeration or sc.enumeration.len > 0);
    return switch (sc) {
        .boolean, .integer => sc,
        .enumeration => |xs| .{ .enumeration = try btor_copy_ids(a, src, dst, xs) },
        .subset => |xs| .{ .subset = try btor_copy_ids(a, src, dst, xs) },
    };
}

fn btor_scalar_of(pool: *const DomPool, dom: DomId) Err!BtorScalar {
    assert(dom < pool.nodes.items.len);
    assert(pool.nodes.items.len < max_work);
    return switch (pool.nodes.items[dom].kind) {
        .boolean => .boolean,
        .integer => |r| .{ .integer = r },
        .enumeration => |xs| if (xs.len > 0) .{ .enumeration = xs } else error.Bail,
        .subset => |xs| if (xs.len <= 64) .{ .subset = xs } else error.Bail,
        else => error.Bail,
    };
}

fn btor_var_of_scalar(sc: BtorScalar) BtorVarDom {
    assert(sc != .subset or sc.subset.len <= 64);
    assert(sc != .enumeration or sc.enumeration.len > 0);
    return switch (sc) {
        .boolean => .boolean,
        .integer => |r| .{ .integer = r },
        .enumeration => |xs| .{ .enumeration = xs },
        .subset => |xs| .{ .subset = xs },
    };
}

const BtorCopy = struct {
    a: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    pool: *const DomPool,

    fn scalar(self: BtorCopy, dom: DomId) Err!BtorScalar {
        assert(self.src != self.dst);
        assert(dom < self.pool.nodes.items.len);
        return btor_copy_scalar(self.a, self.src, self.dst, try btor_scalar_of(self.pool, dom));
    }

    fn var_dom(self: BtorCopy, dom: DomId) Err!BtorVarDom {
        assert(self.src != self.dst);
        assert(dom < self.pool.nodes.items.len);
        switch (self.pool.nodes.items[dom].kind) {
            .function => |f| return .{ .function = .{
                .keys = try btor_copy_ids(self.a, self.src, self.dst, f.keys),
                .elem = try self.scalar(f.elem),
            } },
            .sequence => |s| {
                if (s.capacity == 0) return error.Bail;
                const elem = try self.scalar(s.elem);
                return .{ .sequence = .{ .elem = elem, .capacity = s.capacity } };
            },
            .record => |fields| {
                const out = try self.a.alloc(BtorRecField, fields.len);
                for (fields, out) |rf, *o| o.* = .{
                    .name = try btor_translate_name(self.src, self.dst, rf.name),
                    .scalar = try self.scalar(rf.dom),
                };
                return .{ .record = out };
            },
            else => return btor_var_of_scalar(try self.scalar(dom)),
        }
    }
};

fn retain_btor_layout(
    gpa: Allocator,
    original: *const eval.ModelEnv,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
) Err!RetainedBtorLayout {
    assert(vars.len == original.var_count());
    assert(vars.len > 0 and vars.len <= 64);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const strings = try a.create(intern.StringPool);
    try intern.StringPool.init_in_place(strings, a);
    const decode = try a.create(value.ValuePool);
    value.ValuePool.init_in_place(decode, a, strings) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.Bail,
    };
    const copier: BtorCopy = .{ .a = a, .src = &original.pool, .dst = decode, .pool = pool };
    const out = try a.alloc(BtorVarDom, vars.len);
    for (vars, out) |v, *o| o.* = try copier.var_dom(v.dom);
    strings.freeze();
    return .{ .vars = out, .decode_pool = decode, .arena = arena };
}

/// Static-only domain discovery: invariants, constraints, unconfigured `TypeOK`, extras.
fn discover_static_domains(ctx: ExtCtx, pool: *DomPool, vars: []VarLayoutInfo) Err!void {
    const env = ctx.env;
    assert(vars.len == env.var_count());
    for (env.invariants.items) |inv| {
        try scan_domains(ctx, pool, vars, .{ .node = inv.node, .env = inv.env }, true);
    }
    for (env.constraints.items) |c| {
        try scan_domains(ctx, pool, vars, .{ .node = c.node, .env = c.env }, false);
    }
    if (lower.has_missing_dom(vars)) try lower.scan_unconfigured_type_ok(ctx, pool, vars);
    var extra: dom_infer.ExtraBounds = .{};
    try dom_infer.scan_extra_constraints(ctx, pool, vars, &extra);
    for (vars) |v| {
        if (v.dom == none) return error.Bail;
        if (v.seq_cap > 0) try pool.apply_seq_cap(v.dom, v.seq_cap);
        if (pool.has_uncapped_seq(v.dom)) return error.Bail;
    }
    assert(vars[0].dom < pool.nodes.items.len);
}

/// Transactionally infers a static finite-domain layout for BTOR2 export without mutating
/// `original`. Returns `error.Bail` when any variable stays unbounded or is not representable.
pub fn infer_btor_layout(gpa: Allocator, original: *eval.ModelEnv) Err!RetainedBtorLayout {
    assert(original.frozen);
    assert(original.root_module < original.store.modules.items.len);
    const nvars = original.var_count();
    if (nvars == 0 or nvars > 64) return error.Bail;
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    const scope = try CompileScope.begin(scratch, original);
    defer scope.restore(original);
    const ctx: ExtCtx = .{ .gpa = scratch, .env = original, .store = original.store };
    var pool: DomPool = .{ .gpa = scratch };
    const vars = try scratch.alloc(VarLayoutInfo, nvars);
    @memset(vars, .{});
    try discover_static_domains(ctx, &pool, vars);
    assert(pool.nodes.items.len > 0);
    return retain_btor_layout(gpa, original, &pool, vars);
}

test "gpu_lower: constant and delta write sets fold into flat bit and delta rules" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE FoldRules ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x = 0 /\ x' = 1 /\ UNCHANGED y)
        \\  \/ (x = 1 /\ y < 3 /\ x' = 0 /\ y' = y + 1)
        \\TypeOK == x \in 0..1 /\ y \in 0..3
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(@as(usize, 2), prog.action_count());
    try testing.expect(prog.bit_rules.len + prog.delta_rules.len > 0);
    for (prog.delta_rules) |dr| {
        try testing.expect(dr.update_start + dr.update_len <= prog.rule_updates.len);
    }
}

test "gpu_lower: unconfigured TypeOK bounds domains but never trusts them" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE UnconfiguredTypeOK ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x < 3 /\ x' = x + 1 /\ UNCHANGED y
        \\TypeOK == x \in 0..3 /\ y \in 0..1
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\n");
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(!prog.trusted_domains);
    try testing.expectEqual(@as(usize, 0), prog.invariants.len);
}

test "gpu_lower: VIEW over a state variable lowers to a bit mask" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE ViewMask ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x' = (x + 1) % 3 /\ y' = (y + x) % 2
        \\TypeOK == x \in 0..2 /\ y \in 0..1
        \\V == x
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\nVIEW V\n");
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const view = prog.view orelse return error.TestUnexpectedResult;
    const mask = switch (view) {
        .mask => |m| m,
        .parts => return error.TestUnexpectedResult,
    };
    const wk = prog.word_kind;
    const x_var = prog.vars[0];
    try testing.expect(x_var.width > 0);
    try testing.expectEqual(@as(u32, x_var.width), gpu_ir.word_popcount(wk, mask, mask));
    try testing.expect(gpu_ir.word_test_bit(wk, mask, x_var.offset));
}
