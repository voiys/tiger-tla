//! Stage 3A rule subsystems of the general GPU lowerer, split out of `gpu_lower.zig`:
//! post-pass `GpuBitRule`/`GpuDeltaRule` folding, reject-pattern invariant folding, recursive
//! `Sum` lowering, flat `SYMMETRY`/`VIEW` lowering, and the retained BTOR2 static layout.
//! Imports `gpu_lower.zig` for the shared compiler types (circular imports are fine in Zig).

const core_ir = @import("core_ir.zig");
const fold = @import("gpu_lower_rules_fold.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const btor = @import("gpu_lower_rules_btor.zig");
const pat = @import("gpu_lower_rules_pat.zig");
const std = @import("std");
const sym = @import("gpu_lower_rules_sym.zig");
const value = @import("value.zig");

const assert = std.debug.assert;
const Id = value.ValueId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const none = intern.invalid_id;
const LowerDiag = gpu_ir.LowerDiag;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const ExtCompiler = lower.ExtCompiler;
const ValKind = lower.ValKind;
const max_work = lower.max_work;
const map_eval_err = lower.map_eval_err;
const try_lower_extended = lower.try_lower_extended;

pub const vars_trusted = fold.vars_trusted;
pub const fold_bit_and_delta_rules = fold.fold_bit_and_delta_rules;
pub const try_fold_reject_patterns = pat.try_fold_reject_patterns;
pub const SymPair = sym.SymPair;
pub const SymPerm = sym.SymPerm;
pub const load_sym_perms = sym.load_sym_perms;
pub const permute_sym_value = sym.permute_sym_value;
pub const compile_flat_sym = sym.compile_flat_sym;
pub const compile_view = sym.compile_view;
pub const CompileScope = btor.CompileScope;
pub const BtorScalar = btor.BtorScalar;
pub const BtorRecField = btor.BtorRecField;
pub const BtorVarDom = btor.BtorVarDom;
pub const RetainedBtorLayout = btor.RetainedBtorLayout;
pub const infer_btor_layout = btor.infer_btor_layout;

// ---- Recursive `Sum(f, S)` Set-Sum Lowering ----

fn sum_literal_int(ctx: ExtCtx, node: ExprId, n: i64) bool {
    assert(node < ctx.node_count());
    assert(n >= 0);
    const e = ctx.expr_id(node);
    return e == .int_lit and e.int_lit == n;
}

fn sum_plain_ref(ctx: ExtCtx, node: ExprId, sym_id: SymId) bool {
    assert(node < ctx.node_count());
    assert(sym_id != none);
    const e = ctx.expr_id(node);
    return e == .local_ref and e.local_ref == sym_id;
}

fn sum_match_op(ctx: ExtCtx, node: ExprId, kind: core_ir.CoreOp, len: usize) ?[]const ExprId {
    assert(node < ctx.node_count());
    const n = ctx.expr_id(node);
    if (n != .op or n.op.kind != kind or n.op.args.len != len) return null;
    assert(n.op.args.len == len);
    return n.op.args;
}

fn sum_choose(ctx: ExtCtx, node: ExprId, set_sym: SymId) bool {
    assert(set_sym < ctx.model.ir.syms.len);
    const term = ctx.expr_id(node);
    if (term != .choose) return false;
    const c = term.choose;
    if (c.bound.set_node == none) return false;
    const predicate = ctx.expr_id(c.body);
    assert(c.bound.set_node < ctx.node_count());
    return predicate == .bool_lit and predicate.bool_lit and
        sum_plain_ref(ctx, c.bound.set_node, set_sym);
}

fn is_recursive_sum(ctx: ExtCtx, def: core_ir.CoreDef) bool {
    assert(ctx.model.defs.len > 0);
    assert(def.sym != none);
    if (!def.is_recursive or def.params.len != 2) return false;
    const ps = ctx.def_params(def);
    if (ctx.sym_info(ps[0]).arity != 0 or ctx.sym_info(ps[1]).arity != 0) return false;
    if (ps[0] == ps[1] or ps[0] == def.sym or ps[1] == def.sym) return false;
    const body = ctx.expr_id(def.body);
    if (body != .if_expr or !sum_literal_int(ctx, body.if_expr.then_br, 0)) return false;
    const cond = sum_match_op(ctx, body.if_expr.cond, .eq, 2) orelse return false;
    if (!sum_plain_ref(ctx, cond[0], ps[1])) return false;
    if (sum_match_op(ctx, cond[1], .set_enum, 0) == null) return false;
    const let_ = ctx.expr_id(body.if_expr.else_br);
    if (let_ != .let_bind) return false;
    const l = let_.let_bind;
    if (l.sym == def.sym or l.sym == ps[0] or l.sym == ps[1]) return false;
    if (!sum_choose(ctx, l.val, ps[1])) return false;
    const plus = sum_match_op(ctx, l.body, .add, 2) orelse return false;
    const lookup = ctx.expr_id(plus[0]);
    if (lookup != .fcn_apply or lookup.fcn_apply.args.len != 1) return false;
    if (!sum_plain_ref(ctx, lookup.fcn_apply.fcn, ps[0])) return false;
    if (!sum_plain_ref(ctx, lookup.fcn_apply.args[0], l.sym)) return false;
    return sum_recursive_step(ctx, plus[1], def.sym, ps, l.sym);
}

fn sum_recursive_step(
    ctx: ExtCtx,
    node: ExprId,
    def_sym: SymId,
    ps: []const SymId,
    local_sym: SymId,
) bool {
    assert(ps.len == 2);
    assert(node < ctx.node_count());
    const step = ctx.expr_id(node);
    if (step != .op_call or step.op_call.sym != def_sym or step.op_call.args.len != 2) return false;
    if (!sum_plain_ref(ctx, step.op_call.args[0], ps[0])) return false;
    const diff = sum_match_op(ctx, step.op_call.args[1], .set_diff, 2) orelse return false;
    const one = sum_match_op(ctx, diff[1], .set_enum, 1) orelse return false;
    return sum_plain_ref(ctx, diff[0], ps[1]) and sum_plain_ref(ctx, one[0], local_sym);
}

fn sum_definition(ctx: ExtCtx, t: Term) bool {
    const call = ctx.expr(t).op_call;
    assert(t.env < ctx.cell_count());
    if (call.args.len != 2) return false;
    if (ctx.lookup_local(t, call.sym) != null) return false;
    const def = ctx.def_of_sym(call.sym) orelse return false;
    return is_recursive_sum(ctx, def);
}

const SumInd = struct { term: Term, positive: bool };

fn sum_push_junct(
    ctx: ExtCtx,
    work: *std.ArrayList(SumInd),
    t: Term,
    kind: core_ir.CoreOp,
    xs: []const ExprId,
    item: SumInd,
) Err!bool {
    assert(t.env < ctx.cell_count());
    assert(work.items.len <= max_work);
    if (kind == .not_op and xs.len == 1) {
        try work.append(ctx.gpa, .{ .term = t.with(xs[0]), .positive = !item.positive });
        return true;
    }
    const all = kind == .and_;
    const any = kind == .or_;
    if (!((item.positive and all) or (!item.positive and any))) return false;
    for (xs) |id| try work.append(ctx.gpa, .{ .term = t.with(id), .positive = item.positive });
    return true;
}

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
    assert(term.node < self.ctx.node_count());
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
            if (ctx.pool.tag(id) != .bool_v) return error.Bail;
            if (ctx.pool.bool_of(id) != item.positive) return error.Bail;
            continue;
        }
        const n = ctx.expr(t);
        if (n == .op and try sum_push_junct(ctx, &work, t, n.op.kind, n.op.args, item)) continue;
        if (!item.positive or bit != null or n != .fcn_apply) return error.Bail;
        bit = try sum_boolean_bit(self, t);
    }
    return bit orelse error.Bail;
}

fn sum_indicator(
    self: *ExtCompiler,
    fn_term: Term,
    body_node: ExprId,
    bound: lower_types.CoreBound,
    key: Id,
) Err!?u16 {
    assert(body_node != none);
    assert(key != none);
    const ctx = self.ctx;
    var t = try ctx.expand(try ctx.bind_bound(fn_term.with(body_node), bound, key));
    for (0..16) |_| {
        if (try ctx.eval_const(t)) |id| {
            if (ctx.pool.tag(id) == .int_v and ctx.pool.int_of(id) == 0) return null;
            return error.Bail;
        }
        switch (ctx.expr(t)) {
            .let_bind => |lb| {
                const le = try ctx.emit_cell(t.env, lb.sym, .thunk, lb.val, t.env);
                t = try ctx.expand(.{ .node = lb.body, .env = le });
                continue;
            },
            .if_expr => |b| {
                if (try ctx.eval_const(t.with(b.cond))) |cid| {
                    if (ctx.pool.tag(cid) != .bool_v) return error.Bail;
                    const nxt = if (ctx.pool.bool_of(cid)) b.then_br else b.else_br;
                    t = try ctx.expand(t.with(nxt));
                    continue;
                }
                const cond, const positive = if (sum_literal_int(ctx, b.then_br, 1) and
                    sum_literal_int(ctx, b.else_br, 0))
                    .{ b.cond, true }
                else if (sum_literal_int(ctx, b.then_br, 0) and
                    sum_literal_int(ctx, b.else_br, 1))
                    .{ b.cond, false }
                else
                    return error.Bail;
                return sum_indicator_bit(self, t.with(cond), positive);
            },
            else => return error.Bail,
        }
    }
    return error.Bail;
}

pub fn try_sum_pop_count(self: *ExtCompiler, t: Term, last_kind: *ValKind) Err!bool {
    const ctx = self.ctx;
    assert(ctx.expr(t) == .op_call);
    if (self.prime_depth != 0 or !sum_definition(ctx, t)) return false;
    const args = ctx.expr(t).op_call.args;
    const fn_term = try ctx.expand(t.with(args[0]));
    const fn_expr = ctx.expr(fn_term);
    if (fn_expr != .fcn_def) return error.Bail;
    const f = fn_expr.fcn_def;
    if (f.set_expr == none) return error.Bail;
    const bound: lower_types.CoreBound = .{ .sym = f.sym, .set_node = f.set_expr };
    const keys = (try ctx.eval_const(t.with(args[1]))) orelse return error.Bail;
    const domain = (try ctx.eval_const(fn_term.with(f.set_expr))) orelse return error.Bail;
    const wk = self.word_kind;
    var mask = gpu_ir.word_zero;
    for (try ctx.enumerate_set(keys, 63)) |key| {
        const inside = ctx.pool.contains(domain, key) catch |err| return map_eval_err(err);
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
