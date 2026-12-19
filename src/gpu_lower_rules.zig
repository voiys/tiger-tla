//! Stage 3A rule subsystems of the general GPU lowerer, split out of `gpu_lower.zig`:
//! post-pass `GpuBitRule`/`GpuDeltaRule` folding, reject-pattern invariant folding, recursive
//! `Sum` lowering, flat `SYMMETRY`/`VIEW` lowering, and the retained BTOR2 static layout.
//! Imports `gpu_lower.zig` for the shared compiler types (circular imports are fine in Zig).

const std = @import("std");
const ast = @import("ast.zig");
const value = @import("value.zig");
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const lower = @import("gpu_lower.zig");
const fold = @import("gpu_lower_rules_fold.zig");
const pat = @import("gpu_lower_rules_pat.zig");
const sym = @import("gpu_lower_rules_sym.zig");
const btor = @import("gpu_lower_rules_btor.zig");

const assert = std.debug.assert;
const Id = value.ValueId;
const none = ast.invalid_id;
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
    const scope_id = ctx.env.cells.items[t.env].scope;
    const did = ctx.env.lookup_unoverridden_def(scope_id, call.op_name) orelse return false;
    assert(did < ctx.store.defs.items.len);
    const def = ctx.store.defs.items[did];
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
