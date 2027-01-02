//! CoreIR lowering for sequence-permutation membership (`lhs \in PermsOf(s)` / `\notin`).
//! Matches `{ s ** f : f \in Automorphisms(DOMAIN s) }` (or `Permutations(DOMAIN s)`) through
//! transparent pure definitions and lowers to O(n log n) multiset equality with exact fallback.
//! Zero imports of `ast.zig` or `eval.zig`. Zero runtime recursion.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");

const Compiler = ir_comp.Compiler;
const CoreIr = core_ir.CoreIr;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;

const max_subs: usize = 32;
const empty_env: u8 = 0xFF;

/// Flag bits on `.choose_init` dispatching to `exec_seq_perm_in` via `exec_choose_extrema`.
/// Bit 6 (0x40) marks a non-loop stack-misc op; bit 5 (0x20) selects sequence-permutation check;
/// bit 0 (0x01) negates the result for `\notin`. Bit 7 (`domain_loop_flag`) stays clear.
pub const perm_in_flag: u8 = 0x60;

const SubNode = struct {
    sym: SymId,
    expr: ExprId,
    expr_env: u8,
    expr_bl: u16,
    next: u8,
};

const SubStore = struct {
    nodes: [max_subs]SubNode = undefined,
    len: u8 = 0,

    fn lookup(
        self: *const SubStore,
        env0: u8,
        sym: SymId,
    ) ?struct { expr: ExprId, env: u8, bl: u16 } {
        assert(self.len <= max_subs);
        assert(sym != invalid);
        var cur = env0;
        var hops: u8 = 0;
        while (cur != empty_env and hops < max_subs) : (hops += 1) {
            assert(cur < self.len);
            const nd = self.nodes[cur];
            if (nd.sym == sym) return .{ .expr = nd.expr, .env = nd.expr_env, .bl = nd.expr_bl };
            cur = nd.next;
        }
        return null;
    }

    fn push(self: *SubStore, sym: SymId, expr: ExprId, expr_env: u8, expr_bl: u16, next: u8) ?u8 {
        assert(sym != invalid);
        assert(expr != invalid);
        if (self.len >= max_subs) return null;
        const id = self.len;
        self.nodes[id] = .{
            .sym = sym,
            .expr = expr,
            .expr_env = expr_env,
            .expr_bl = expr_bl,
            .next = next,
        };
        self.len += 1;
        return id;
    }
};

const Ref = struct { expr: ExprId, env: u8, bl: u16 };

fn unwrap_one(self: *const Compiler, subs: *SubStore, r: Ref) ?Ref {
    const ci = self.ir();
    assert(r.expr < ci.tags.len);
    assert(subs.len <= max_subs);
    if (ci.meta[r.expr].flags.impure) return null;
    switch (ci.tags[r.expr]) {
        .local_ref => {
            const sym = ci.a[r.expr];
            if (subs.lookup(r.env, sym)) |hit| {
                return .{ .expr = hit.expr, .env = hit.env, .bl = hit.bl };
            }
            if (r.env == empty_env and !ci.syms[sym].nxt_phase_lost) {
                const lb = self.lookup_bind(sym, r.bl) orelse return null;
                if (lb.kind == .thunk) {
                    return .{ .expr = lb.expr, .env = empty_env, .bl = lb.bind_base };
                }
            }
            return null;
        },
        .let_bind => {
            const sym = ci.a[r.expr];
            if (ci.syms[sym].is_rec) return null;
            const nenv = subs.push(sym, ci.b[r.expr], r.env, r.bl, r.env) orelse return null;
            return .{ .expr = ci.c[r.expr], .env = nenv, .bl = r.bl };
        },
        .op_call => {
            const sinfo = ci.syms[ci.a[r.expr]];
            if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid or
                sinfo.def_idx >= self.model.defs.len) return null;
            const def = self.def_of(sinfo.def_idx);
            if (def.is_recursive or def.impure or def.body == invalid) return null;
            const params = self.def_params(sinfo.def_idx);
            const args = ci.ids_slice(ci.b[r.expr], ci.c[r.expr]);
            if (params.len != args.len) return null;
            var cenv: u8 = if (sinfo.kind == .user_def) empty_env else r.env;
            const cbl: u16 = if (sinfo.kind == .user_def) 0 else r.bl;
            for (params, args) |psym, arg| {
                cenv = subs.push(psym, arg, r.env, r.bl, cenv) orelse return null;
            }
            return .{ .expr = def.body, .env = cenv, .bl = cbl };
        },
        else => return null,
    }
}

fn resolve_node(self: *const Compiler, subs: *SubStore, r0: Ref) ?Ref {
    const ci = self.ir();
    assert(r0.expr < ci.tags.len);
    assert(subs.len <= max_subs);
    var cur = r0;
    var hops: u32 = 0;
    while (hops < 24) : (hops += 1) {
        if (ci.meta[cur.expr].flags.impure) return null;
        cur = unwrap_one(self, subs, cur) orelse return cur;
    }
    return null;
}

/// Follows transparent substitutions back to an expression valid in the caller's environment
/// (`env == empty_env`), without unfolding a pure caller expression itself.
fn resolve_caller_ref(self: *const Compiler, subs: *SubStore, r0: Ref) ?Ref {
    const ci = self.ir();
    assert(r0.expr < ci.tags.len);
    assert(subs.len <= max_subs);
    var cur = r0;
    var hops: u32 = 0;
    while (hops < 24) : (hops += 1) {
        if (ci.meta[cur.expr].flags.impure) return null;
        if (cur.env == empty_env) return cur;
        cur = unwrap_one(self, subs, cur) orelse return null;
    }
    return null;
}

fn resolves_to_sym(self: *const Compiler, subs: *SubStore, r0: Ref, want: SymId) bool {
    const ci = self.ir();
    assert(r0.expr < ci.tags.len);
    assert(want != invalid);
    var cur = r0;
    var hops: u32 = 0;
    while (hops < 24) : (hops += 1) {
        if (ci.meta[cur.expr].flags.impure) return false;
        if (ci.tags[cur.expr] == .local_ref and ci.a[cur.expr] == want and
            subs.lookup(cur.env, want) == null) return true;
        cur = unwrap_one(self, subs, cur) orelse return false;
    }
    return false;
}

fn same_pure_ref(ci: *const CoreIr, a: Ref, b: Ref) bool {
    assert(a.expr < ci.tags.len);
    assert(b.expr < ci.tags.len);
    if (a.env != empty_env or b.env != empty_env) return false;
    if (a.expr == b.expr and a.bl == b.bl) return true;
    var ea = a.expr;
    var eb = b.expr;
    var depth: u8 = 0;
    while (depth < 8) : (depth += 1) {
        const ta = ci.tags[ea];
        if (ta != ci.tags[eb]) return false;
        switch (ta) {
            .state_var => return ci.a[ea] == ci.a[eb] and ci.b[ea] == ci.b[eb],
            .local_ref => return ci.a[ea] == ci.a[eb] and a.bl == b.bl,
            .const_val, .bool_lit, .str_lit => return ci.a[ea] == ci.a[eb],
            .int_lit => return ci.int_lit_val(ea) == ci.int_lit_val(eb),
            .field_get, .tuple_proj => {
                if (ci.b[ea] != ci.b[eb]) return false;
                ea = ci.a[ea];
                eb = ci.a[eb];
            },
            else => return false,
        }
    }
    return false;
}

fn match_domain_of(self: *const Compiler, subs: *SubStore, r0: Ref) ?Ref {
    const ci = self.ir();
    assert(r0.expr < ci.tags.len);
    assert(subs.len <= max_subs);
    const h = resolve_node(self, subs, r0) orelse return null;
    if (ci.tags[h.expr] != .op or ci.op_of(h.expr) != .domain) return null;
    const dargs = ci.ids_slice(ci.b[h.expr], ci.c[h.expr]);
    if (dargs.len != 1) return null;
    return .{ .expr = dargs[0], .env = h.env, .bl = h.bl };
}

fn match_fcn_apply_1(
    self: *const Compiler,
    subs: *SubStore,
    r0: Ref,
) ?struct { fcn: Ref, arg: Ref } {
    const ci = self.ir();
    assert(r0.expr < ci.tags.len);
    assert(subs.len <= max_subs);
    const h = resolve_node(self, subs, r0) orelse return null;
    if (ci.tags[h.expr] != .fcn_apply or ci.c[h.expr] != 1) return null;
    const fargs = ci.ids_slice(ci.b[h.expr], 1);
    return .{
        .fcn = .{ .expr = ci.a[h.expr], .env = h.env, .bl = h.bl },
        .arg = .{ .expr = fargs[0], .env = h.env, .bl = h.bl },
    };
}

fn match_domain_seq(
    self: *const Compiler,
    subs: *SubStore,
    expr: ExprId,
    env: u8,
    bl: u16,
) ?Ref {
    assert(expr < self.ir().tags.len);
    assert(subs.len <= max_subs);
    const d = match_domain_of(self, subs, .{ .expr = expr, .env = env, .bl = bl }) orelse
        return null;
    return resolve_caller_ref(self, subs, d);
}

fn match_same_domain(
    self: *const Compiler,
    subs: *SubStore,
    expr: ExprId,
    env: u8,
    bl: u16,
    want: Ref,
) bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(want.env == empty_env);
    const sc = match_domain_seq(self, subs, expr, env, bl) orelse return false;
    return same_pure_ref(ci, want, sc);
}

fn resolve_tag(
    self: *const Compiler,
    subs: *SubStore,
    r0: Ref,
    want: core_ir.ExprTag,
) ?Ref {
    assert(r0.expr < self.ir().tags.len);
    assert(subs.len <= max_subs);
    const h = resolve_node(self, subs, r0) orelse return null;
    return if (self.ir().tags[h.expr] == want) h else null;
}

const MatchCtx = struct {
    comp: *const Compiler,
    subs: *SubStore,
    seq: Ref,
    f_sym: SymId,
};

fn match_surjective_pred(mc: MatchCtx, pred_ref: Ref) bool {
    const ci = mc.comp.ir();
    assert(pred_ref.expr < ci.tags.len);
    assert(mc.f_sym != invalid);
    const qa = resolve_tag(mc.comp, mc.subs, pred_ref, .quant_all) orelse return false;
    const y_sym = ci.a[qa.expr];
    if (y_sym == mc.f_sym) return false;
    if (!match_same_domain(mc.comp, mc.subs, ci.b[qa.expr], qa.env, qa.bl, mc.seq)) return false;

    const qe = resolve_tag(
        mc.comp,
        mc.subs,
        .{ .expr = ci.c[qa.expr], .env = qa.env, .bl = qa.bl },
        .quant_ex,
    ) orelse return false;
    const x_sym = ci.a[qe.expr];
    if (x_sym == mc.f_sym or x_sym == y_sym) return false;
    if (!match_same_domain(mc.comp, mc.subs, ci.b[qe.expr], qe.env, qe.bl, mc.seq)) return false;

    const eq = resolve_tag(
        mc.comp,
        mc.subs,
        .{ .expr = ci.c[qe.expr], .env = qe.env, .bl = qe.bl },
        .op,
    ) orelse return false;
    if (ci.op_of(eq.expr) != .eq) return false;
    const eargs = ci.ids_slice(ci.b[eq.expr], ci.c[eq.expr]);
    if (eargs.len != 2) return false;
    const lhs: Ref = .{ .expr = eargs[0], .env = eq.env, .bl = eq.bl };
    const rhs: Ref = .{ .expr = eargs[1], .env = eq.env, .bl = eq.bl };
    const app, const other = if (match_fcn_apply_1(mc.comp, mc.subs, lhs)) |a|
        .{ a, rhs }
    else if (match_fcn_apply_1(mc.comp, mc.subs, rhs)) |a|
        .{ a, lhs }
    else
        return false;
    return resolves_to_sym(mc.comp, mc.subs, app.fcn, mc.f_sym) and
        resolves_to_sym(mc.comp, mc.subs, app.arg, x_sym) and
        resolves_to_sym(mc.comp, mc.subs, other, y_sym);
}

fn match_automorphisms(self: *const Compiler, subs: *SubStore, dom_ref: Ref) ?Ref {
    const ci = self.ir();
    assert(dom_ref.expr < ci.tags.len);
    assert(subs.len <= max_subs);
    const h = resolve_node(self, subs, dom_ref) orelse return null;
    if (ci.tags[h.expr] == .builtin_call) {
        const bi = ci.a[h.expr];
        const bargs = ci.ids_slice(ci.b[h.expr], ci.c[h.expr]);
        const is_perm = bi < stdlib.table.len and stdlib.table[bi].info.id == .permutations;
        if (is_perm and bargs.len == 1) {
            return match_domain_seq(self, subs, bargs[0], h.env, h.bl);
        }
        return null;
    }
    if (ci.tags[h.expr] != .set_filter) return null;
    const f2_sym = ci.a[h.expr];
    const fset = resolve_tag(
        self,
        subs,
        .{ .expr = ci.b[h.expr], .env = h.env, .bl = h.bl },
        .op,
    ) orelse return null;
    if (ci.op_of(fset.expr) != .fcn_set) return null;
    const fs_args = ci.ids_slice(ci.b[fset.expr], ci.c[fset.expr]);
    if (fs_args.len != 2) return null;
    const seq_a = match_domain_seq(self, subs, fs_args[0], fset.env, fset.bl) orelse return null;
    if (!match_same_domain(self, subs, fs_args[1], fset.env, fset.bl, seq_a)) return null;
    const mc: MatchCtx = .{ .comp = self, .subs = subs, .seq = seq_a, .f_sym = f2_sym };
    if (!match_surjective_pred(mc, .{ .expr = ci.c[h.expr], .env = h.env, .bl = h.bl })) {
        return null;
    }
    return seq_a;
}

fn match_compose_body(mc: MatchCtx, body_ref: Ref) bool {
    const ci = mc.comp.ir();
    assert(body_ref.expr < ci.tags.len);
    assert(mc.f_sym != invalid);
    const fd_ref = resolve_tag(mc.comp, mc.subs, body_ref, .fcn_def) orelse return false;
    const fd = ci.fcn_defs[ci.a[fd_ref.expr]];
    if (fd.rec_sym != invalid or fd.sym == mc.f_sym) return false;
    const dom_inner = match_domain_of(
        mc.comp,
        mc.subs,
        .{ .expr = fd.set_expr, .env = fd_ref.env, .bl = fd_ref.bl },
    ) orelse return false;
    const dom_ok = resolves_to_sym(mc.comp, mc.subs, dom_inner, mc.f_sym) or
        match_same_domain(mc.comp, mc.subs, fd.set_expr, fd_ref.env, fd_ref.bl, mc.seq);
    if (!dom_ok) return false;
    const outer = match_fcn_apply_1(
        mc.comp,
        mc.subs,
        .{ .expr = fd.body, .env = fd_ref.env, .bl = fd_ref.bl },
    ) orelse return false;
    const s_body = resolve_caller_ref(mc.comp, mc.subs, outer.fcn) orelse return false;
    if (!same_pure_ref(ci, mc.seq, s_body)) return false;
    const inner = match_fcn_apply_1(mc.comp, mc.subs, outer.arg) orelse return false;
    return resolves_to_sym(mc.comp, mc.subs, inner.fcn, mc.f_sym) and
        resolves_to_sym(mc.comp, mc.subs, inner.arg, fd.sym);
}

pub fn try_compile_in_perm(
    self: *Compiler,
    ti: usize,
    is_not_in: bool,
    lhs: ExprId,
    rhs: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(lhs < ci.tags.len);
    assert(rhs < ci.tags.len);
    if (self.model.any_shadowed_ops != 0) return false;
    if (ci.meta[rhs].flags.impure) return false;
    const t = self.tasks.items[ti];
    var subs: SubStore = .{};
    const sm = resolve_tag(
        self,
        &subs,
        .{ .expr = rhs, .env = empty_env, .bl = t.bind_limit },
        .set_map,
    ) orelse return false;
    const f_sym = ci.a[sm.expr];
    const seq_ref = match_automorphisms(
        self,
        &subs,
        .{ .expr = ci.b[sm.expr], .env = sm.env, .bl = sm.bl },
    ) orelse return false;
    if (ci.meta[seq_ref.expr].flags.impure) return false;
    if (self.expr_refs_sym(seq_ref.expr, f_sym)) return false;
    const mc: MatchCtx = .{ .comp = self, .subs = &subs, .seq = seq_ref, .f_sym = f_sym };
    if (!match_compose_body(mc, .{ .expr = ci.c[sm.expr], .env = sm.env, .bl = sm.bl })) {
        return false;
    }

    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_bin_op,
        .expr = t.expr,
        .aux1 = @backingInt(Op.choose_init),
        .aux2 = perm_in_flag | @as(u32, @intFromBool(is_not_in)),
        .aux3 = 2,
        .aux4 = ir_types.invalid_u16,
    });
    try self.push_child(t, .{ .kind = .expr, .expr = seq_ref.expr, .bind_limit = seq_ref.bl });
    try self.push_child(t, .{ .kind = .expr, .expr = lhs });
    return true;
}

test "T1623/T1633: VM CHOOSE scratch reclaim and PermsOf lowering (VM + JIT)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const support = @import("test_support.zig");
    const ir = @import("general_ir.zig");
    const value = @import("value.zig");

    // T1623 VM CHOOSE scratch stays O(1) across 60,000 candidates.
    const late_src =
        \\---- MODULE VmChooseBound ----
        \\EXTENDS Naturals
        \\Target == CHOOSE i \in 1..60000 : i = 60000
        \\LatePred == Target = 60000
        \\====
    ;
    var tm_c: support.TestModel = undefined;
    try tm_c.init_in_place(gpa, late_src, "INVARIANT LatePred\n");
    defer tm_c.deinit(gpa);
    const v = (try ir.eval_const_node(
        &tm_c.env,
        tm_c.env.invariants.items[0].node,
        tm_c.env.invariants.items[0].env,
    )).?;
    try testing.expect(tm_c.env.pool.bool_of(v));
    try testing.expect(tm_c.env.pool.scratch_count() < 256);

    // T1633 PermsOf compiles to 0x60 without fcn_set and runs on VM + JIT with <32 scratch.
    const src =
        \\---- MODULE PermCheck ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES a, b
        \\Automorphisms(S) == { f \in [S -> S] : \A y \in S : \E x \in S : f[x] = y }
        \\f ** g == [x \in DOMAIN g |-> f[g[x]]]
        \\PermsOf(s) == { s ** f : f \in Automorphisms(DOMAIN s) }
        \\Init == a = <<1, 2, 1, 3>> /\ b = <<3, 1, 2, 1>>
        \\Next == UNCHANGED <<a, b>>
        \\Inv == a \in PermsOf(b) /\ ~(<<1, 1, 1, 3>> \in PermsOf(b))
        \\       /\ <<1, 2>> \notin PermsOf(b) /\ <<>> \in PermsOf(<<>>)
        \\       /\ ~(<<1>> \in PermsOf(<<>>))
        \\====
    ;
    var tm: support.TestModel = undefined;
    try tm.init_in_place(gpa, src, support.cfg_init_next ++ "INVARIANT Inv\n");
    defer tm.deinit(gpa);
    var cm = try ir.CompiledModel.build(gpa, &tm.env);
    defer cm.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), cm.invariants.len);
    const inv_code = cm.code[cm.invariants[0].entry..][0..cm.invariants[0].code_len];
    var perm_ops: usize = 0;
    for (inv_code) |inst| {
        if (inst.op == .choose_init and (inst.flags & 0x60) == 0x60) perm_ops += 1;
        try testing.expect(inst.op != .fcn_set);
    }
    try testing.expectEqual(@as(usize, 5), perm_ops);
    try cm.ensure_jit(gpa, &tm.env.pool);
    var vm: ir.VmExec = undefined;
    vm.init_in_place(0);
    defer vm.deinit(gpa);
    var rows: std.ArrayList(value.ValueId) = .empty;
    defer rows.deinit(gpa);
    try tm.env.eval_init(&rows);
    for ([_]bool{ true, false }) |no_jit| {
        vm.disable_jit = no_jit;
        const before = tm.env.pool.scratch_count();
        const res = try vm.eval_bool(
            &cm,
            cm.invariants[0].entry,
            &tm.env,
            rows.items[0..2],
            null,
        );
        try testing.expectEqual(ir.EvalBoolResult{ .ok = true }, res);
        try testing.expect(tm.env.pool.scratch_count() - before < 32);
    }
}
