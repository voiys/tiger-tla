//! Differential oracle tests: `eval(AST) == eval(CoreIR)` with `verify_may_error = true`.
//!
//! ZERO direct `@import("ast.zig")`! Parses specs via `module_loader.load_workspace` and
//! `cfg_parser.parse`, freezes `eval.ModelEnv`, asserts zero writes to `env.cells`, runs
//! `core_ir.verify_invariants()`, and checks value + error parity against `eval.ModelEnv`.

const std = @import("std");
const assert = std.debug.assert;
const cfg_parser = @import("cfg_parser.zig");
const core_desugar = @import("core_desugar.zig");
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const module_loader = @import("module_loader.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const testing = std.testing;
const ValueId = value.ValueId;

pub const Harness = struct {
    strings: intern.StringPool,
    loaded: module_loader.Loaded,
    store: @typeInfo(@FieldType(eval.ModelEnv, "store")).pointer.child,
    cfg: @typeInfo(@FieldType(eval.ModelEnv, "cfg")).pointer.child,
    env: eval.ModelEnv,
    model: core_ir.CoreModel,
    core_pool: value.ValuePool,
    core_ctx: stdlib.Ctx,
    has_model: bool = false,
    has_env: bool = false,

    pub fn init_spec(
        self: *Harness,
        name: []const u8,
        spec: []const u8,
        cfg_text: []const u8,
        extra: []const module_loader.VirtualSource,
    ) !void {
        const gpa = testing.allocator;
        self.has_env = false;
        self.has_model = false;
        try self.strings.init_in_place(gpa);
        errdefer self.strings.deinit(gpa);
        @TypeOf(self.store).init_in_place(&self.store);
        errdefer self.store.deinit(gpa);
        @TypeOf(self.cfg).init_in_place(&self.cfg);
        errdefer self.cfg.deinit(gpa);
        var diag: module_loader.LoadDiagnostic = .{};
        try module_loader.load_workspace(
            gpa,
            &self.strings,
            &self.store,
            name,
            spec,
            extra,
            &self.loaded,
            &diag,
        );
        errdefer self.loaded.deinit(gpa);
        if (cfg_text.len > 0) {
            try cfg_parser.parse(gpa, &self.strings, cfg_text, &self.cfg);
        }
        var init_err: std.ArrayList(u8) = .empty;
        defer init_err.deinit(gpa);
        self.env.init_in_place_diag(
            gpa,
            &self.strings,
            &self.store,
            self.loaded.root,
            &self.cfg,
            &init_err,
        ) catch |e| {
            std.debug.print(
                "env init failed on {s}: {s} ({s})\n",
                .{ name, @errorName(e), init_err.items },
            );
            return e;
        };
        self.has_env = true;
        errdefer self.env.deinit();
        const frozen_before = self.env.cells.items.len;
        self.model = core_desugar.desugar_model(gpa, &self.env) catch |e| {
            std.debug.print("desugar failed on {s}: {s}\n", .{ name, @errorName(e) });
            return e;
        };
        self.model.verify_invariants();
        try testing.expectEqual(frozen_before, self.env.cells.items.len);
        try testing.expectEqual(self.env.cells_frozen, self.env.cells.items.len);
        try self.core_pool.init_in_place(gpa, &self.strings);
        self.core_ctx = stdlib.Ctx.init(gpa, &self.core_pool);
        self.has_model = true;
    }

    pub fn deinit(self: *Harness) void {
        const gpa = testing.allocator;
        if (self.has_model) {
            self.core_ctx.deinit();
            self.core_pool.deinit();
            self.model.deinit(gpa);
        }
        if (self.has_env) self.env.deinit();
        self.loaded.deinit(gpa);
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }

    pub fn find_group(
        self: *const Harness,
        kind: core_ir.PinsKind,
        name: []const u8,
    ) ?core_ir.PinsGroup {
        assert(self.has_model);
        assert(name.len > 0);
        for (self.model.groups) |g| {
            if (g.kind == kind and std.mem.eql(u8, self.strings.get(g.name), name)) return g;
        }
        return null;
    }

    pub fn check_group_eq(
        self: *Harness,
        kind: core_ir.PinsKind,
        name: []const u8,
        ast_pred: eval.Pred,
        cur: ?[]const ValueId,
        nxt: ?[]const ValueId,
    ) !core_eval.EvalOutcome {
        assert(self.has_model);
        const g = self.find_group(kind, name) orelse {
            std.debug.print("missing group {s} {s}\n", .{ @tagName(kind), name });
            return error.TestUnexpectedResult;
        };
        const ast_res: ?ValueId = self.env.eval_value(ast_pred, cur, nxt) catch |e| blk: {
            if (e == error.OutOfMemory) return e;
            break :blk null;
        };
        const core_res = try core_eval.eval_expr(
            testing.allocator,
            &self.model,
            &self.core_pool,
            &self.core_ctx,
            g.root,
            cur,
            nxt,
            .{ .verify_may_error = true },
        );
        if (ast_res) |av| {
            switch (core_res) {
                .ok => |cv| {
                    var abuf: std.ArrayList(u8) = .empty;
                    defer abuf.deinit(testing.allocator);
                    var cbuf: std.ArrayList(u8) = .empty;
                    defer cbuf.deinit(testing.allocator);
                    try self.env.pool.format_value(av, &abuf);
                    try self.core_pool.format_value(cv, &cbuf);
                    try testing.expectEqualStrings(abuf.items, cbuf.items);
                },
                .err => |ek| {
                    std.debug.print("AST ok but CoreIR err {s} on {s}\n", .{ @tagName(ek), name });
                    return error.TestUnexpectedResult;
                },
            }
        } else if (core_res == .ok) {
            std.debug.print(
                "AST err ({s}) but CoreIR ok on {s}\n",
                .{ self.env.error_text(), name },
            );
            return error.TestUnexpectedResult;
        }
        return core_res;
    }

    fn check_all_invs(self: *Harness, cur: ?[]const ValueId, nxt: ?[]const ValueId) !void {
        assert(self.has_model);
        assert(self.env.frozen);
        for (self.env.invariants.items) |p| {
            _ = try self.check_group_eq(.invariant, self.strings.get(p.name), p, cur, nxt);
        }
    }

    fn find_inv_pred(self: *const Harness, name: []const u8) eval.Pred {
        assert(self.has_env);
        assert(name.len > 0);
        for (self.env.invariants.items) |p| {
            if (std.mem.eql(u8, self.strings.get(p.name), name)) return p;
        }
        unreachable;
    }
};

test "core_eval: operators, short-circuit, and errors match AST" {
    const spec =
        \\---- MODULE OpsTest ----
        \\EXTENDS Integers, Sequences, FiniteSets, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\BoolSC == (FALSE /\ (1 \div 0 = 0)) = FALSE
        \\BoolSCOr == (TRUE \/ (1 \div 0 = 0)) = TRUE
        \\Arith == ((2 + 3) * 4 - 10) = 10 /\ (7 \div 2 = 3) /\ (7 % 2 = 1) /\ (2 ^ 4 = 16)
        \\Sets == (2 \in 1..5) /\ (6 \notin 1..5) /\ ({1,2} \subseteq {1,2,3})
        \\  /\ (({1,2} \cup {2,3}) = {1,2,3}) /\ (({1,2} \cap {2,3}) = {2})
        \\  /\ (({1,2,3} \ {2}) = {1,3}) /\ (UNION {{1}, {2,3}} = {1,2,3})
        \\  /\ (Cardinality(SUBSET {1,2}) = 4)
        \\Seqs == (Head(<<1,2>> \o <<3>>) = 1) /\ (Len(Tail(<<1,2,3>>)) = 2)
        \\  /\ (SubSeq(<<10,20,30>>, 2, 3) = <<20,30>>)
        \\Fcns == ((1 :> 10 @@ 2 :> 20)[2] = 20) /\ (DOMAIN [a |-> 1, b |-> 2] = {"a", "b"})
        \\  /\ ([a |-> 1, b |-> 2] \in [a : {1,2}, b : {2,3}])
        \\  /\ (<<1, 2>> \in ({1} \X {2}))
        \\ErrDiv == (1 \div 0 = 0)
        \\ErrCase == CASE (1 = 2) -> 10 [] (2 = 3) -> 20
        \\ErrDom == (1 :> 10)[2] = 0
        \\ErrField == [a |-> 1].missing = 0
        \\ErrChoose == (CHOOSE y \in {} : TRUE) = 0
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT BoolSC BoolSCOr Arith Sets Seqs Fcns
        \\INVARIANT ErrDiv ErrCase ErrDom ErrField ErrChoose
    ;
    var h: Harness = undefined;
    try h.init_spec("OpsTest", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(0)};
    try h.check_all_invs(&cur, null);
    const e_div = try h.check_group_eq(
        .invariant,
        "ErrDiv",
        h.find_inv_pred("ErrDiv"),
        &cur,
        null,
    );
    const e_case = try h.check_group_eq(
        .invariant,
        "ErrCase",
        h.find_inv_pred("ErrCase"),
        &cur,
        null,
    );
    try testing.expectEqual(core_eval.ErrKind.div_zero, e_div.err);
    try testing.expectEqual(core_eval.ErrKind.trap_case, e_case.err);
    const e_fld = try h.check_group_eq(
        .invariant,
        "ErrField",
        h.find_inv_pred("ErrField"),
        &cur,
        null,
    );
    const e_ch = try h.check_group_eq(
        .invariant,
        "ErrChoose",
        h.find_inv_pred("ErrChoose"),
        &cur,
        null,
    );
    try testing.expectEqual(core_eval.ErrKind.bad_field, e_fld.err);
    try testing.expectEqual(core_eval.ErrKind.choose_empty, e_ch.err);
}

test "core_eval: primes, UNCHANGED, and exact PINS masks" {
    const spec =
        \\---- MODULE PinsTest ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 1
        \\IncX == x' = x + 1 /\ UNCHANGED y
        \\CopyX == x' = x /\ y' = y + 2
        \\Next == IncX \/ CopyX
        \\InvX == x >= 0
        \\InvY == y >= 1
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvX InvY
    ;
    var h: Harness = undefined;
    try h.init_spec("PinsTest", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{ try h.env.pool.mk_int(2), try h.env.pool.mk_int(3) };
    const nxt = [_]ValueId{ try h.env.pool.mk_int(3), try h.env.pool.mk_int(3) };
    for (h.env.actions.items) |a| {
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        _ = try h.check_group_eq(.action, h.strings.get(a.name), p, &cur, &nxt);
    }
    const g_inc = h.find_group(.action, "IncX").?;
    try testing.expectEqual(@as(u64, 0b11), g_inc.read_cur);
    try testing.expectEqual(@as(u64, 0b11), g_inc.read_nxt);
    try testing.expectEqual(@as(u64, 0b11), g_inc.write_nxt);
    try testing.expectEqual(@as(u64, 0b10), g_inc.copy_mask);
    try testing.expectEqual(@as(u2, 2), g_inc.level);
    const g_invx = h.find_group(.invariant, "InvX").?;
    try testing.expectEqual(@as(u64, 0b01), g_invx.read_cur);
    try testing.expectEqual(@as(u64, 0b00), g_invx.write_nxt);
    try testing.expectEqual(@as(u2, 1), g_invx.level);
    // No next row should return .no_next on IncX
    const no_nxt = try core_eval.eval_expr(
        testing.allocator,
        &h.model,
        &h.core_pool,
        &h.core_ctx,
        g_inc.root,
        &cur,
        null,
        .{ .verify_may_error = true },
    );
    try testing.expectEqual(core_eval.ErrKind.no_next, no_nxt.err);
}

test "core_eval: EXCEPT @ shadowing, key scope, CASE order, LET hygiene, binders" {
    const spec =
        \\---- MODULE BinderTest ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\ExcNested ==
        \\  LET f == [i \in {1, 2} |-> [j \in {1, 2} |-> i * 10 + j]]
        \\      g == [f EXCEPT ![1][2] = @ + 5]
        \\  IN g[1][2] = 17 /\ g[1][1] = 11
        \\ExcAtShadow ==
        \\  LET r == [a |-> [k |-> 3], b |-> 10]
        \\      r2 == [r EXCEPT !.a = [@ EXCEPT !.k = @ + 4]]
        \\  IN r2.a.k = 7 /\ r2.b = 10
        \\CaseOrder ==
        \\  (CASE TRUE -> 1 [] (1 \div 0 = 0) -> 2 [] OTHER -> 3) = 1
        \\  /\ (CASE FALSE -> 1 [] OTHER -> 9) = 9
        \\LetShadow ==
        \\  (LET a == 1 IN (LET b == a + 10 IN (LET a == b IN a)) + a) = 12
        \\MultiTuple ==
        \\  (\A a \in {1,2}, b \in {10,20} : a < b)
        \\  /\ (\E <<a, b>> \in {<<1,2>>, <<3,4>>} : a + b = 7)
        \\  /\ ({a + b : a \in {1,2}, b \in {10,20}} = {11,12,21,22})
        \\  /\ (LET f[a \in {1,2}, b \in {1,2}] == a * 10 + b IN f[2, 1] = 21)
        \\LabelHygiene ==
        \\  (L:: (LET a == 5 IN a + 1)) = 6
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT ExcNested ExcAtShadow CaseOrder LetShadow MultiTuple LabelHygiene
    ;
    var h: Harness = undefined;
    try h.init_spec("BinderTest", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(0)};
    try h.check_all_invs(&cur, null);
}

test "core_eval: INSTANCE WITH, .cfg override, shadowed op, and eval_const_bounded" {
    const helper =
        \\---- MODULE Helper ----
        \\EXTENDS Integers
        \\CONSTANT K
        \\VARIABLE v
        \\Val == v + K
        \\====
    ;
    const spec =
        \\---- MODULE InstTest ----
        \\EXTENDS Integers
        \\CONSTANT C
        \\VARIABLE x
        \\H == INSTANCE Helper WITH K <- C, v <- x
        \\Init == x = 0
        \\Next == x' = x
        \\InvInst == H!Val = x + 10
        \\InvLetInst == (LET L == INSTANCE Helper WITH K <- 3, v <- x IN L!Val) = x + 3
        \\====
    ;
    const cfg =
        \\CONSTANT C = 10
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvInst InvLetInst
    ;
    const vmods = [_]module_loader.VirtualSource{
        .{ .name = "Helper", .bytes = helper },
    };
    var h: Harness = undefined;
    try h.init_spec("InstTest", spec, cfg, &vmods);
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(5)};
    try h.check_all_invs(&cur, null);
    const g = h.find_group(.invariant, "InvInst").?;
    const bounded = try core_eval.eval_const_bounded(
        testing.allocator,
        &h.model,
        &h.core_pool,
        &h.core_ctx,
        g.root,
        2,
    );
    try testing.expect(bounded == null);
}

test "core_eval: cfg op override, shadowed builtin, label params, const eval" {
    const spec =
        \\---- MODULE OvTest ----
        \\EXTENDS Integers
        \\CONSTANT K
        \\VARIABLE x
        \\MyK == 7
        \\Init == x = 0
        \\Next == x' = x
        \\InvOv == (K = 7) /\ (LET a + b == a * b IN (3 + 4) = 12)
        \\InvLab == \E p \in {0} : L(p):: (LET q == p + 1 IN q = 1)
        \\ConstOk == 10 = 10
        \\====
    ;
    const cfg =
        \\CONSTANT K <- MyK
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvOv InvLab ConstOk
    ;
    var h: Harness = undefined;
    try h.init_spec("OvTest", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(0)};
    try h.check_all_invs(&cur, null);
    const gc = h.find_group(.invariant, "ConstOk").?;
    const ok_v = try core_eval.eval_const_bounded(
        testing.allocator,
        &h.model,
        &h.core_pool,
        &h.core_ctx,
        gc.root,
        64,
    );
    try testing.expect(ok_v != null);
    try testing.expect(h.core_pool.bool_of(ok_v.?));
}

fn eval_inv_raw(h: *Harness, name: []const u8, cur: []const ValueId) !core_eval.EvalOutcome {
    const g = h.find_group(.invariant, name) orelse return error.MissingGroup;
    return core_eval.eval_expr(
        testing.allocator,
        &h.model,
        &h.core_pool,
        &h.core_ctx,
        g.root,
        cur,
        null,
        .{ .verify_may_error = true },
    );
}

test "core_eval audit A-T435: UNCHANGED vars, Op prime, RHS write_nxt, copy_mask" {
    const spec =
        \\---- MODULE PhaseVarsTest ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\vars == <<x, y>>
        \\PlusOne == x + 1
        \\Init == x = 0 /\ y = 0
        \\Keep == UNCHANGED vars
        \\RhsEq == 0 = x' /\ UNCHANGED y
        \\OrCopy == (x' = x \/ x' = x + 1) /\ UNCHANGED y
        \\NotCopy == ~(x' = x) /\ UNCHANGED y
        \\PrimeOp == PlusOne' = PlusOne + 1 /\ UNCHANGED y
        \\Next == Keep \/ RhsEq \/ OrCopy \/ NotCopy \/ PrimeOp
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    var h: Harness = undefined;
    try h.init_spec("PhaseVarsTest", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{ try h.env.pool.mk_int(2), try h.env.pool.mk_int(5) };
    const nxt_same = [_]ValueId{ try h.env.pool.mk_int(2), try h.env.pool.mk_int(5) };
    const nxt_diff = [_]ValueId{ try h.env.pool.mk_int(3), try h.env.pool.mk_int(5) };
    for (h.env.actions.items) |a| {
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        const nm = h.strings.get(a.name);
        _ = try h.check_group_eq(.action, nm, p, &cur, &nxt_same);
        _ = try h.check_group_eq(.action, nm, p, &cur, &nxt_diff);
    }
    const g_rhs = h.find_group(.action, "RhsEq").?;
    try testing.expect((g_rhs.write_nxt & 0b01) != 0);
    const g_or = h.find_group(.action, "OrCopy").?;
    try testing.expectEqual(@as(u64, 0b10), g_or.copy_mask);
    const g_not = h.find_group(.action, "NotCopy").?;
    try testing.expectEqual(@as(u64, 0b10), g_not.copy_mask);
}

test "core_eval audit A-T435: cross-pool constants, EXCEPT bad_type, int_lit, rec_fcn" {
    const spec =
        \\---- MODULE ConstExcTest ----
        \\EXTENDS Integers
        \\CONSTANTS S, Str, Big, Rec
        \\VARIABLE x
        \\MyRec == [a |-> 1, b |-> "hi"]
        \\Init == x = 0
        \\Next == x' = x
        \\ConstOk == (2 \in S) /\ (Str = "abc") /\ (Big = 10000) /\ (Rec.a = 1)
        \\ExcInt == (x = 0) /\ ([1 EXCEPT ![1] = 2] = 0)
        \\ExcRec == (x = 0) /\ ([[a |-> 1] EXCEPT !.a.b = 2] = 0)
        \\RecFcn == (x = 0) /\ (LET f[n \in 0..2] == f IN f[0] = 0)
        \\====
    ;
    const cfg =
        "CONSTANT S = {1, 2}\n" ++
        "CONSTANT Str = \"abc\"\n" ++
        "CONSTANT Big = 10000\n" ++
        "CONSTANT Rec <- MyRec\n" ++
        "INIT Init\nNEXT Next\n" ++
        "INVARIANT ConstOk ExcInt ExcRec RecFcn\n";
    var h: Harness = undefined;
    try h.init_spec("ConstExcTest", spec, cfg, &.{});
    defer h.deinit();
    // Directly exercise cross-pool deep-copy of a record ValueId.
    const k_a = try h.strings.intern(testing.allocator, "a");
    const k_b = try h.strings.intern(testing.allocator, "hi");
    const rec_src = try h.env.pool.mk_record(
        &.{ k_a, k_b },
        &.{ try h.env.pool.mk_int(10000), try h.env.pool.mk_str(k_b) },
    );
    const cp = h.model.ir.const_pool.?;
    const rec_cp = try core_ir_const.copy_value_into(
        testing.allocator,
        cp,
        &h.env.pool,
        rec_src,
    );
    const rec_ev = try core_ir_const.copy_value_into(
        testing.allocator,
        &h.core_pool,
        cp,
        rec_cp,
    );
    const got_a = h.core_pool.record_field_fast(rec_ev, k_a).?;
    try testing.expectEqual(@as(i64, 10000), h.core_pool.int_of(got_a));
    const cur = [_]ValueId{try h.env.pool.mk_int(0)};
    try h.check_all_invs(&cur, null);
    const r_exc = try eval_inv_raw(&h, "ExcInt", &cur);
    try testing.expectEqual(core_eval.ErrKind.bad_type, r_exc.err);
    // Verify .int_lit outside TLC 32-bit range errors with .overflow in core_eval.
    var b = try core_ir.CoreIrBuilder.init(testing.allocator);
    defer b.deinit(testing.allocator);
    const big_id = try b.emit_int(testing.allocator, 3_000_000_000, .{});
    var big_model: core_ir.CoreModel = .{ .ir = try b.finalize(testing.allocator) };
    defer big_model.deinit(testing.allocator);
    const r_big = try core_eval.eval_expr(
        testing.allocator,
        &big_model,
        &h.core_pool,
        &h.core_ctx,
        big_id,
        null,
        null,
        .{ .verify_may_error = true },
    );
    try testing.expectEqual(core_eval.ErrKind.overflow, r_big.err);
}

test "core_eval audit A-T435: LET scoping, mixed fcn_def, tuple arity, inst_open" {
    const helper =
        \\---- MODULE Helper2 ----
        \\EXTENDS Integers
        \\CONSTANT K
        \\HelperVal == K + 1
        \\====
    ;
    const spec =
        \\---- MODULE LetTupleTest ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\MutualOp == (LET RECURSIVE F(_), G(_)
        \\                 F(z) == IF z = 0 THEN 0 ELSE G(z - 1)
        \\                 G(z) == z + 1
        \\             IN F(5)) = 5
        \\LetOrder == (LET k == 10  F(z) == z + k IN F(5)) = 15
        \\LetLocalInst == (LET M == INSTANCE Helper2 WITH K <- 4 IN M!HelperVal) = 5
        \\LetNestedInst ==
        \\  (LET b == 4
        \\       a == (LET M == INSTANCE Helper2 WITH K <- b IN M!HelperVal)
        \\   IN a) = 5
        \\QuantInst == (\E b \in 1..3 : (LET M == INSTANCE Helper2 WITH K <- b IN M!HelperVal) = 4)
        \\LetBoundOuter == (LET b == 1..3  y == {a \in b : a > 1}  a == y IN a) = {2, 3}
        \\LetSelfShadow == (LET a == 1..3  b == {b \in a : b > 1} IN b) = {2, 3}
        \\LetParamShadow == (LET q == 1  p == (LET F(p) == p + 1 IN F(2)) IN p + q) = 4
        \\MixedFcn ==
        \\  (LET f[<<a, b>> \in {<<1, 2>>, <<3, 4>>}, c \in {10, 20}] == a * 100 + b * 10 + c
        \\   IN f[<<3, 4>>, 20]) = 360
        \\OneTuple == (\E <<a >> \in {<<7>>} : a = 7) = TRUE
        \\BadTupleLen == (x = 0) /\ (\E <<a, b>> \in {<<1, 2, 3>>} : a + b = 3)
        \\BadTupleType == (x = 0) /\ (\E <<a, b>> \in {1} : TRUE)
        \\ShadowOpen == (LET a + b == a * b
        \\               IN LET INSTANCE Helper2 WITH K <- 1 IN 3 + 4) = 12
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\n" ++
        "INVARIANT MutualOp LetOrder LetLocalInst LetNestedInst QuantInst " ++
        "LetBoundOuter LetSelfShadow LetParamShadow " ++
        "MixedFcn OneTuple BadTupleLen BadTupleType ShadowOpen\n";
    const vmods = [_]module_loader.VirtualSource{
        .{ .name = "Helper2", .bytes = helper },
    };
    var h: Harness = undefined;
    try h.init_spec("LetTupleTest", spec, cfg, &vmods);
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(0)};
    try h.check_all_invs(&cur, null);
}

test "core_eval audit A-T435-r2: lazy consts, unsorted rec_set, shadowed LET, tuple order" {
    const spec =
        \\---- MODULE AuditR2Eval ----
        \\EXTENDS Integers, Sequences
        \\CONSTANT SubC, CupC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\LazyConst == SubC = {{}, {1}, {2}, {1, 2}} /\ CupC = {1, 2, 3, 4}
        \\UnsortedRecMem == [a |-> 1, b |-> 2] \in [b : {2}, a : {1}]
        \\UnsortedRecEx == \E r \in [b : {2}, a : {1}] : r.a = 1 /\ r.b = 2
        \\ShadowLet == (LET a == {a \in 1..3 : a > 1}  b == 2 IN a = {b, 3})
        \\BadOuterTuple == (x = 0) /\ (\E <<a, b>> \in {1}, c \in {} : TRUE)
        \\BadOuterTupleNonEmpty == (x = 0) /\ (\E <<a, b>> \in {1}, c \in {2} : TRUE)
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\n" ++
        "CONSTANT SubC = {{}, {1}, {2}, {1, 2}}\n" ++
        "CONSTANT CupC = {1, 2, 3, 4}\n" ++
        "INVARIANT LazyConst UnsortedRecMem UnsortedRecEx ShadowLet " ++
        "BadOuterTuple BadOuterTupleNonEmpty\n";
    var h: Harness = undefined;
    try h.init_spec("AuditR2Eval", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(0)};
    try h.check_all_invs(&cur, null);
    // Also exercise core_ir_const.copy_value_into on raw SUBSET/cup lazy set values.
    const s12_a = [_]ValueId{ try h.env.pool.mk_int(1), try h.env.pool.mk_int(2) };
    const s34_a = [_]ValueId{ try h.env.pool.mk_int(3), try h.env.pool.mk_int(4) };
    const s12 = try h.env.pool.mk_set_raw(&s12_a);
    const s34 = try h.env.pool.mk_set_raw(&s34_a);
    const sub_v = try h.env.pool.mk_subset(s12);
    const cup_v = try h.env.pool.mk_binary_set(.cup, s12, s34);
    var dst_pool: value.ValuePool = undefined;
    try dst_pool.init_in_place(testing.allocator, h.env.strings);
    defer dst_pool.deinit();
    _ = try core_ir_const.copy_value_into(
        testing.allocator,
        &dst_pool,
        &h.env.pool,
        sub_v,
    );
    _ = try core_ir_const.copy_value_into(
        testing.allocator,
        &dst_pool,
        &h.env.pool,
        cup_v,
    );
    // Exercise unsorted mk_rec_set cross-pool copy when dst has reverse StrId order.
    var rev_strs: intern.StringPool = undefined;
    try rev_strs.init_in_place(testing.allocator);
    defer rev_strs.deinit(testing.allocator);
    _ = try rev_strs.intern(testing.allocator, "b");
    _ = try rev_strs.intern(testing.allocator, "a");
    var rev_pool: value.ValuePool = undefined;
    try rev_pool.init_in_place(testing.allocator, &rev_strs);
    defer rev_pool.deinit();
    const ka = try h.env.strings.intern(testing.allocator, "a");
    const kb = try h.env.strings.intern(testing.allocator, "b");
    const rec_s = try h.env.pool.mk_rec_set(&.{ ka, kb }, &.{ s12, s34 });
    _ = try core_ir_const.copy_value_into(
        testing.allocator,
        &rev_pool,
        &h.env.pool,
        rec_s,
    );
}

test "core_eval: lambda-lifted RECURSIVE local LET operator with captured vals" {
    const spec =
        \\---- MODULE LetRecLift ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\LexLeq(a, b) ==
        \\  LET la == Len(a)
        \\      lb == Len(b)
        \\      RECURSIVE Go(_, _, _)
        \\      Go(s, t, i) ==
        \\        IF i = la \/ i = lb THEN la <= lb
        \\        ELSE IF s[i + 1] < t[i + 1] THEN TRUE
        \\        ELSE IF s[i + 1] > t[i + 1] THEN FALSE
        \\        ELSE Go(s, t, i + 1)
        \\  IN Go(a, b, 0)
        \\CheckLex ==
        \\  /\ LexLeq(<<1, 2>>, <<1, 3>>)
        \\  /\ LexLeq(<<1, 2>>, <<1, 2, 0>>)
        \\  /\ ~LexLeq(<<1, 3>>, <<1, 2>>)
        \\  /\ ~LexLeq(<<1, 2, 0>>, <<1, 2>>)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT CheckLex\n";
    var h: Harness = undefined;
    try h.init_spec("LetRecLift", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(0)};
    try h.check_all_invs(&cur, null);
}

test "core_eval: higher-order operator parameters with arity > 4" {
    const spec =
        \\---- MODULE HoArityTest ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\Next == x' = x
        \\Add5(a, b, c, d, e) == a + b + c + d + e
        \\Apply5(Op(_, _, _, _, _), v) == Op(v, v + 1, v + 2, v + 3, v + 4)
        \\Sum7(a, b, c, d, e, f, g) == a + b + c + d + e + f + g
        \\Apply7(Op(_, _, _, _, _, _, _), v) ==
        \\  Op(v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6)
        \\InvArity5 == Apply5(Add5, x) = 5 * x + 10
        \\InvArity7Top == Apply7(Sum7, x) = 7 * x + 21
        \\InvArity7Let ==
        \\  (LET Sum7(a, b, c, d, e, f, g) == (a + b + c + d + e + f + g) * 2
        \\   IN Apply7(Sum7, x)) = 2 * (7 * x + 21)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT InvArity5 InvArity7Top InvArity7Let\n";
    var h: Harness = undefined;
    try h.init_spec("HoArityTest", spec, cfg, &.{});
    defer h.deinit();
    const cur = [_]ValueId{try h.env.pool.mk_int(3)};
    try h.check_all_invs(&cur, null);
    const inv5 = try eval_inv_raw(&h, "InvArity5", &cur);
    const inv7_top = try eval_inv_raw(&h, "InvArity7Top", &cur);
    const inv7_let = try eval_inv_raw(&h, "InvArity7Let", &cur);
    try testing.expect(h.core_pool.bool_of(inv5.ok));
    try testing.expect(h.core_pool.bool_of(inv7_top.ok));
    try testing.expect(h.core_pool.bool_of(inv7_let.ok));
}

test "core_eval: frozen let_val wrapping into let_bind in add_group" {
    const spec =
        \\---- MODULE FrozenLetWrap ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  LET a == x + 1
        \\      b == a * 2
        \\      unused == y + 99
        \\  IN  \/ (x' = b /\ y' = a)
        \\      \/ (x' = a /\ UNCHANGED y)
        \\      \/ (a' = a + 1 /\ UNCHANGED y)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    var h: Harness = undefined;
    try h.init_spec("FrozenLetWrap", spec, cfg, &.{});
    defer h.deinit();
    try testing.expectEqual(@as(usize, 3), h.env.actions.items.len);
    var act_groups: [3]core_ir.PinsGroup = undefined;
    var act_count: usize = 0;
    for (h.model.groups) |g| {
        if (g.kind == .action) {
            act_groups[act_count] = g;
            act_count += 1;
        }
    }
    try testing.expectEqual(@as(usize, 3), act_count);
    const ir = &h.model.ir;
    // Action 0 refs b (depends on a) and a, not unused -> let_bind(a, ..., let_bind(b, ...)).
    const r0 = act_groups[0].root;
    try testing.expectEqual(core_ir.ExprTag.let_bind, ir.tags[r0]);
    try testing.expectEqualStrings("a", h.strings.get(ir.syms[ir.a[r0]].name));
    const r0_inner = ir.c[r0];
    try testing.expectEqual(core_ir.ExprTag.let_bind, ir.tags[r0_inner]);
    try testing.expectEqualStrings("b", h.strings.get(ir.syms[ir.a[r0_inner]].name));
    try testing.expect(ir.tags[ir.c[r0_inner]] != .let_bind);
    // Action 1 references only a -> single let_bind(a, ...), preserving UNCHANGED y copy_mask.
    const r1 = act_groups[1].root;
    try testing.expectEqual(core_ir.ExprTag.let_bind, ir.tags[r1]);
    try testing.expectEqualStrings("a", h.strings.get(ir.syms[ir.a[r1]].name));
    try testing.expect(ir.tags[ir.c[r1]] != .let_bind);
    try testing.expectEqual(@as(u64, 0b10), act_groups[1].copy_mask);
    // Action 2 references a (cur) and a' (nxt) -> single let_bind(a, ...) with nxt phase preserved.
    const r2 = act_groups[2].root;
    try testing.expectEqual(core_ir.ExprTag.let_bind, ir.tags[r2]);
    try testing.expectEqualStrings("a", h.strings.get(ir.syms[ir.a[r2]].name));
    const cur = [_]ValueId{ try h.env.pool.mk_int(2), try h.env.pool.mk_int(5) };
    const nxts = [_][2]ValueId{
        .{ try h.env.pool.mk_int(6), try h.env.pool.mk_int(3) },
        .{ try h.env.pool.mk_int(3), try h.env.pool.mk_int(5) },
        .{ try h.env.pool.mk_int(4), try h.env.pool.mk_int(5) },
    };
    for (h.env.actions.items, 0..) |a, ai| {
        const p: eval.Pred = .{ .name = a.name, .node = a.node, .env = a.env };
        for (nxts) |nxt| {
            const ast_v = try h.env.eval_value(p, &cur, &nxt);
            const core_v = try core_eval.eval_expr(
                testing.allocator,
                &h.model,
                &h.core_pool,
                &h.core_ctx,
                act_groups[ai].root,
                &cur,
                &nxt,
                .{ .verify_may_error = true },
            );
            try testing.expectEqual(h.env.pool.bool_of(ast_v), h.core_pool.bool_of(core_v.ok));
        }
    }
}
