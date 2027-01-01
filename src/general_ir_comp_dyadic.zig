//! DyadicRational deforestation: inline `IsDyadicRational(r)` over `r.den`, zero-materialization
//! dyadic fold elements over `fixed_fcn -> {den, num}` vars, and flattened
//! `Add(FoldFunction(Add, Zero, v), Sum(msgs, S))` single-reduce fusion.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const max_mask_vars = general_ir.max_mask_vars;

fn check_oom(err: value.Error) error{OutOfMemory}!void {
    assert(err == error.OutOfMemory or err == error.EvalFailed);
    if (err == error.OutOfMemory) return error.OutOfMemory;
    assert(err == error.EvalFailed);
}

pub const DyadicFoldMatch = struct {
    base: ExprId,
    col: ExprId,
};

pub fn is_dyadic_add_lambda(self: *const Compiler, lam: ExprId) bool {
    const ci = self.ir();
    assert(lam < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    if (ci.tags[lam] != .lambda or ci.b[lam] != 2) return false;
    const ps = ci.syms_slice(ci.a[lam], ci.b[lam]);
    const body = ci.c[lam];
    if (ci.tags[body] != .builtin_call) return false;
    const bi = ci.a[body];
    if (bi >= stdlib.table.len or stdlib.table[bi].info.id != .dyadic_add) return false;
    const args = ci.ids_slice(ci.b[body], ci.c[body]);
    return args.len == 2 and
        ci.tags[args[0]] == .local_ref and ci.a[args[0]] == ps[0] and
        ci.tags[args[1]] == .local_ref and ci.a[args[1]] == ps[1];
}

pub fn match_dyadic_fold_fcn(self: *const Compiler, expr0: ExprId) ?DyadicFoldMatch {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] != .builtin_call) return null;
    const bi = ci.a[expr];
    if (bi >= stdlib.table.len or stdlib.table[bi].info.id != .fold_function) return null;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len < 3 or !is_dyadic_add_lambda(self, args[0])) return null;
    return .{ .base = args[1], .col = args[2] };
}

pub fn is_dyadic_zero(self: *Compiler, expr: ExprId) error{OutOfMemory}!bool {
    assert(expr < self.ir().tags.len);
    assert(self.pool.consistent());
    const den_s = self.strings.lookup("den") orelse return false;
    const num_s = self.strings.lookup("num") orelse return false;
    const smi = self.analyze_mask(expr, false);
    if (!smi.parallel_safe or !smi.closed or !smi.pure_total or
        smi.read_cur != 0 or smi.read_nxt != 0) return false;
    const raw = (try self.eval_pure_const_expr(expr)) orelse return false;
    const p = self.pool;
    const e = p.get(raw);
    if (e.tag != .record or e.n != 2) return false;
    const kids = p.kids_slice(raw)[0..4];
    const v0 = p.get(kids[2]);
    const v1 = p.get(kids[3]);
    if (v0.tag != .int_v or v1.tag != .int_v) return false;
    if (kids[0] == den_s and kids[1] == num_s) return v0.i == 1 and v1.i == 0;
    if (kids[0] == num_s and kids[1] == den_s) return v0.i == 0 and v1.i == 1;
    return false;
}

fn intern_pow2_set(self: *Compiler, lo_exp: u5, hi_exp: u5) error{OutOfMemory}!?u16 {
    assert(lo_exp <= hi_exp);
    assert(hi_exp <= 30);
    var vals: [31]ValueId = undefined;
    var n: usize = 0;
    var exp: u6 = lo_exp;
    while (exp <= hi_exp) : (exp += 1) {
        const iv: i64 = @as(i64, 1) << @intCast(exp);
        vals[n] = self.pool.mk_int_in(.scratch, iv) catch |err| {
            try check_oom(err);
            return null;
        };
        n += 1;
    }
    const raw = self.pool.mk_set_sorted(.scratch, vals[0..n]) catch |err| {
        try check_oom(err);
        return null;
    };
    const prom = (try self.promote_const_or_null_mode(raw, true)) orelse return null;
    return self.intern_const(prom);
}

fn intern_dyadic_rec(
    self: *Compiler,
    den_s: StrId,
    num_s: StrId,
    num_v: i32,
    den_v: i32,
) error{OutOfMemory}!?u16 {
    assert(den_s != num_s);
    assert(den_v > 0);
    const vn = self.pool.mk_int_in(.scratch, num_v) catch |err| {
        try check_oom(err);
        return null;
    };
    const vd = self.pool.mk_int_in(.scratch, den_v) catch |err| {
        try check_oom(err);
        return null;
    };
    const names = if (den_s < num_s) [2]StrId{ den_s, num_s } else [2]StrId{ num_s, den_s };
    const vals = if (den_s < num_s) [2]ValueId{ vd, vn } else [2]ValueId{ vn, vd };
    const raw = self.pool.mk_record_sorted(.scratch, &names, &vals) catch |err| {
        try check_oom(err);
        return null;
    };
    const prom = (try self.promote_const_or_null_mode(raw, true)) orelse return null;
    return self.intern_const(prom);
}

fn emit_eq_small_jmp(
    self: *Compiler,
    slot: u16,
    val: u16,
    on_true: bool,
    expr: ExprId,
) error{OutOfMemory}!?u32 {
    assert(val <= 30);
    assert(expr < self.ir().tags.len);
    const ci = (try self.intern_const(value.small_int_zero + val)) orelse return null;
    _ = try self.emit_loc(.load_local, slot, expr);
    _ = try self.emit(.{ .op = .load_const, .a = ci }, expr);
    _ = try self.emit(.{ .op = .eq, .a = 2 }, expr);
    return try self.emit_op(if (on_true) .jmp_true else .jmp_false, expr);
}

pub fn try_compile_is_dyadic(
    self: *Compiler,
    ti: usize,
    arg: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(arg < self.ir().tags.len);
    const t = self.tasks.items[ti];
    if (t.primed) return false;
    const den_str = self.strings.lookup("den") orelse return false;
    const den_fi = (try self.intern_field(den_str)) orelse return false;
    const saved = self.next_local;
    const d_slot = self.alloc_locals(1) orelse return false;
    self.tasks.items[ti] = .{
        .kind = .is_dyadic,
        .expr = t.expr,
        .primed = false,
        .step = 1,
        .slot = d_slot,
        .aux1 = saved,
        .aux2 = den_fi,
        .aux3 = 0,
        .bind_limit = t.bind_limit,
    };
    try self.push_task(.{
        .kind = .expr,
        .expr = arg,
        .primed = false,
        .bind_limit = t.bind_limit,
    });
    const child_ti = self.tasks.items.len - 1;
    const fused = try self.try_compile_fused_field_access(child_ti, arg, den_str);
    if (!fused) self.tasks.items[ti].aux3 = 1;
    return true;
}

pub fn step_is_dyadic(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .is_dyadic);
    assert(t.step == 1);
    const expr = t.expr;
    if (t.aux3 != 0) _ = try self.emit(.{ .op = .field_access, .a = @intCast(t.aux2) }, expr);
    const c_zero = (try self.intern_const(value.small_int_zero)) orelse {
        self.aborted = true;
        return;
    };
    const c_30 = (try self.intern_const(value.small_int_zero + 30)) orelse {
        self.aborted = true;
        return;
    };
    const c_hi = (try intern_pow2_set(self, 4, 30)) orelse {
        self.aborted = true;
        return;
    };
    const c_false = (try self.intern_const(value.false_id)) orelse {
        self.aborted = true;
        return;
    };
    const c_true = (try self.intern_const(value.true_id)) orelse {
        self.aborted = true;
        return;
    };
    _ = try self.emit_loc(.store_local, t.slot, expr);
    _ = try self.emit_loc(.load_local, t.slot, expr);
    _ = try self.emit(.{ .op = .load_const, .a = c_zero }, expr);
    _ = try self.emit(.{ .op = .le, .a = 2 }, expr);
    const j_f1 = try self.emit_op(.jmp_true, expr);
    var t_jmps: [5]u32 = undefined;
    for ([_]u16{ 1, 2, 4, 8 }, 0..) |pv, idx| {
        t_jmps[idx] = (try emit_eq_small_jmp(self, t.slot, pv, true, expr)) orelse {
            self.aborted = true;
            return;
        };
    }
    _ = try self.emit_loc(.load_local, t.slot, expr);
    _ = try self.emit(.{ .op = .load_const, .a = c_hi }, expr);
    _ = try self.emit(.{ .op = .in_set, .a = 2 }, expr);
    t_jmps[4] = try self.emit_op(.jmp_true, expr);
    _ = try self.emit_loc(.load_local, t.slot, expr);
    _ = try self.emit(.{ .op = .load_const, .a = c_30 }, expr);
    _ = try self.emit(.{ .op = .le, .a = 2 }, expr);
    const j_f2 = try self.emit_op(.jmp_true, expr);
    _ = try self.emit(.{ .op = .case_fail }, expr);
    self.patch_a(j_f1);
    self.patch_a(j_f2);
    _ = try self.emit(.{ .op = .load_const, .a = c_false }, expr);
    const j_done = try self.emit_op(.jmp, expr);
    for (t_jmps) |jp| self.patch_a(jp);
    _ = try self.emit(.{ .op = .load_const, .a = c_true }, expr);
    self.patch_a(j_done);
    self.release_locals(@intCast(t.aux1));
    _ = self.tasks.pop();
}

const DyadicRecConsts = struct {
    one: u16,
    half: u16,
    q1: u16,
    q3: u16,
    e1: u16,
    e3: u16,
    e5: u16,
    e7: u16,
};

fn intern_common_dyadics(
    self: *Compiler,
    den_s: StrId,
    num_s: StrId,
) error{OutOfMemory}!?DyadicRecConsts {
    assert(den_s != num_s);
    assert(self.pool.consistent());
    return .{
        .one = (try intern_dyadic_rec(self, den_s, num_s, 1, 1)) orelse return null,
        .half = (try intern_dyadic_rec(self, den_s, num_s, 1, 2)) orelse return null,
        .q1 = (try intern_dyadic_rec(self, den_s, num_s, 1, 4)) orelse return null,
        .q3 = (try intern_dyadic_rec(self, den_s, num_s, 3, 4)) orelse return null,
        .e1 = (try intern_dyadic_rec(self, den_s, num_s, 1, 8)) orelse return null,
        .e3 = (try intern_dyadic_rec(self, den_s, num_s, 3, 8)) orelse return null,
        .e5 = (try intern_dyadic_rec(self, den_s, num_s, 5, 8)) orelse return null,
        .e7 = (try intern_dyadic_rec(self, den_s, num_s, 7, 8)) orelse return null,
    };
}

const DyadicDispatch = struct {
    push_jmps: [8]u32 = undefined,
    n_push: usize = 0,
    fb_jmps: [8]u32 = undefined,
    n_fb: usize = 0,
    j_skip: ?u32 = null,
};

fn emit_num_case(
    self: *Compiler,
    n_slot: u16,
    nums: []const u16,
    consts: []const u16,
    dp: *DyadicDispatch,
    expr: ExprId,
) error{OutOfMemory}!bool {
    assert(nums.len == consts.len);
    assert(nums.len > 0);
    for (nums, consts, 0..) |nv, cv, idx| {
        const j_miss = (try emit_eq_small_jmp(self, n_slot, nv, false, expr)) orelse return false;
        _ = try self.emit(.{ .op = .load_const, .a = cv }, expr);
        dp.push_jmps[dp.n_push] = try self.emit_op(.jmp, expr);
        dp.n_push += 1;
        if (idx + 1 < nums.len) {
            self.patch_a(j_miss);
        } else {
            dp.fb_jmps[dp.n_fb] = j_miss;
            dp.n_fb += 1;
        }
    }
    return true;
}

fn emit_dyadic_den_cases(
    self: *Compiler,
    d_slot: u16,
    n_slot: u16,
    skip_zero: bool,
    cs: DyadicRecConsts,
    dp: *DyadicDispatch,
    expr: ExprId,
) error{OutOfMemory}!bool {
    assert(d_slot != n_slot);
    assert(expr < self.ir().tags.len);
    const j_not1 = (try emit_eq_small_jmp(self, d_slot, 1, false, expr)) orelse return false;
    if (skip_zero) {
        dp.j_skip = (try emit_eq_small_jmp(self, n_slot, 0, true, expr)) orelse return false;
    }
    if (!try emit_num_case(self, n_slot, &.{1}, &.{cs.one}, dp, expr)) return false;
    self.patch_a(j_not1);
    const j_not2 = (try emit_eq_small_jmp(self, d_slot, 2, false, expr)) orelse return false;
    if (!try emit_num_case(self, n_slot, &.{1}, &.{cs.half}, dp, expr)) return false;
    self.patch_a(j_not2);
    const j_not4 = (try emit_eq_small_jmp(self, d_slot, 4, false, expr)) orelse return false;
    if (!try emit_num_case(self, n_slot, &.{ 1, 3 }, &.{ cs.q1, cs.q3 }, dp, expr)) return false;
    self.patch_a(j_not4);
    const j_not8 = (try emit_eq_small_jmp(self, d_slot, 8, false, expr)) orelse return false;
    dp.fb_jmps[dp.n_fb] = j_not8;
    dp.n_fb += 1;
    const n8 = [_]u16{ 1, 3, 5, 7 };
    const c8 = [_]u16{ cs.e1, cs.e3, cs.e5, cs.e7 };
    return emit_num_case(self, n_slot, &n8, &c8, dp, expr);
}

/// Emits one loop body iteration pushing `var[k]` into `build_buf(4)` using JIT-inlined
/// `load_cur_var_idx1_field(.den/.num)` without materializing records for common dyadics.
pub fn try_emit_dyadic_var_fold_elem(
    self: *Compiler,
    vi: u16,
    k_slot: u16,
    d_slot: u16,
    n_slot: u16,
    skip_zero: bool,
    expr: ExprId,
) error{OutOfMemory}!bool {
    assert(vi < max_mask_vars);
    assert(expr < self.ir().tags.len);
    const den_s = self.strings.lookup("den") orelse return false;
    const num_s = self.strings.lookup("num") orelse return false;
    if (!self.fixed_fcn_rec_vars[vi].is_dyadic_shape(den_s, num_s)) return false;
    const den_fi = (try self.intern_field(den_s)) orelse return false;
    const num_fi = (try self.intern_field(num_s)) orelse return false;
    const cs = (try intern_common_dyadics(self, den_s, num_s)) orelse return false;
    const saved_len = self.code.items.len;
    _ = try self.emit_loc(.load_local, k_slot, expr);
    _ = try self.emit(.{ .op = .load_cur_var_idx1_field, .a = vi, .b = den_fi }, expr);
    _ = try self.emit_loc(.store_local, d_slot, expr);
    _ = try self.emit_loc(.load_local, k_slot, expr);
    _ = try self.emit(.{ .op = .load_cur_var_idx1_field, .a = vi, .b = num_fi }, expr);
    _ = try self.emit_loc(.store_local, n_slot, expr);
    var dp: DyadicDispatch = .{};
    if (!try emit_dyadic_den_cases(self, d_slot, n_slot, skip_zero, cs, &dp, expr)) {
        self.code.shrinkRetainingCapacity(saved_len);
        self.spans.shrinkRetainingCapacity(saved_len);
        return false;
    }
    for (dp.fb_jmps[0..dp.n_fb]) |jp| self.patch_a(jp);
    _ = try self.emit_loc(.load_local, k_slot, expr);
    _ = try self.emit(.{ .op = .load_cur_var_idx1, .flags = 0, .a = vi }, expr);
    for (dp.push_jmps[0..dp.n_push]) |jp| self.patch_a(jp);
    _ = try self.emit(.{ .op = .build_push_val, .flags = 4 }, expr);
    if (dp.j_skip) |js| self.patch_a(js);
    return true;
}

pub fn try_compile_dyadic_add_fused(
    self: *Compiler,
    ti: usize,
    a0: ExprId,
    a1: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(a0 < ci.tags.len);
    const t = self.tasks.items[ti];
    if (t.primed) return false;
    const fm = match_dyadic_fold_fcn(self, a0) orelse return false;
    const vi = self.as_cur_var_id_bound(fm.col, t.bind_limit) orelse return false;
    if (vi >= max_mask_vars) return false;
    if (!try is_dyadic_zero(self, fm.base)) return false;
    var rhs = a1;
    var rhs_bl = t.bind_limit;
    var hops: u8 = 0;
    while (hops < 4 and ci.tags[rhs] == .local_ref) : (hops += 1) {
        const sym = ci.a[rhs];
        if (ci.syms[sym].nxt_phase_lost) return false;
        const lb = self.lookup_bind(sym, rhs_bl) orelse return false;
        if (lb.kind != .thunk) return false;
        rhs = lb.expr;
        rhs_bl = lb.bind_base;
    }
    return @import("general_ir_comp_recfold.zig").try_compile_dyadic_sum_with_prefix(
        self,
        ti,
        rhs,
        rhs_bl,
        @intCast(vi),
        fm.col,
    );
}

pub fn check_inv_matrix(
    gpa: std.mem.Allocator,
    loaded: bool,
    tla: []const u8,
    cfg: []const u8,
    want_err: []const bool,
    check_clause_idx: ?usize,
) !void {
    const testing = std.testing;
    const tc = @import("general_ir_tests_common.zig");
    const ts = @import("test_support.zig");
    assert(tla.len > 0);
    assert(want_err.len > 0);
    var tm: ts.TestModel = undefined;
    if (loaded) {
        try tm.init_loaded_in_place(gpa, tla, cfg);
    } else {
        try tm.init_in_place(gpa, tla, cfg);
    }
    defer tm.deinit(gpa);
    const env = &tm.env;
    var inits = try tc.load_init_rows(gpa, env);
    defer inits.deinit(gpa);
    const row = inits.items[0..env.var_count()];
    var vm_int: general_ir.VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var vm_jit: general_ir.VmExec = .{};
    defer vm_jit.deinit(gpa);
    for (want_err, 0..) |is_err, i| {
        const entry = env.compiled.invariants[i].entry;
        try testing.expect(entry != ir_types.invalid_pc);
        if (is_err) {
            try testing.expectError(
                error.EvalFailed,
                env.eval_pred(env.invariants.items[i], row, null),
            );
            try tc.expect_bool(&vm_int, env, entry, row, .eval_failed);
            try tc.expect_bool(&vm_jit, env, entry, row, .eval_failed);
        } else {
            const ast_b = try env.eval_pred(env.invariants.items[i], row, null);
            try tc.expect_bool(&vm_int, env, entry, row, .{ .ok = ast_b });
            try tc.expect_bool(&vm_jit, env, entry, row, .{ .ok = ast_b });
        }
    }
    if (check_clause_idx) |ci_idx| {
        const inv = env.compiled.invariants[ci_idx];
        try testing.expectEqual(@as(u16, 1), inv.clause_len);
        try testing.expectEqual(
            ir_types.ClauseKind.forall_fcn1,
            env.compiled.inv_clauses[inv.clause_start].kind,
        );
    }
}

test "T1661: dyadic FoldFunction, IsDyadicRational, fused Add+Sum, and arity-1 fallback" {
    const testing = std.testing;
    const tla =
        \\---- MODULE T1661Dyadic ----
        \\EXTENDS Naturals, DyadicRationals, Sequences, Functions
        \\CONSTANT M
        \\VARIABLES weight, msgs
        \\RECURSIVE Sum(_, _)
        \\Sum(f, s) == IF s = {} THEN Zero ELSE LET p == CHOOSE p \in s : TRUE IN
        \\  Add(FoldFunction(Add, Zero, f[p]), Sum(f, s \ {p}))
        \\Init ==
        \\  /\ weight = [p \in {1, 2, 3, 4} |->
        \\      IF p = 1 THEN Zero ELSE IF p = 2 THEN Half(One)
        \\      ELSE IF p = 3 THEN [num |-> 3, den |-> 8] ELSE [num |-> 1, den |-> 16]]
        \\  /\ msgs = [p \in {1, 2, 3, 4} |->
        \\      IF p = 1 THEN <<[num |-> 1, den |-> 16]>> ELSE <<>>]
        \\Next ==
        \\  \/ /\ weight' = [weight EXCEPT ![1] = Half(weight[1])] /\ UNCHANGED msgs
        \\  \/ /\ weight' = [weight EXCEPT ![2] = Add(@, Zero)] /\ UNCHANGED msgs
        \\  \/ UNCHANGED <<weight, msgs>>
        \\InvFused ==
        \\  LET s == Sum(msgs, {1, 2, 3, 4}) IN Add(FoldFunction(Add, Zero, weight), s) = One
        \\InvEmptyBase == FoldFunction(Add, 42, <<>>) = 42
        \\InvNonCanon == FoldFunction(Add, Zero, <<[num |-> 2, den |-> 4]>>) = Half(One)
        \\InvIsDyadic ==
        \\  /\ IsDyadicRational([num |-> 0, den |-> 1]) /\ IsDyadicRational([den |-> 1])
        \\  /\ IsDyadicRational([num |-> 1, den |-> 2]) /\ IsDyadicRational([num |-> 1, den |-> 4])
        \\  /\ IsDyadicRational([num |-> 1, den |-> 8]) /\ IsDyadicRational([num |-> 1, den |-> 16])
        \\  /\ IsDyadicRational([num |-> 1, den |-> 1073741824])
        \\  /\ ~IsDyadicRational([num |-> 1, den |-> 0])
        \\  /\ ~IsDyadicRational([num |-> 1, den |-> -2])
        \\  /\ ~IsDyadicRational([num |-> 1, den |-> 3])
        \\  /\ ~IsDyadicRational([num |-> 1, den |-> 30])
        \\InvNested ==
        \\  \A p \in {1, 2, 3, 4} : \A i \in 1..Len(msgs[p]) : IsDyadicRational(msgs[p][i])
        \\InvErrOv == IsDyadicRational([num |-> 1, den |-> 31])
        \\InvErrStr == IsDyadicRational([num |-> 1, den |-> "x"])
        \\InvErrMv == IsDyadicRational([num |-> 1, den |-> M])
        \\InvErrNonRec == IsDyadicRational(42)
        \\InvErrNonFcn == FoldFunction(Add, Zero, 42) = Zero
        \\InvErrNonDyad == FoldFunction(Add, Zero, <<42>>) = Zero
        \\InvErrAddOv == FoldFunction(Add, Zero, <<[num |-> 2147483647, den |-> 1], One>>) = Zero
        \\====
    ;
    const cfg =
        \\CONSTANT M = M
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvFused
        \\INVARIANT InvEmptyBase
        \\INVARIANT InvNonCanon
        \\INVARIANT InvIsDyadic
        \\INVARIANT InvNested
        \\INVARIANT InvErrOv
        \\INVARIANT InvErrStr
        \\INVARIANT InvErrMv
        \\INVARIANT InvErrNonRec
        \\INVARIANT InvErrNonFcn
        \\INVARIANT InvErrNonDyad
        \\INVARIANT InvErrAddOv
    ;
    const want = [_]bool{
        false, false, false, false, false, true, true, true, true, true, true, true,
    };
    try check_inv_matrix(testing.allocator, true, tla, cfg, &want, 4);
}
