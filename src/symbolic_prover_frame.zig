//! Sound scalar and per-element frame-axiom extraction over CoreIR for `--prove`.
//!
//! Computes an under-approximation of `(action, var, elem)` slots guaranteed to satisfy
//! `nxt[v][j] == prev[v][j]` whenever `action(prev, nxt)` holds, then emits the implied
//! frame clauses `(prev[v][j] == nxt[v][j]) \/ (\/_{a in writers} act_a)` at each unrolled
//! transition step so CDCL propagates unchanged state across wide action disjunctions.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Prover = @import("symbolic_prover.zig").Prover;
const SymValId = @import("symbolic_types.zig").SymValId;
const ExprId = core_ir.ExprId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const SymError = schema_mod.SymError;

const max_vars: usize = 64;
const max_elems: usize = 64;

pub const VarMasks = [max_vars]u64;

pub const FramePlan = struct {
    n_vars: usize = 0,
    n_actions: usize = 0,
    /// Per-action `[max_vars]u64`: for composite vars (`len <= 64`), bit `j` is set iff the
    /// action guarantees `nxt[v][j] == prev[v][j]`; for scalar/other vars, bit 0 is set iff
    /// the action guarantees `nxt[v] == prev[v]`.
    unchanged: []VarMasks = &.{},

    pub fn deinit(self: *FramePlan, gpa: std.mem.Allocator) void {
        assert(self.n_vars <= max_vars);
        assert(self.unchanged.len == self.n_actions);
        if (self.unchanged.len > 0) gpa.free(self.unchanged);
        self.* = .{};
    }

    pub fn build(self: *Prover) SymError!FramePlan {
        assert(self.rt.ready);
        assert(self.var_schemas.len == self.rt.model.var_count);
        const n_vars: usize = self.rt.model.var_count;
        const n_acts: usize = self.rt.groups.actions.len;
        if (n_vars == 0 or n_vars > max_vars or n_acts == 0) return .{};
        const tbl = try self.gpa.alloc(VarMasks, n_acts);
        errdefer self.gpa.free(tbl);
        for (self.rt.groups.actions, 0..) |act, ai| {
            tbl[ai] = try analyze_action_unchanged(self, act);
        }
        return .{ .n_vars = n_vars, .n_actions = n_acts, .unchanged = tbl };
    }
};

fn full_var_mask(self: *const Prover, vi: usize) u64 {
    assert(vi < self.var_schemas.len);
    assert(self.schemas.nodes.items.len > 0);
    const sn = self.schemas.nodes.items[self.var_schemas[vi]];
    return switch (sn.kind) {
        .tuple, .record, .fcn => if (sn.len > 0 and sn.len <= max_elems)
            if (sn.len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(sn.len)) - 1
        else
            1,
        else => 1,
    };
}

const FrameTaskKind = enum(u8) { eval, combine_and, combine_or, pop_binds };
const FrameTask = struct {
    kind: FrameTaskKind,
    expr: ExprId = invalid,
    count: u32 = 0,
    bind_len: u32 = 0,
    def_depth: u16 = 0,
};

const Analyzer = struct {
    prover: *Prover,
    binds: std.ArrayList(core_eval.InitBind) = .empty,
    tasks: std.ArrayList(FrameTask) = .empty,
    results: std.ArrayList(VarMasks) = .empty,

    fn deinit(self: *Analyzer) void {
        assert(self.prover.rt.ready);
        assert(self.binds.items.len <= 2048);
        self.binds.deinit(self.prover.gpa);
        self.tasks.deinit(self.prover.gpa);
        self.results.deinit(self.prover.gpa);
    }

    fn eval_const(self: *Analyzer, expr: ExprId) SymError!?ValueId {
        assert(expr < self.prover.rt.model.ir.tags.len);
        assert(self.prover.rt.pool != null);
        const out = core_eval.eval_expr_with_binds(
            self.prover.gpa,
            &self.prover.rt.model,
            self.prover.rt.pool.?,
            &self.prover.rt.std_ctx,
            expr,
            null,
            null,
            self.binds.items,
            .{ .step_budget = 256 },
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.MayErrorSoundnessViolation => return null,
        };
        return switch (out) {
            .ok => |v| v,
            .err => null,
        };
    }

    fn step_eval(self: *Analyzer, t: FrameTask) SymError!void {
        const ir = &self.prover.rt.model.ir;
        assert(t.expr < ir.tags.len);
        assert(t.kind == .eval);
        const gpa = self.prover.gpa;
        switch (ir.tags[t.expr]) {
            .op => try self.step_op(t),
            .let_bind => {
                const saved: u32 = @intCast(self.binds.items.len);
                if (try self.eval_const(ir.b[t.expr])) |cv| {
                    try self.binds.append(gpa, .{ .sym = ir.a[t.expr], .val = cv });
                    try self.tasks.append(gpa, .{ .kind = .pop_binds, .bind_len = saved });
                }
                try self.tasks.append(gpa, .{
                    .kind = .eval,
                    .expr = ir.c[t.expr],
                    .def_depth = t.def_depth,
                });
            },
            .if_expr => {
                try self.tasks.append(gpa, .{ .kind = .combine_or, .count = 2 });
                try self.tasks.append(gpa, .{
                    .kind = .eval,
                    .expr = ir.c[t.expr],
                    .def_depth = t.def_depth,
                });
                try self.tasks.append(gpa, .{
                    .kind = .eval,
                    .expr = ir.b[t.expr],
                    .def_depth = t.def_depth,
                });
            },
            .op_call => try self.step_op_call(t),
            .quant_ex => try self.tasks.append(gpa, .{
                .kind = .eval,
                .expr = ir.c[t.expr],
                .def_depth = t.def_depth,
            }),
            else => try self.results.append(gpa, @splat(0)),
        }
    }

    fn step_op(self: *Analyzer, t: FrameTask) SymError!void {
        const ir = &self.prover.rt.model.ir;
        assert(ir.tags[t.expr] == .op);
        assert(t.expr < ir.tags.len);
        const gpa = self.prover.gpa;
        const op = ir.op_of(t.expr);
        const args = ir.ids_slice(ir.b[t.expr], ir.c[t.expr]);
        if ((op == .and_ or op == .or_) and args.len > 0) {
            const ckind: FrameTaskKind = if (op == .and_) .combine_and else .combine_or;
            try self.tasks.append(gpa, .{ .kind = ckind, .count = @intCast(args.len) });
            var i: usize = args.len;
            while (i > 0) {
                i -= 1;
                try self.tasks.append(gpa, .{
                    .kind = .eval,
                    .expr = args[i],
                    .def_depth = t.def_depth,
                });
            }
            return;
        }
        var out: VarMasks = @splat(0);
        if (op == .eq and args.len == 2) {
            try self.extract_eq_unchanged(args[0], args[1], &out);
            try self.extract_eq_unchanged(args[1], args[0], &out);
        }
        try self.results.append(gpa, out);
    }

    fn step_op_call(self: *Analyzer, t: FrameTask) SymError!void {
        const model = &self.prover.rt.model;
        const ir = &model.ir;
        assert(ir.tags[t.expr] == .op_call);
        assert(t.expr < ir.tags.len);
        const gpa = self.prover.gpa;
        const si = ir.syms[ir.a[t.expr]];
        if (t.def_depth >= 12 or si.def_idx >= model.defs.len) {
            try self.results.append(gpa, @splat(0));
            return;
        }
        const def = model.defs[si.def_idx];
        const params = ir.syms_slice(def.params.start, def.params.len);
        const args = ir.ids_slice(ir.b[t.expr], ir.c[t.expr]);
        if (def.is_recursive or def.impure or params.len != args.len) {
            try self.results.append(gpa, @splat(0));
            return;
        }
        const saved: u32 = @intCast(self.binds.items.len);
        var pushed = false;
        for (params, args) |psym, aexpr| {
            if (try self.eval_const(aexpr)) |cv| {
                try self.binds.append(gpa, .{ .sym = psym, .val = cv });
                pushed = true;
            }
        }
        if (pushed) try self.tasks.append(gpa, .{ .kind = .pop_binds, .bind_len = saved });
        try self.tasks.append(gpa, .{
            .kind = .eval,
            .expr = def.body,
            .def_depth = t.def_depth + 1,
        });
    }

    fn extract_eq_unchanged(
        self: *Analyzer,
        lhs: ExprId,
        rhs: ExprId,
        out: *VarMasks,
    ) SymError!void {
        const ir = &self.prover.rt.model.ir;
        assert(lhs < ir.tags.len);
        assert(rhs < ir.tags.len);
        if (ir.tags[lhs] != .state_var or ir.b[lhs] != 1 or ir.c[lhs] != 0) return;
        const vi: usize = ir.a[lhs];
        if (vi >= self.prover.rt.model.var_count or vi >= max_vars) return;
        if (ir.tags[rhs] == .state_var and ir.b[rhs] == 0 and ir.a[rhs] == vi) {
            out[vi] |= full_var_mask(self.prover, vi);
            return;
        }
        if (ir.tags[rhs] != .except_one) return;
        const sn = self.prover.schemas.nodes.items[self.prover.var_schemas[vi]];
        if (sn.len == 0 or sn.len > max_elems) return;
        if (sn.kind != .tuple and sn.kind != .record and sn.kind != .fcn) return;
        var touched: u64 = 0;
        var cur = rhs;
        var hops: u32 = 0;
        while (ir.tags[cur] == .except_one) : (hops += 1) {
            if (hops >= 32) return;
            const es = ir.except_steps[ir.a[cur]];
            const idx = (try self.match_schema_key(sn, es.is_field, es.key_or_field)) orelse return;
            touched |= @as(u64, 1) << @intCast(idx);
            cur = es.base;
        }
        if (ir.tags[cur] == .state_var and ir.b[cur] == 0 and ir.a[cur] == vi) {
            out[vi] |= full_var_mask(self.prover, vi) & ~touched;
        }
    }

    fn match_schema_key(
        self: *Analyzer,
        sn: schema_mod.SchemaNode,
        is_field: bool,
        key_or_field: u32,
    ) SymError!?usize {
        assert(sn.len > 0);
        assert(sn.len <= max_elems);
        const schemas = &self.prover.schemas;
        if (is_field) {
            if (sn.kind != .record) return null;
            for (schemas.fields.items[sn.start..][0..sn.len], 0..) |fld, j| {
                if (fld.name == key_or_field) return j;
            }
            return null;
        }
        const kv = (try self.eval_const(key_or_field)) orelse return null;
        const pool = self.prover.rt.pool.?;
        return switch (sn.kind) {
            .tuple => blk: {
                if (pool.tag(kv) != .int_v) break :blk null;
                const iv = pool.int_of(kv);
                if (iv < 1 or iv > @as(i64, @intCast(sn.len))) break :blk null;
                break :blk @intCast(iv - 1);
            },
            .record => blk: {
                if (pool.tag(kv) != .str_v) break :blk null;
                const sid = pool.str_of(kv);
                for (schemas.fields.items[sn.start..][0..sn.len], 0..) |fld, j| {
                    if (fld.name == sid) break :blk j;
                }
                break :blk null;
            },
            .fcn => blk: {
                for (schemas.keys.items[sn.start..][0..sn.len], 0..) |dk, j| {
                    const eq = dk == kv or (pool.value_eq(dk, kv) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => false,
                    });
                    if (eq) break :blk j;
                }
                break :blk null;
            },
            else => null,
        };
    }
};

fn combine_masks(results: *std.ArrayList(VarMasks), count: u32, is_and: bool) void {
    assert(count >= 1);
    assert(results.items.len >= count);
    const base = results.items.len - count;
    var acc = results.items[base];
    for (results.items[base + 1 ..]) |m| {
        for (0..max_vars) |vi| {
            acc[vi] = if (is_and) (acc[vi] | m[vi]) else (acc[vi] & m[vi]);
        }
    }
    results.items.len = base + 1;
    results.items[base] = acc;
}

fn analyze_action_unchanged(self: *Prover, act: core_ir.PinsGroup) SymError!VarMasks {
    assert(self.rt.ready);
    assert(act.root < self.rt.model.ir.tags.len);
    var ana: Analyzer = .{ .prover = self };
    defer ana.deinit();
    try ana.tasks.append(self.gpa, .{ .kind = .eval, .expr = act.root });
    var steps: u32 = 0;
    while (ana.tasks.pop()) |t| : (steps += 1) {
        if (steps >= 4096) return copy_mask_fallback(self, act.copy_mask);
        switch (t.kind) {
            .eval => try ana.step_eval(t),
            .combine_and => combine_masks(&ana.results, t.count, true),
            .combine_or => combine_masks(&ana.results, t.count, false),
            .pop_binds => ana.binds.items.len = t.bind_len,
        }
    }
    var out = if (ana.results.items.len == 1) ana.results.items[0] else @as(VarMasks, @splat(0));
    const fb = copy_mask_fallback(self, act.copy_mask);
    for (0..self.rt.model.var_count) |vi| out[vi] |= fb[vi];
    return out;
}

fn copy_mask_fallback(self: *const Prover, copy_mask: u64) VarMasks {
    assert(self.rt.ready);
    assert(self.rt.model.var_count <= max_vars);
    var out: VarMasks = @splat(0);
    for (0..self.rt.model.var_count) |vi| {
        if ((copy_mask & (@as(u64, 1) << @intCast(vi))) != 0) {
            out[vi] = full_var_mask(self, vi);
        }
    }
    return out;
}

fn elem_sym_val(low: *const Lowerer, sv: SymValId, j: usize) ?SymValId {
    assert(sv < low.vals.items.len);
    assert(j < max_elems);
    return switch (low.vals.items[sv]) {
        .tuple_v => |r| if (j < r.len) low.val_ids.items[r.start + j] else null,
        .record_v => |r| if (j < r.len) low.fields.items[r.start + j].val else null,
        .fcn_v => |r| if (j < r.len) low.fcn_entries.items[r.start + j].val else null,
        else => null,
    };
}

fn emit_slot_frame(
    gpa: std.mem.Allocator,
    low: *Lowerer,
    va: SymValId,
    vb: SymValId,
    plan: *const FramePlan,
    vi: usize,
    bit: u64,
    act_lits: []const smt.Lit,
    writers: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(vi < plan.n_vars);
    assert(act_lits.len == plan.n_actions);
    writers.clearRetainingCapacity();
    for (0..plan.n_actions) |ai| {
        if ((plan.unchanged[ai][vi] & bit) == 0) {
            try writers.append(gpa, act_lits[ai]);
        }
    }
    if (writers.items.len >= plan.n_actions) return;
    const eq = try low.encode_eq(va, vb);
    if (writers.items.len == 0) {
        try low.solver.assert_lit(eq);
        return;
    }
    try writers.append(gpa, eq);
    try low.solver.assert_lit(try low.solver.mk_or(writers.items));
}

/// Emits sound per-variable and per-element frame clauses for transition `prev -> nxt`.
pub fn emit_frame_axioms(
    self: *const Prover,
    plan: *const FramePlan,
    low: *Lowerer,
    prev: []const SymValId,
    nxt: []const SymValId,
    act_lits: []const smt.Lit,
) SymError!void {
    assert(prev.len == self.rt.model.var_count);
    assert(nxt.len == prev.len);
    if (plan.n_vars == 0 or plan.n_actions != act_lits.len) return;
    var writers: std.ArrayList(smt.Lit) = .empty;
    defer writers.deinit(self.gpa);
    for (0..plan.n_vars) |vi| {
        const sn = self.schemas.nodes.items[self.var_schemas[vi]];
        const is_comp = (sn.kind == .tuple or sn.kind == .record or sn.kind == .fcn) and
            sn.len > 0 and sn.len <= max_elems;
        if (!is_comp) {
            try emit_slot_frame(
                self.gpa,
                low,
                prev[vi],
                nxt[vi],
                plan,
                vi,
                1,
                act_lits,
                &writers,
            );
            continue;
        }
        for (0..sn.len) |j| {
            const pa = elem_sym_val(low, prev[vi], j) orelse continue;
            const pb = elem_sym_val(low, nxt[vi], j) orelse continue;
            const bit = @as(u64, 1) << @intCast(j);
            try emit_slot_frame(self.gpa, low, pa, pb, plan, vi, bit, act_lits, &writers);
        }
    }
}

const prover_types = @import("symbolic_prover_types.zig");

fn expect_t1644_prove(
    tla_src: []const u8,
    expected_triage: prover_types.CtiTriage,
    expected_depth: ?u32,
    expect_exact_unreach: bool,
) !void {
    const testing = std.testing;
    const test_support = @import("test_support.zig");
    const eval = @import("eval.zig");
    const sym = @import("symbolic.zig");
    assert(tla_src.len > 0);
    assert(expected_depth == null or expected_triage == .reachable_bug);
    var spec: test_support.ParsedSpec = undefined;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try spec.init_loaded_in_place(testing.allocator, tla_src, cfg);
    defer spec.deinit(testing.allocator);
    var env: eval.ModelEnv = undefined;
    try eval.ModelEnv.init_in_place_symbolic(
        &env,
        testing.allocator,
        &spec.strings,
        &spec.store,
        spec.root,
        &spec.cfg,
        null,
        testing.io,
        null,
    );
    defer env.deinit();
    var res = try sym.prove_model(testing.allocator, &env, .{ .triage_depth = 8 });
    defer res.deinit(testing.allocator);
    try testing.expectEqual(expected_triage, res.triage);
    if (expected_depth) |d| {
        try testing.expect(res.cti != null);
        try testing.expectEqual(@as(?u32, d), res.cti.?.reach_depth);
    }
    if (expect_exact_unreach) {
        try testing.expect(res.cti != null);
        try testing.expect(res.cti.?.unreachable_exact);
    }
}

test "prove T1644: concrete Init CTI catches depth-0 bug immediately" {
    const tla =
        \\---- MODULE T1644Depth0 ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x' = x + 1 /\ y' = y
        \\Inv == x < 1
        \\====
    ;
    try expect_t1644_prove(tla, .reachable_bug, 0, false);
}

test "prove T1644: Garden-of-Eden exact unreachability excludes self-loop-only CTI" {
    const tla =
        \\---- MODULE T1644Goe ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Inc == x < 2 /\ x' = x + 1 /\ y' = y
        \\Stutter == x' = x /\ y' = y
        \\Bug == y = 1 /\ x' = 10 /\ y' = 1
        \\Next == Inc \/ Stutter \/ Bug
        \\Inv == x < 5
        \\====
    ;
    try expect_t1644_prove(tla, .unreachable_strengthen_inv, null, true);
}

test "prove T1644: bidirectional triage finds depth-4 bug with function EXCEPT frame axioms" {
    const tla =
        \\---- MODULE T1644BidirBug ----
        \\EXTENDS Integers
        \\VARIABLES f, step
        \\Init == f = [i \in 1..3 |-> 0] /\ step = 0
        \\Bump(i) == /\ step < 5
        \\           /\ f' = [f EXCEPT ![i] = @ + 1]
        \\           /\ step' = step + 1
        \\Next == \E i \in 1..3 : Bump(i)
        \\Inv == f[1] < 4
        \\====
    ;
    try expect_t1644_prove(tla, .reachable_bug, 3, false);
}

test "prove T1644: read/write-disjoint action pruning preserves soundness" {
    const tmpl =
        \\---- MODULE T1644Disjoint ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a = 0 /\ b = 0
        \\ActA == a < 2 /\ a' = a + 1 /\ b' = b
        \\ActB == b < {d} /\ b' = b + 1 /\ a' = a
        \\Next == ActA \/ ActB
        \\Inv == a <= 2 /\ b <= 3
        \\====
    ;
    try expect_t1644_prove(std.fmt.comptimePrint(tmpl, .{3}), .proved, null, false);
    try expect_t1644_prove(std.fmt.comptimePrint(tmpl, .{4}), .reachable_bug, null, false);
}
