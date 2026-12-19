//! Unit and proof tests for `symbolic.zig` (part 1: prove, CTI triage, fuzz helpers).

const std = @import("std");
const assert = std.debug.assert;
const sym = @import("symbolic.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = @import("eval.zig").ModelEnv;
const CtiTriage = sym.CtiTriage;
const ProveOptions = sym.ProveOptions;
const ProveResult = sym.ProveResult;
const VarBinding = sym.VarBinding;
const prove_model = sym.prove_model;
const run_symbolic = sym.run_symbolic;

const testing = std.testing;

/// A loaded spec plus its symbolic-setup `ModelEnv` (pinned: `env` points into `spec`).
pub const TestHarness = struct {
    spec: test_support.ParsedSpec,
    env: ModelEnv,

    pub fn init_in_place(
        self: *TestHarness,
        gpa: Allocator,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        assert(cfg_src.len > 0);
        try self.spec.init_loaded_in_place(gpa, tla_src, cfg_src);
        errdefer self.spec.deinit(gpa);
        try ModelEnv.init_in_place_symbolic(
            &self.env,
            gpa,
            &self.spec.strings,
            &self.spec.store,
            self.spec.root,
            &self.spec.cfg,
            null,
            testing.io,
            null,
        );
    }

    pub fn deinit(self: *TestHarness, gpa: Allocator) void {
        assert(self.env.frozen);
        assert(self.spec.store.modules.items.len > 0);
        self.env.deinit();
        self.spec.deinit(gpa);
    }
};

pub fn test_prove(tla: []const u8, cfg: []const u8, opts: ProveOptions) !ProveResult {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    assert(opts.triage_depth <= 1024);
    var h: TestHarness = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);
    return prove_model(testing.allocator, &h.env, opts);
}

pub fn test_symbolic(
    tla: []const u8,
    cfg: []const u8,
    opts: types.CheckOptions,
) !types.CheckResult {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    assert(opts.symbolic);
    var h: TestHarness = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);
    return run_symbolic(testing.allocator, &h.env, opts);
}

const ExplicitOracle = struct {
    init_violated: bool = false,
    any_violated: bool = false,
    exhausted: bool = false,
    states: std.ArrayList(ValueId) = .empty,
    depths: std.ArrayList(u32) = .empty,
    var_count: usize = 0,

    fn deinit(self: *ExplicitOracle, gpa: Allocator) void {
        assert(self.states.items.len == self.depths.items.len * self.var_count);
        assert(self.depths.items.len <= 4096);
        self.states.deinit(gpa);
        self.depths.deinit(gpa);
    }

    fn find_state_depth(
        self: *const ExplicitOracle,
        env: *ModelEnv,
        row: []const ValueId,
    ) error{OutOfMemory}!?u32 {
        assert(row.len == self.var_count);
        assert(self.var_count > 0);
        const n = self.var_count;
        for (self.depths.items, 0..) |dp, si| {
            const st = self.states.items[si * n .. (si + 1) * n];
            var eq = true;
            for (st, row) |a, b| {
                const same = a == b or (env.pool.value_eq(a, b) catch |e| switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => false,
                });
                if (!same) {
                    eq = false;
                    break;
                }
            }
            if (eq) return dp;
        }
        return null;
    }

    fn match_formatted_depth(
        self: *const ExplicitOracle,
        gpa: Allocator,
        env: *ModelEnv,
        bindings: []const VarBinding,
    ) !?u32 {
        assert(bindings.len == self.var_count);
        assert(self.var_count > 0);
        const n = self.var_count;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        for (self.depths.items, 0..) |dp, si| {
            const st = self.states.items[si * n .. (si + 1) * n];
            var all_eq = true;
            for (st, bindings) |v, b| {
                buf.clearRetainingCapacity();
                try env.pool.format_value(v, &buf);
                if (!std.mem.eql(u8, buf.items, b.value)) {
                    all_eq = false;
                    break;
                }
            }
            if (all_eq) return dp;
        }
        return null;
    }
};

fn run_explicit_oracle(gpa: Allocator, env: *ModelEnv, max_states: usize) !ExplicitOracle {
    assert(env.frozen);
    assert(env.var_count() > 0);
    assert(max_states <= 4096);
    var out: ExplicitOracle = .{ .var_count = env.var_count() };
    errdefer out.deinit(gpa);
    const n = env.var_count();
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    try env.eval_init(&init_rows);
    const init_cnt = init_rows.items.len / n;
    for (0..init_cnt) |i| {
        const row = try promote_row(gpa, env, init_rows.items[i * n .. (i + 1) * n]);
        defer gpa.free(row);
        if ((try out.find_state_depth(env, row)) != null) continue;
        try out.states.appendSlice(gpa, row);
        try out.depths.append(gpa, 0);
        if (!try oracle_invs_hold(env, row)) {
            out.init_violated = true;
            out.any_violated = true;
        }
    }
    env.reset_scratch();

    var succ_rows: std.ArrayList(ValueId) = .empty;
    defer succ_rows.deinit(gpa);
    var succ_acts: std.ArrayList(u32) = .empty;
    defer succ_acts.deinit(gpa);
    var head: usize = 0;
    while (head < out.depths.items.len) : (head += 1) {
        if (out.depths.items.len >= max_states) return out;
        const cur = try gpa.dupe(ValueId, out.states.items[head * n .. (head + 1) * n]);
        defer gpa.free(cur);
        const cur_d = out.depths.items[head];
        succ_rows.clearRetainingCapacity();
        succ_acts.clearRetainingCapacity();
        try env.eval_next(cur, &succ_rows, &succ_acts);
        const scnt = succ_rows.items.len / n;
        for (0..scnt) |i| {
            const row = try promote_row(gpa, env, succ_rows.items[i * n .. (i + 1) * n]);
            defer gpa.free(row);
            if (!try oracle_invs_hold(env, row)) out.any_violated = true;
            if ((try out.find_state_depth(env, row)) != null) continue;
            if (out.depths.items.len >= max_states) {
                env.reset_scratch();
                return out;
            }
            try out.states.appendSlice(gpa, row);
            try out.depths.append(gpa, cur_d + 1);
        }
        env.reset_scratch();
    }
    out.exhausted = true;
    return out;
}

fn promote_row(gpa: Allocator, env: *ModelEnv, raw: []const ValueId) ![]ValueId {
    assert(raw.len == env.var_count());
    assert(raw.len > 0);
    const out = try gpa.alloc(ValueId, raw.len);
    errdefer gpa.free(out);
    for (raw, 0..) |v, i| out[i] = try env.pool.promote(v);
    return out;
}

fn oracle_invs_hold(env: *ModelEnv, row: []const ValueId) !bool {
    assert(row.len == env.var_count());
    assert(env.invariants.items.len > 0);
    for (env.invariants.items) |inv| {
        const ok = try env.eval_pred(inv, row, null);
        if (!ok) return false;
    }
    return true;
}

test "prove: unbounded integer counter and symbolic parameter N proved inductive" {
    const gpa = testing.allocator;
    const tla_unbounded =
        \\---- MODULE UnboundedCounter ----
        \\EXTENDS Naturals
        \\VARIABLES x, limit
        \\Init == limit \in Nat /\ limit >= 1 /\ x = 0
        \\Inc == x < limit /\ x' = x + 1 /\ UNCHANGED limit
        \\Reset == x = limit /\ x' = 0 /\ UNCHANGED limit
        \\Next == Inc \/ Reset
        \\Inv == x >= 0 /\ x <= limit /\ limit >= 1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var r1 = try test_prove(tla_unbounded, cfg, .{});
    defer r1.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, r1.triage);
    try testing.expect(r1.initiation_proved);
    try testing.expect(r1.consecution_proved);
    try testing.expectEqual(@as(u32, 1), r1.invariants_checked);
    try testing.expect(r1.cti == null);
    const j1 = try r1.format_json(gpa);
    defer gpa.free(j1);
    const p1 = try std.json.parseFromSlice(std.json.Value, gpa, j1, .{});
    defer p1.deinit();
    try testing.expectEqualStrings("proved", p1.value.object.get("triage").?.string);
    try testing.expect(p1.value.object.get("proved").?.bool);

    // Symbolic CONSTANT parameter N constrained by ASSUME (proved for ALL N >= 1!).
    const tla_param =
        \\---- MODULE SymParamN ----
        \\EXTENDS Naturals
        \\CONSTANT N
        \\ASSUME N \in Nat /\ N >= 1
        \\VARIABLE x
        \\Init == x = 0
        \\Step == (x < N /\ x' = x + 1) \/ (x = N /\ x' = 0)
        \\Inv == x >= 0 /\ x <= N
        \\BadInv == x < N
        \\====
    ;
    var r2 = try test_prove(
        tla_param,
        "CONSTANT N = 3\nINIT Init\nNEXT Step\nINVARIANT Inv\n",
        .{ .symbolic_int_consts = &.{"N"} },
    );
    defer r2.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, r2.triage);
    try testing.expect(r2.initiation_proved and r2.consecution_proved);

    // Broken invariant x < N with symbolic parameter N yields concrete CTI with N binding.
    var r3 = try test_prove(
        tla_param,
        "CONSTANT N = 3\nINIT Init\nNEXT Step\nINVARIANT BadInv\n",
        .{ .symbolic_int_consts = &.{"N"}, .triage_depth = 4 },
    );
    defer r3.deinit(gpa);
    try testing.expect(r3.triage == .reachable_bug or r3.triage == .unreachable_strengthen_inv);
    try testing.expect(r3.cti != null);
    try testing.expectEqual(@as(usize, 1), r3.cti.?.param_bindings.len);
    try testing.expectEqualStrings("N", r3.cti.?.param_bindings[0].name);
}

test "prove: initiation violation yields concrete initial-state CTI and valid JSON" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE InitViol ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a = 10 /\ b = -2
        \\Next == a' = a /\ b' = b
        \\InvA == a >= 0
        \\InvB == b >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT InvA\nINVARIANT InvB\n";
    var r = try test_prove(tla, cfg, .{});
    defer r.deinit(gpa);
    try testing.expectEqual(CtiTriage.init_violated, r.triage);
    try testing.expect(!r.initiation_proved);
    try testing.expect(!r.consecution_proved);
    try testing.expectEqual(@as(u32, 2), r.invariants_checked);
    const cti = r.cti.?;
    try testing.expectEqualStrings("InvB", cti.violated_invariant);
    try testing.expectEqual(@as(usize, 2), cti.pre_state.len);
    try testing.expectEqual(@as(usize, 0), cti.post_state.len);
    try testing.expectEqualStrings("10", cti.pre_state[0].value);
    try testing.expectEqualStrings("-2", cti.pre_state[1].value);

    const txt = try r.format_text(gpa, true);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "INITIATION VIOLATED") != null);
    try testing.expect(std.mem.indexOf(u8, txt, "InvB") != null);

    const js = try r.format_json(gpa);
    defer gpa.free(js);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, js, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("init_violated", parsed.value.object.get("triage").?.string);
    const cti_obj = parsed.value.object.get("cti").?.object;
    try testing.expectEqualStrings("InvB", cti_obj.get("violated_invariant").?.string);
    try testing.expectEqualStrings("-2", cti_obj.get("pre_state").?.object.get("b").?.string);
}

test "prove: two-state CTI triage (reachable_bug vs unreachable_strengthen_inv) + diff/JSON" {
    const gpa = testing.allocator;
    // 1. Reachable bug: s0=(x=2, tag=0) -> s1=(x=3, tag=0) reachable in 2 steps from Init!
    const tla_bug =
        \\---- MODULE ReachBug ----
        \\EXTENDS Naturals
        \\VARIABLES x, tag
        \\Init == x = 0 /\ tag = 7
        \\Bump == x < 4 /\ x' = x + 1 /\ UNCHANGED tag
        \\Inv == x < 3
        \\====
    ;
    var rb = try test_prove(
        tla_bug,
        "INIT Init\nNEXT Bump\nINVARIANT Inv\n",
        .{ .triage_depth = 6, .diff_trace = true },
    );
    defer rb.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, rb.triage);
    try testing.expect(rb.initiation_proved and !rb.consecution_proved);
    const cb = rb.cti.?;
    try testing.expectEqualStrings("Inv", cb.violated_invariant);
    try testing.expectEqual(@as(?u32, 2), cb.reach_depth);
    try testing.expectEqual(@as(usize, 1), cb.diff_vars.len);
    try testing.expectEqualStrings("x", cb.diff_vars[0].name);
    try testing.expectEqualStrings("2", cb.diff_vars[0].before);
    try testing.expectEqualStrings("3", cb.diff_vars[0].after);
    try testing.expect(cb.reach_trace_text != null);
    try testing.expect(std.mem.indexOf(u8, rb.trace_text.?, "(was: 2)") != null);
    try testing.expect(std.mem.indexOf(u8, rb.trace_text.?, "REACHABLE from Init in 2") != null);

    const jb = try rb.format_json(gpa);
    defer gpa.free(jb);
    const pb = try std.json.parseFromSlice(std.json.Value, gpa, jb, .{});
    defer pb.deinit();
    try testing.expectEqualStrings("reachable_bug", pb.value.object.get("triage").?.string);
    const cb_obj = pb.value.object.get("cti").?.object;
    try testing.expectEqual(@as(i64, 2), cb_obj.get("reach_depth").?.integer);
    try testing.expectEqual(@as(usize, 1), cb_obj.get("diff_vars").?.array.items.len);

    // 2. Unreachable CTI (weak invariant needs auxiliary y >= 0), then strengthened -> PROVED!
    const tla_weak =
        \\---- MODULE WeakInv ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x' = x + y /\ y' = y + 1
        \\Weak == x >= 0
        \\Strong == x >= 0 /\ y >= 0
        \\====
    ;
    var rw = try test_prove(
        tla_weak,
        "INIT Init\nNEXT Next\nINVARIANT Weak\n",
        .{ .triage_depth = 6, .diff_trace = true },
    );
    defer rw.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, rw.triage);
    try testing.expect(rw.initiation_proved and !rw.consecution_proved);
    try testing.expectEqual(@as(u32, 6), rw.cti.?.triage_depth_explored);
    try testing.expectEqual(@as(?u32, null), rw.cti.?.reach_depth);
    const jw = try rw.format_json(gpa);
    defer gpa.free(jw);
    const pw = try std.json.parseFromSlice(std.json.Value, gpa, jw, .{});
    defer pw.deinit();
    try testing.expectEqualStrings(
        "unreachable_strengthen_inv",
        pw.value.object.get("triage").?.string,
    );

    var rs = try test_prove(tla_weak, "INIT Init\nNEXT Next\nINVARIANT Strong\n", .{});
    defer rs.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rs.triage);

    // 3. Garden-of-Eden exact unreachability check (`mode = 1` has zero predecessors!).
    const tla_goe =
        \\---- MODULE GardenOfEden ----
        \\EXTENDS Naturals
        \\VARIABLES mode, x
        \\Init == mode = 0 /\ x = 0
        \\Next == (mode = 0 /\ mode' = 0 /\ x' = x + 1)
        \\     \/ (mode = 1 /\ mode' = 2 /\ x' = x)
        \\Inv == mode # 2
        \\====
    ;
    var rg = try test_prove(
        tla_goe,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .triage_depth = 3 },
    );
    defer rg.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, rg.triage);
    try testing.expect(rg.cti.?.unreachable_exact);
}

test "prove: mutual exclusion with finite sets, Cardinality, uninterpreted constants & EXCEPT" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE MutexInductive ----
        \\EXTENDS FiniteSets, Naturals
        \\CONSTANTS Procs, Null
        \\VARIABLES owner, critical, pc
        \\TypeOK ==
        \\    /\ owner \in Procs \cup {Null}
        \\    /\ critical \in SUBSET Procs
        \\    /\ pc \in [Procs -> {"idle", "cs"}]
        \\Init ==
        \\    /\ owner = Null
        \\    /\ critical = {}
        \\    /\ pc = [p \in Procs |-> "idle"]
        \\Enter(p) ==
        \\    /\ pc[p] = "idle"
        \\    /\ owner = Null
        \\    /\ owner' = p
        \\    /\ pc' = [pc EXCEPT ![p] = "cs"]
        \\    /\ critical' = critical \cup {p}
        \\Exit(p) ==
        \\    /\ pc[p] = "cs"
        \\    /\ owner = p
        \\    /\ owner' = Null
        \\    /\ pc' = [pc EXCEPT ![p] = "idle"]
        \\    /\ critical' = critical \ {p}
        \\Next == \E p \in Procs : Enter(p) \/ Exit(p)
        \\Mutex ==
        \\    /\ Cardinality(critical) <= 1
        \\    /\ \A p, q \in Procs : p # q => ~(pc[p] = "cs" /\ pc[q] = "cs")
        \\AuxInv ==
        \\    \A p \in Procs : (p \in critical <=> pc[p] = "cs") /\ (pc[p] = "cs" => owner = p)
        \\====
    ;
    const cfg_weak =
        "CONSTANT Procs = {p1, p2, p3}\nCONSTANT Null = Null\n" ++
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Mutex\n";
    var r_weak = try test_prove(tla, cfg_weak, .{ .triage_depth = 4 });
    defer r_weak.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, r_weak.triage);
    try testing.expect(r_weak.initiation_proved and !r_weak.consecution_proved);

    const cfg_strong = cfg_weak ++ "INVARIANT AuxInv\n";
    var r_strong = try test_prove(tla, cfg_strong, .{ .triage_depth = 4 });
    defer r_strong.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, r_strong.triage);
    try testing.expect(r_strong.initiation_proved and r_strong.consecution_proved);
    try testing.expectEqual(@as(u32, 3), r_strong.invariants_checked);
}

test "symbolic & prove: nested records, multi-segment EXCEPT, set_filter, CHOOSE, op tables" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE NestedWide ----
        \\EXTENDS Naturals, FiniteSets
        \\CONSTANTS Procs, Weight(_)
        \\VARIABLES st, active
        \\TypeOK ==
        \\    /\ st \in [Procs -> [flag: BOOLEAN, cnt: Nat]]
        \\    /\ active \in SUBSET Procs
        \\Init ==
        \\    /\ st = [p \in Procs |-> [flag |-> FALSE, cnt |-> Weight(p)]]
        \\    /\ active = {}
        \\Activate(p) ==
        \\    /\ ~st[p].flag
        \\    /\ st' = [st EXCEPT ![p].flag = TRUE, ![p].cnt = @ + 1]
        \\    /\ active' = active \cup {p}
        \\Deactivate(p) ==
        \\    /\ st[p].flag
        \\    /\ st' = [st EXCEPT ![p].flag = FALSE]
        \\    /\ active' = active \ {p}
        \\Next == \E p \in Procs : Activate(p) \/ Deactivate(p)
        \\Inv ==
        \\    /\ TypeOK
        \\    /\ active \subseteq Procs
        \\    /\ active = {p \in Procs : st[p].flag}
        \\    /\ \A p \in Procs : st[p].cnt >= Weight(p)
        \\    /\ LET chosen == CHOOSE p \in Procs : TRUE IN st[chosen].cnt >= 10
        \\====
    ;
    const cfg =
        "CONSTANT Procs = {p1, p2}\n" ++
        "CONSTANT Weight(p1) = 10 Weight(p2) = 20\n" ++
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

    var rp = try test_prove(tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rp.triage);
    try testing.expect(rp.initiation_proved and rp.consecution_proved);

    var rs = try test_symbolic(tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs.status);
    try testing.expect(rs.symbolic_proved);
}

test "prove: solver budget exhaustion and unsupported constructs return unknown (no false proof)" {
    const gpa = testing.allocator;
    const nl_tla =
        \\---- MODULE NonLinProve ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 2 /\ y = 3
        \\Next == x' = x * y /\ y' = y
        \\Inv == x >= 0
        \\====
    ;
    var r1 = try test_prove(nl_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer r1.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, r1.triage);
    try testing.expect(!r1.consecution_proved);

    // Zero conflict / pivot budget on a multi-step proof must return unknown, never proved!
    const tight_tla =
        \\---- MODULE TightBudget ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x >= 5 /\ y >= 5
        \\Next == x' = x + 1 /\ y' = y + 1
        \\Inv == x + y >= 10
        \\====
    ;
    var r2 = try test_prove(tight_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .smt_budget = .{ .max_conflicts = 0, .max_pivots = 0 },
    });
    defer r2.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, r2.triage);

    // Missing INVARIANT returns unknown, never proved.
    var r3 = try test_prove(tight_tla, "INIT Init\nNEXT Next\n", .{});
    defer r3.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, r3.triage);
}

pub fn gen_fuzz_int_spec(gpa: Allocator, rng: std.Random) ![]u8 {
    const x0 = rng.intRangeAtMost(i32, 0, 3);
    const y0 = rng.intRangeAtMost(i32, 0, 3);
    const lim = rng.intRangeAtMost(i32, 2, 5);
    const dx = rng.intRangeAtMost(i32, 0, 2);
    const dy = rng.intRangeAtMost(i32, -1, 1);
    const inv_kind = rng.intRangeAtMost(u8, 0, 3);
    const inv_bound = rng.intRangeAtMost(i32, 1, 6);
    const inv_expr = switch (inv_kind) {
        0 => try std.fmt.allocPrint(gpa, "x >= 0 /\\ x <= {d}", .{inv_bound}),
        1 => try std.fmt.allocPrint(gpa, "x >= 0 /\\ y >= 0 /\\ x <= {d}", .{inv_bound}),
        2 => try std.fmt.allocPrint(gpa, "x + y <= {d}", .{inv_bound + 3}),
        else => try std.fmt.allocPrint(gpa, "x >= 0 /\\ x <= {d} /\\ y >= 0 /\\ y <= {d}", .{
            lim,
            lim,
        }),
    };
    defer gpa.free(inv_expr);
    assert(inv_expr.len > 0);
    const tmpl =
        \\---- MODULE FuzzInt ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = {d} /\ y = {d}
        \\Next == (x < {d} /\ y >= 0 /\ y < {d} /\ x' = x + {d} /\ y' = y + ({d}))
        \\     \/ (x = {d} /\ x' = 0 /\ y' = y)
        \\Inv == {s}
        \\====
        \\
    ;
    return std.fmt.allocPrint(gpa, tmpl, .{ x0, y0, lim, lim, dx, dy, lim, inv_expr });
}

pub fn gen_fuzz_fcn_set_spec(gpa: Allocator, rng: std.Random) ![]u8 {
    const init_a: []const u8 = if (rng.boolean()) "\"idle\"" else "\"busy\"";
    const init_s: []const u8 = if (rng.boolean()) "{}" else "{CHOOSE q \\in Procs : TRUE}";
    const guard_card = rng.intRangeAtMost(u8, 1, 2);
    const inv_card = rng.intRangeAtMost(u8, 0, 2);
    const strengthen = rng.boolean();
    const inv_tail: []const u8 = if (strengthen)
        " /\\ \\A p \\in Procs : (p \\in s <=> f[p] = \"busy\")"
    else
        "";
    assert(init_a.len > 0);
    const tmpl =
        \\---- MODULE FuzzFcnSet ----
        \\EXTENDS Naturals, FiniteSets
        \\CONSTANT Procs
        \\VARIABLES f, s
        \\TypeOK == f \in [Procs -> {{"idle", "busy"}}] /\ s \in SUBSET Procs
        \\Init == f = [p \in Procs |-> {s}] /\ s = {s}
        \\Next == \E p \in Procs :
        \\  \/ (f[p] = "idle" /\ Cardinality(s) < {d} /\ f' = [f EXCEPT ![p] = "busy"]
        \\      /\ s' = s \cup {{p}})
        \\  \/ (f[p] = "busy" /\ f' = [f EXCEPT ![p] = "idle"] /\ s' = s \ {{p}})
        \\Inv == TypeOK /\ Cardinality(s) <= {d}{s}
        \\====
        \\
    ;
    return std.fmt.allocPrint(gpa, tmpl, .{ init_a, init_s, guard_card, inv_card, inv_tail });
}

pub fn check_fuzz_instance(
    gpa: Allocator,
    tla: []const u8,
    cfg: []const u8,
    counts: *[5]u32,
) !void {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var h: TestHarness = undefined;
    try h.init_in_place(gpa, tla, cfg);
    defer h.deinit(gpa);

    var pr = try prove_model(gpa, &h.env, .{ .triage_depth = 8, .diff_trace = true });
    defer pr.deinit(gpa);
    var oracle = try run_explicit_oracle(gpa, &h.env, 1024);
    defer oracle.deinit(gpa);

    // Every result must produce valid text & JSON without leaking!
    const txt = try pr.format_text(gpa, true);
    defer gpa.free(txt);
    const js = try pr.format_json(gpa);
    defer gpa.free(js);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, js, .{});
    defer parsed.deinit();

    counts[@backingInt(pr.triage)] += 1;
    switch (pr.triage) {
        .proved => {
            // ZERO FALSE PROOFS: explicit BFS must NEVER find a violation!
            try testing.expect(!oracle.any_violated);
            try testing.expect(pr.initiation_proved and pr.consecution_proved);
        },
        .init_violated => {
            try testing.expect(oracle.init_violated);
            try testing.expect(!pr.initiation_proved);
        },
        .reachable_bug => {
            try testing.expect(oracle.any_violated);
            try testing.expect(pr.cti != null);
            const s0_depth = try oracle.match_formatted_depth(gpa, &h.env, pr.cti.?.pre_state);
            try testing.expect(s0_depth != null);
            try testing.expectEqual(s0_depth.?, pr.cti.?.reach_depth.?);
        },
        .unreachable_strengthen_inv => {
            try testing.expect(!oracle.init_violated);
            try testing.expect(pr.initiation_proved and !pr.consecution_proved);
            const cti = pr.cti.?;
            const s0_depth = try oracle.match_formatted_depth(gpa, &h.env, cti.pre_state);
            if (cti.unreachable_exact) {
                try testing.expect(s0_depth == null);
            } else if (s0_depth) |sd| {
                try testing.expect(sd > cti.triage_depth_explored);
            }
        },
        .unknown => {},
    }
}
