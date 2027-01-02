//! The BMC + k-induction `Driver` for `--symbolic` runs and witness collection over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_desugar = @import("core_desugar.zig");
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const eval = @import("eval.zig");
const replay_mod = @import("symbolic_replay.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const spec_load = @import("spec_load.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const infer_var_schemas = @import("symbolic_infer.zig").infer_var_schemas;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymValId = @import("symbolic_types.zig").SymValId;
const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const invalid = schema_mod.invalid;
const const_eval_budget = schema_mod.const_eval_budget;
const SymError = schema_mod.SymError;
const EnumTable = schema_mod.EnumTable;
const SchemaPool = schema_mod.SchemaPool;
const CoreRuntime = schema_mod.CoreRuntime;
const ConcreteWitness = replay_mod.ConcreteWitness;

pub fn init_core_runtime(
    gpa: Allocator,
    env: *const ModelEnv,
    opts: core_desugar.DesugarOpts,
    rt: *CoreRuntime,
) SymError!void {
    assert(env.frozen);
    assert(!rt.ready);
    const model = core_desugar.desugar_model_opts(gpa, env, opts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported, error.Unresolved, error.Cycle => return error.Unsupported,
    };
    try rt.init_with_model(gpa, model, env.strings);
}

pub fn format_trace_from_pool(
    gpa: Allocator,
    env: *ModelEnv,
    src_pool: *const ValuePool,
    states: []const ValueId,
    acts: []const i32,
    diff_trace: bool,
) SymError![]u8 {
    const n = env.var_count();
    assert(n > 0);
    assert(states.len == acts.len * n);
    if (acts.len == 0) return gpa.alloc(u8, 0);
    defer env.reset_scratch();
    const env_states = try gpa.alloc(ValueId, states.len);
    defer gpa.free(env_states);
    for (states, 0..) |sv, i| {
        env_states[i] = core_ir_const.copy_value_into(gpa, &env.pool, src_pool, sv) catch |e|
            return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                error.Unsupported, error.EvalFailed => error.EvalFailed,
            };
    }
    return spec_load.format_trace_text(gpa, env, env_states, acts, diff_trace);
}

pub const Driver = struct {
    gpa: Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    check_deadlock: bool,
    rt: CoreRuntime = .{},
    enums: EnumTable = .{},
    schemas: SchemaPool = .{},
    var_schemas: []u32 = &.{},
    bmc: Lowerer = undefined,
    ind: Lowerer = undefined,
    solvers_ready: bool = false,
    bmc_states: std.ArrayList([]SymValId) = .empty,
    ind_states: std.ArrayList([]SymValId) = .empty,

    pub fn deinit(self: *Driver) void {
        assert(self.var_schemas.len == 0 or self.var_schemas.len == self.env.var_count());
        for (self.bmc_states.items) |st| self.gpa.free(st);
        for (self.ind_states.items) |st| self.gpa.free(st);
        if (self.solvers_ready) {
            self.bmc.deinit();
            self.ind.deinit();
        }
        if (self.var_schemas.len > 0) self.gpa.free(self.var_schemas);
        self.schemas.deinit(self.gpa);
        self.enums.deinit(self.gpa);
        self.rt.deinit(self.gpa);
        self.bmc_states.deinit(self.gpa);
        self.ind_states.deinit(self.gpa);
    }

    pub fn setup(self: *Driver) SymError!void {
        assert(!self.solvers_ready);
        assert(self.env.frozen);
        try init_core_runtime(self.gpa, self.env, .{ .include_assumes = true }, &self.rt);
        const pool = self.rt.pool.?;
        const hints = if (self.env.var_type_hints) |*h| h else null;
        self.var_schemas = try infer_var_schemas(
            self.gpa,
            &self.rt.model,
            &self.rt.groups,
            pool,
            &self.rt.std_ctx,
            &self.enums,
            &self.schemas,
            &.{},
            hints,
        );
        self.bmc = try Lowerer.init(
            self.gpa,
            &self.rt.model,
            &self.rt.groups,
            pool,
            &self.rt.std_ctx,
            &self.enums,
            &self.schemas,
        );
        errdefer self.bmc.deinit();
        self.ind = try Lowerer.init(
            self.gpa,
            &self.rt.model,
            &self.rt.groups,
            pool,
            &self.rt.std_ctx,
            &self.enums,
            &self.schemas,
        );
        self.solvers_ready = true;
    }

    pub const LitDef = struct { lit: smt.Lit, def: smt.Lit };

    pub fn conj_def_pair(low: *Lowerer, a: smt.Lit, b: smt.Lit) SymError!smt.Lit {
        assert(a < (1 << 31));
        assert(b < (1 << 31));
        if (a == smt.lit_false or b == smt.lit_false) return smt.lit_false;
        if (a == smt.lit_true) return b;
        if (b == smt.lit_true) return a;
        return low.solver.mk_and(&.{ a, b });
    }

    fn encode_init_pair(self: *Driver, low: *Lowerer, st: []const SymValId) SymError!LitDef {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.ready);
        return conj_pred_pair(self.gpa, low, self.rt.groups.init, st, null, true);
    }

    fn encode_next_pair(
        self: *Driver,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
        step: u32,
        record_skolems: bool,
    ) SymError!LitDef {
        assert(cur.len == self.rt.model.var_count);
        assert(nxt.len == self.rt.model.var_count);
        assert(self.rt.ready);
        if (self.rt.groups.actions.len == 0) return .{ .lit = smt.lit_false, .def = smt.lit_true };
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        var def_acc: smt.Lit = smt.lit_true;
        for (self.rt.groups.actions) |a| {
            const lit = try low.lower_pred(a.root, cur, nxt, .pos, step, record_skolems);
            def_acc = try conj_def_pair(low, def_acc, low.last_def);
            try disj.append(self.gpa, lit);
        }
        return .{ .lit = try low.solver.mk_or(disj.items), .def = def_acc };
    }

    pub fn conj_pred_pair(
        gpa: Allocator,
        low: *Lowerer,
        preds: []const core_ir.PinsGroup,
        cur: []const SymValId,
        nxt: ?[]const SymValId,
        record_skolems: bool,
    ) SymError!LitDef {
        assert(cur.len == low.model.var_count);
        assert(nxt == null or nxt.?.len == low.model.var_count);
        if (preds.len == 0) return .{ .lit = smt.lit_true, .def = smt.lit_true };
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(gpa);
        var def_acc: smt.Lit = smt.lit_true;
        for (preds) |p| {
            const lit = try low.lower_pred(p.root, cur, nxt, .pos, 0, record_skolems);
            def_acc = try conj_def_pair(low, def_acc, low.last_def);
            try conj.append(gpa, lit);
        }
        return .{ .lit = try low.solver.mk_and(conj.items), .def = def_acc };
    }

    pub fn encode_constraints_pair(
        self: *Driver,
        low: *Lowerer,
        st: []const SymValId,
    ) SymError!LitDef {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.ready);
        return conj_pred_pair(self.gpa, low, self.rt.groups.constraints, st, null, false);
    }

    pub fn encode_action_constraints_pair(
        self: *Driver,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
    ) SymError!LitDef {
        assert(cur.len == self.rt.model.var_count);
        assert(nxt.len == self.rt.model.var_count);
        assert(self.rt.ready);
        return conj_pred_pair(self.gpa, low, self.rt.groups.action_constraints, cur, nxt, false);
    }

    pub fn encode_all_invs_pos(
        self: *Driver,
        low: *Lowerer,
        st: []const SymValId,
    ) SymError!smt.Lit {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.ready);
        if (self.rt.groups.invariants.len == 0) return smt.lit_true;
        return conj_pred_lits(self.gpa, low, self.rt.groups.invariants, st, null);
    }

    pub fn conj_pred_lits(
        gpa: Allocator,
        low: *Lowerer,
        preds: []const core_ir.PinsGroup,
        cur: []const SymValId,
        nxt: ?[]const SymValId,
    ) SymError!smt.Lit {
        assert(cur.len == low.model.var_count);
        assert(nxt == null or nxt.?.len == low.model.var_count);
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(gpa);
        for (preds) |p| {
            const lit = try low.lower_pred(p.root, cur, nxt, .pos, 0, false);
            try conj.append(gpa, try low.solver.mk_and(&.{ lit, low.last_def }));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_any_inv_viol(
        self: *Driver,
        low: *Lowerer,
        st: []const SymValId,
        used_skolem_out: *bool,
    ) SymError!smt.Lit {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.ready);
        used_skolem_out.* = false;
        if (self.rt.groups.invariants.len == 0) return smt.lit_false;
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        for (self.rt.groups.invariants) |p| {
            const lit = try low.lower_pred(p.root, st, null, .neg, 0, false);
            const eff = try low.solver.mk_and(&.{ lit, low.last_def });
            if (low.used_skolem) used_skolem_out.* = true;
            try disj.append(self.gpa, smt.neg(eff));
        }
        return low.solver.mk_or(disj.items);
    }

    fn check_bmc_def(
        self: *Driver,
        def_lit: smt.Lit,
        phase: []const u8,
        k: u32,
    ) SymError!?types.CheckResult {
        assert(def_lit < (1 << 31));
        assert(phase.len > 0);
        if (def_lit == smt.lit_true) return null;
        return switch (try self.bmc.solver.solve(&.{smt.neg(def_lit)})) {
            .unsat => null,
            .sat => error.EvalFailed,
            .unknown => try self.unknown_result(phase, k),
        };
    }

    pub fn run(self: *Driver) SymError!types.CheckResult {
        assert(self.solvers_ready);
        assert(self.rt.ready);
        const s0_bmc = try self.bmc.alloc_state(self.var_schemas);
        try self.bmc_states.append(self.gpa, s0_bmc);
        const init_p = try self.encode_init_pair(&self.bmc, s0_bmc);
        if (try self.check_bmc_def(init_p.def, "initial predicate definedness", 0)) |res| {
            return res;
        }
        try self.bmc.solver.assert_lit(init_p.lit);

        if (self.check_deadlock) _ = try self.bmc.encode_next_enabled(s0_bmc);

        const init_st = try self.bmc.solver.solve(&.{});
        if (init_st == .unknown) return self.unknown_result("initial predicate", 0);
        if (init_st == .unsat) return self.proved_result(0);

        const s0_ind = try self.ind.alloc_state(self.var_schemas);
        try self.ind_states.append(self.gpa, s0_ind);

        const max_depth = self.opts.symbolic_depth;
        var k: u32 = 0;
        while (k <= max_depth) : (k += 1) {
            if (try self.step_bmc(k)) |res| return res;
            if (try self.step_kinduction(k)) |res| return res;
        }
        return self.bounded_ok_result(max_depth);
    }

    fn step_bmc(self: *Driver, k: u32) SymError!?types.CheckResult {
        assert(self.bmc_states.items.len == @max(@as(usize, 1), k));
        assert(self.solvers_ready);
        if (k > 0) {
            const prev = self.bmc_states.items[k - 1];
            const cp = try self.encode_constraints_pair(&self.bmc, prev);
            if (try self.check_bmc_def(cp.def, "CONSTRAINT definedness", k)) |res| return res;
            try self.bmc.solver.assert_lit(cp.lit);
            if (k > 1) {
                const acp = try self.encode_action_constraints_pair(
                    &self.bmc,
                    self.bmc_states.items[k - 2],
                    prev,
                );
                if (try self.check_bmc_def(acp.def, "ACTION_CONSTRAINT definedness", k)) |r| {
                    return r;
                }
                try self.bmc.solver.assert_lit(acp.lit);
            }
            const sk = try self.bmc.alloc_state(self.var_schemas);
            try self.bmc_states.append(self.gpa, sk);
            const np = try self.encode_next_pair(&self.bmc, prev, sk, k, true);
            if (try self.check_bmc_def(np.def, "next-state definedness", k)) |res| return res;
            try self.bmc.solver.assert_lit(np.lit);
        }
        const cur = self.bmc_states.items[k];
        if (self.rt.groups.invariants.len > 0) {
            var used_sk = false;
            const bad_inv = try self.encode_any_inv_viol(&self.bmc, cur, &used_sk);
            switch (try self.bmc.solver.solve(&.{bad_inv})) {
                .sat => return try self.replay_and_report(k, false),
                .unknown => return try self.unknown_result("BMC invariant check", k),
                .unsat => if (!used_sk) try self.bmc.solver.assert_lit(smt.neg(bad_inv)),
            }
        }
        if (self.check_deadlock) {
            const en = try self.bmc.encode_next_enabled(cur);
            const c_ok = try self.encode_constraints_pair(&self.bmc, cur);
            if (try self.check_bmc_def(c_ok.def, "CONSTRAINT definedness", k)) |res| return res;
            const ac_ok: LitDef = if (k > 0) blk: {
                const prev_s = self.bmc_states.items[k - 1];
                break :blk try self.encode_action_constraints_pair(&self.bmc, prev_s, cur);
            } else .{ .lit = smt.lit_true, .def = smt.lit_true };
            if (try self.check_bmc_def(ac_ok.def, "ACTION_CONSTRAINT definedness", k)) |res| {
                return res;
            }
            const dead_k = try self.bmc.solver.mk_and(&.{ c_ok.lit, ac_ok.lit, smt.neg(en) });
            switch (try self.bmc.solver.solve(&.{dead_k})) {
                .sat => return try self.replay_and_report(k, true),
                .unknown => return try self.unknown_result("BMC deadlock check", k),
                .unsat => try self.bmc.solver.assert_lit(smt.neg(dead_k)),
            }
        }
        return null;
    }

    fn block_ind_loop_pairs(self: *Driver, k: u32) SymError!bool {
        assert(self.ind.solver.has_model);
        assert(self.ind_states.items.len >= k + 1);
        const n = self.rt.model.var_count;
        const count: usize = @as(usize, k) + 1;
        const rows = try self.gpa.alloc(ValueId, count * n);
        defer self.gpa.free(rows);
        for (0..count) |t| {
            for (0..n) |v| {
                rows[t * n + v] = self.ind.decode_sym_val(self.ind_states.items[t][v]) catch {
                    return self.assert_all_simple_path(k);
                };
            }
        }
        var blocked = false;
        const pool = self.rt.pool.?;
        for (0..count) |i| {
            for (i + 1..count) |j| {
                var same = true;
                for (0..n) |v| {
                    const eq = pool.value_eq(rows[i * n + v], rows[j * n + v]) catch {
                        return self.assert_all_simple_path(k);
                    };
                    if (!eq) {
                        same = false;
                        break;
                    }
                }
                if (same) {
                    const eq_lit = try self.ind.encode_state_eq(
                        self.ind_states.items[i],
                        self.ind_states.items[j],
                    );
                    try self.ind.solver.assert_lit(smt.neg(eq_lit));
                    blocked = true;
                }
            }
        }
        return blocked;
    }

    fn assert_all_simple_path(self: *Driver, k: u32) SymError!bool {
        assert(self.ind_states.items.len >= k + 1);
        assert(self.solvers_ready);
        for (0..k) |j| {
            for (0..j + 1) |i| {
                if (i == j) continue;
                const eq = try self.ind.encode_state_eq(
                    self.ind_states.items[i],
                    self.ind_states.items[j],
                );
                try self.ind.solver.assert_lit(smt.neg(eq));
            }
        }
        for (0..k) |i| {
            const eq = try self.ind.encode_state_eq(
                self.ind_states.items[i],
                self.ind_states.items[k],
            );
            try self.ind.solver.assert_lit(smt.neg(eq));
        }
        return true;
    }

    fn step_kinduction(self: *Driver, k: u32) SymError!?types.CheckResult {
        assert(self.ind_states.items.len == k + 1);
        assert(self.solvers_ready);
        const sk = self.ind_states.items[k];
        try self.ind.solver.assert_lit(try self.encode_all_invs_pos(&self.ind, sk));
        const cp_sk = try self.encode_constraints_pair(&self.ind, sk);
        try self.ind.solver.assert_lit(try conj_def_pair(&self.ind, cp_sk.lit, cp_sk.def));
        if (self.check_deadlock) {
            try self.ind.solver.assert_lit(try self.ind.encode_next_enabled(sk));
        }
        var pre_def: smt.Lit = smt.lit_true;
        if (k > 0) {
            const ac_sk = try self.encode_action_constraints_pair(
                &self.ind,
                self.ind_states.items[k - 1],
                sk,
            );
            pre_def = ac_sk.def;
            try self.ind.solver.assert_lit(ac_sk.lit);
        }
        const sn = try self.ind.alloc_state(self.var_schemas);
        try self.ind_states.append(self.gpa, sn);
        const np = try self.encode_next_pair(&self.ind, sk, sn, k, false);
        var used_sk = false;
        const bad_inv = try self.encode_any_inv_viol(&self.ind, sn, &used_sk);
        const c_sn = try self.encode_constraints_pair(&self.ind, sn);
        const ac_sn = try self.encode_action_constraints_pair(&self.ind, sk, sn);
        const pre_step_def = try conj_def_pair(&self.ind, pre_def, np.def);
        const post_def = try conj_def_pair(&self.ind, c_sn.def, ac_sn.def);
        const bad_after = if (self.check_deadlock) blk: {
            const en = try self.ind.encode_next_enabled(sn);
            const bad_dl = try self.ind.solver.mk_and(&.{ c_sn.lit, ac_sn.lit, smt.neg(en) });
            break :blk try self.ind.solver.mk_or(&.{ bad_inv, bad_dl, smt.neg(post_def) });
        } else try self.ind.solver.mk_or(&.{ bad_inv, smt.neg(post_def) });
        const step_bad = try self.ind.solver.mk_and(&.{ np.lit, bad_after });
        const bad_next = try self.ind.solver.mk_or(&.{ smt.neg(pre_step_def), step_bad });

        const max_iters: u32 = if (k == 0) 1 else (k * (k + 1)) / 2 + 2;
        var iter: u32 = 0;
        while (iter < max_iters) : (iter += 1) {
            switch (try self.ind.solver.solve(&.{bad_next})) {
                .unsat => return try self.proved_result(k),
                .unknown => {
                    if (self.ind.solver.last_unknown == .deadline) {
                        return try self.unknown_result("k-induction step", k);
                    }
                    break;
                },
                .sat => {
                    if (k == 0 or !try self.block_ind_loop_pairs(k)) {
                        try self.ind.solver.assert_lit(np.lit);
                        return null;
                    }
                },
            }
        }
        try self.ind.solver.assert_lit(np.lit);
        return null;
    }

    fn verify_preds(
        self: *Driver,
        preds: []const core_ir.PinsGroup,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        ws: []const ConcreteWitness,
    ) SymError!bool {
        return replay_mod.verify_preds_concrete(
            self.gpa,
            &self.rt.model,
            self.rt.pool.?,
            &self.rt.std_ctx,
            preds,
            cur,
            nxt,
            ws,
        );
    }

    fn replay_and_report(self: *Driver, k: u32, is_deadlock: bool) SymError!types.CheckResult {
        assert(self.bmc.solver.has_model);
        assert(self.bmc_states.items.len == k + 1);
        const n = self.rt.model.var_count;
        const trace_len: usize = k + 1;
        const rows = try self.gpa.alloc(ValueId, trace_len * n);
        defer self.gpa.free(rows);
        for (0..trace_len) |t| {
            for (0..n) |v| {
                rows[t * n + v] = try self.bmc.decode_sym_val(self.bmc_states.items[t][v]);
            }
        }
        const acts = try self.gpa.alloc(i32, trace_len);
        defer self.gpa.free(acts);
        acts[0] = -1;
        var step_ws: std.ArrayList(ConcreteWitness) = .empty;
        defer step_ws.deinit(self.gpa);
        try self.collect_step_witnesses(0, &step_ws);
        if (!try self.verify_preds(self.rt.groups.init, rows[0..n], null, step_ws.items)) {
            return self.replay_mismatch(k, "initial predicate failed concrete replay");
        }
        for (0..k) |t| {
            if (try self.replay_verify_step(k, @intCast(t), rows, acts, &step_ws)) |fail_res| {
                return fail_res;
            }
        }
        const last = rows[k * n .. (k + 1) * n];
        if (!is_deadlock) return self.finish_inv_violation(k, rows, acts, last);
        return self.finish_deadlock_violation(k, rows, acts, last);
    }

    fn replay_verify_step(
        self: *Driver,
        k: u32,
        t: u32,
        rows: []const ValueId,
        acts: []i32,
        step_ws: *std.ArrayList(ConcreteWitness),
    ) SymError!?types.CheckResult {
        assert(acts.len == k + 1);
        const n = self.rt.model.var_count;
        assert(t < k);
        assert(rows.len == (k + 1) * n);
        const cur = rows[t * n .. (t + 1) * n];
        const nxt = rows[(t + 1) * n .. (t + 2) * n];
        if (!try self.verify_preds(self.rt.groups.constraints, cur, null, &.{})) {
            return try self.replay_mismatch(k, "CONSTRAINT failed concrete replay");
        }
        if (t > 0) {
            const prev = rows[(t - 1) * n .. t * n];
            if (!try self.verify_preds(self.rt.groups.action_constraints, prev, cur, &.{})) {
                return try self.replay_mismatch(k, "ACTION_CONSTRAINT failed concrete replay");
            }
        }
        step_ws.clearRetainingCapacity();
        try self.collect_step_witnesses(t + 1, step_ws);
        const matched = try replay_mod.first_holding_action(
            self.gpa,
            &self.rt.model,
            self.rt.groups.actions,
            self.rt.pool.?,
            &self.rt.std_ctx,
            cur,
            nxt,
            step_ws.items,
        );
        if (matched < 0) {
            return try self.replay_mismatch(k, "transition step failed concrete replay");
        }
        acts[t + 1] = matched;
        return null;
    }

    fn collect_step_witnesses(
        self: *Driver,
        step: u32,
        out: *std.ArrayList(ConcreteWitness),
    ) SymError!void {
        assert(step < self.bmc_states.items.len);
        return collect_lowerer_witnesses(self.gpa, &self.bmc, step, out);
    }

    fn finish_inv_violation(
        self: *Driver,
        k: u32,
        rows: []const ValueId,
        acts: []const i32,
        last: []const ValueId,
    ) SymError!types.CheckResult {
        assert(last.len == self.rt.model.var_count);
        assert(acts.len == k + 1);
        assert(rows.len == (k + 1) * self.rt.model.var_count);
        const vname = (try replay_mod.first_failing_inv_concrete(
            self.gpa,
            &self.rt.model,
            self.rt.pool.?,
            &self.rt.std_ctx,
            self.rt.groups.invariants,
            last,
        )) orelse return self.replay_mismatch(
            k,
            "invariant violation not confirmed by concrete replay",
        );
        const name_copy = try self.gpa.dupe(u8, self.env.name_text(vname));
        errdefer self.gpa.free(name_copy);
        const trace = try format_trace_from_pool(
            self.gpa,
            self.env,
            self.rt.pool.?,
            rows,
            acts,
            self.opts.diff_trace,
        );
        return .{
            .status = .invariant,
            .violated_name = name_copy,
            .trace_text = trace,
            .depth = k + 1,
            .initial_violation = (k == 0),
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }

    fn verify_deadlock_next(
        self: *Driver,
        k: u32,
        last: []const ValueId,
    ) SymError!?types.CheckResult {
        const n = self.rt.model.var_count;
        const env_last = try self.gpa.alloc(ValueId, n);
        defer self.gpa.free(env_last);
        for (last, 0..) |lv, i| {
            env_last[i] = core_ir_const.copy_value_into(
                self.gpa,
                &self.env.pool,
                self.rt.pool.?,
                lv,
            ) catch |e| return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                error.Unsupported, error.EvalFailed => error.EvalFailed,
            };
        }
        var succ_rows: std.ArrayList(ValueId) = .empty;
        defer succ_rows.deinit(self.gpa);
        var succ_acts: std.ArrayList(u32) = .empty;
        defer succ_acts.deinit(self.gpa);
        const prev_budget = self.env.step_budget;
        self.env.step_budget = const_eval_budget;
        const next_res = self.env.eval_next(env_last, &succ_rows, &succ_acts);
        self.env.step_budget = prev_budget;
        if (next_res) {
            self.env.reset_scratch();
            if (succ_acts.items.len > 0) {
                return try self.replay_mismatch(
                    k,
                    "deadlock state has enabled successor in replay",
                );
            }
            return null;
        } else |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.abort();
            self.env.reset_scratch();
            return try self.replay_mismatch(
                k,
                "deadlock verification failed concrete next-state replay",
            );
        }
    }

    fn finish_deadlock_violation(
        self: *Driver,
        k: u32,
        rows: []const ValueId,
        acts: []const i32,
        last: []const ValueId,
    ) SymError!types.CheckResult {
        const n = self.rt.model.var_count;
        assert(last.len == n);
        assert(self.solvers_ready);
        if (!try self.verify_preds(self.rt.groups.constraints, last, null, &.{})) {
            return self.replay_mismatch(k, "deadlock state outside CONSTRAINT");
        }
        if (k > 0) {
            const prev = rows[(k - 1) * n .. k * n];
            if (!try self.verify_preds(self.rt.groups.action_constraints, prev, last, &.{})) {
                return self.replay_mismatch(k, "deadlock step outside ACTION_CONSTRAINT");
            }
        }
        if (try self.verify_deadlock_next(k, last)) |fail_res| return fail_res;
        const trace = try format_trace_from_pool(
            self.gpa,
            self.env,
            self.rt.pool.?,
            rows,
            acts,
            self.opts.diff_trace,
        );
        return .{
            .status = .deadlock,
            .trace_text = trace,
            .depth = k + 1,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }

    fn check_ok_result(self: *Driver, k: u32, proved: bool) SymError!types.CheckResult {
        assert(self.solvers_ready);
        const msg = if (proved)
            try std.fmt.allocPrint(
                self.gpa,
                "Proved safe for all depths via k-induction (k={d}).",
                .{k},
            )
        else
            try std.fmt.allocPrint(
                self.gpa,
                "Proved bounded-safe up to k={d}; unbounded proof open.",
                .{k},
            );
        return .{
            .status = .ok,
            .message = msg,
            .depth = k + 1,
            .symbolic_active = true,
            .symbolic_proved = proved,
            .symbolic_k = k,
        };
    }

    fn proved_result(self: *Driver, k: u32) SymError!types.CheckResult {
        return self.check_ok_result(k, true);
    }

    fn bounded_ok_result(self: *Driver, k: u32) SymError!types.CheckResult {
        return self.check_ok_result(k, false);
    }

    fn unknown_result(self: *Driver, phase: []const u8, k: u32) SymError!types.CheckResult {
        assert(phase.len > 0);
        const why = if (self.ind.solver.last_unknown != .none)
            @tagName(self.ind.solver.last_unknown)
        else
            @tagName(self.bmc.solver.last_unknown);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Symbolic solver returned unknown ({s}) during {s} at k={d}.",
            .{ why, phase, k },
        );
        return .{
            .status = .runtime_error,
            .message = msg,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }

    fn replay_mismatch(self: *Driver, k: u32, why: []const u8) SymError!types.CheckResult {
        assert(why.len > 0);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Symbolic counterexample rejected at k={d}: {s}.",
            .{ k, why },
        );
        return .{
            .status = .runtime_error,
            .message = msg,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }
};

pub fn collect_lowerer_witnesses(
    gpa: Allocator,
    low: *Lowerer,
    step: u32,
    out: *std.ArrayList(ConcreteWitness),
) SymError!void {
    assert(low.solver.has_model);
    assert(step < invalid);
    for (low.skolems.items) |sk| {
        if (sk.step != step) continue;
        if (!low.solver.model_bool(sk.guard_lit)) continue;
        const val = low.decode_sym_val(sk.sym_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Unsupported, error.ArithmeticOverflow, error.EvalFailed => continue,
        };
        try out.append(gpa, .{
            .quant_node = sk.quant_node,
            .var_sym = sk.var_sym,
            .val = val,
        });
    }
}
