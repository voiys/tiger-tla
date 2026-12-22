//! The `prove_model` engine (`Prover`): initiation/consecution checks over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const prover_types = @import("symbolic_prover_types.zig");
const replay_mod = @import("symbolic_replay.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const collect_lowerer_witnesses = @import("symbolic_driver.zig").collect_lowerer_witnesses;
const init_core_runtime = @import("symbolic_driver.zig").init_core_runtime;
const Driver = @import("symbolic_driver.zig").Driver;
const infer_var_schemas = @import("symbolic_infer.zig").infer_var_schemas;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymValId = @import("symbolic_types.zig").SymValId;
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const SymError = schema_mod.SymError;
const EnumTable = schema_mod.EnumTable;
const SchemaPool = schema_mod.SchemaPool;
const CoreRuntime = schema_mod.CoreRuntime;
const ConcreteWitness = replay_mod.ConcreteWitness;
const verify_preds_concrete = replay_mod.verify_preds_concrete;
const first_failing_inv_concrete = replay_mod.first_failing_inv_concrete;
const CtiTriage = prover_types.CtiTriage;
const ProveOptions = prover_types.ProveOptions;
const CtiResult = prover_types.CtiResult;
const ProveResult = prover_types.ProveResult;

const prover_cti = @import("symbolic_prover_cti.zig");
const prover_reach = @import("symbolic_prover_reach.zig");

pub const Prover = struct {
    gpa: Allocator,
    env: *ModelEnv,
    opts: ProveOptions,
    rt: CoreRuntime = .{},
    enums: EnumTable = .{},
    schemas: SchemaPool = .{},
    var_schemas: []u32 = &.{},
    sym_const_ids: std.ArrayList(StrId) = .empty,

    pub fn deinit(self: *Prover) void {
        assert(self.var_schemas.len == 0 or self.var_schemas.len == self.env.var_count());
        assert(self.sym_const_ids.items.len <= self.opts.symbolic_int_consts.len);
        if (self.var_schemas.len > 0) self.gpa.free(self.var_schemas);
        self.schemas.deinit(self.gpa);
        self.enums.deinit(self.gpa);
        self.rt.deinit(self.gpa);
        self.sym_const_ids.deinit(self.gpa);
    }

    pub fn setup(self: *Prover) SymError!void {
        assert(self.env.frozen);
        assert(self.var_schemas.len == 0);
        try self.resolve_sym_consts();
        try init_core_runtime(
            self.gpa,
            self.env,
            .{ .sym_int_consts = self.sym_const_ids.items, .include_assumes = true },
            &self.rt,
        );
        const hints = if (self.env.var_type_hints) |*h| h else null;
        self.var_schemas = try infer_var_schemas(
            self.gpa,
            &self.rt.model,
            &self.rt.groups,
            self.rt.pool.?,
            &self.rt.std_ctx,
            &self.enums,
            &self.schemas,
            self.sym_const_ids.items,
            hints,
        );
    }

    fn resolve_sym_consts(self: *Prover) SymError!void {
        assert(self.sym_const_ids.items.len == 0);
        assert(self.env.root_module < self.env.mod_syms.items.len);
        const table = &self.env.mod_syms.items[self.env.root_module];
        for (self.opts.symbolic_int_consts) |name_txt| {
            const sid = self.env.strings.lookup(name_txt) orelse return error.Unsupported;
            const sym = table.get(sid) orelse return error.Unsupported;
            if (sym.kind != .constant) return error.Unsupported;
            try self.sym_const_ids.append(self.gpa, sid);
        }
    }

    pub fn make_lowerer(self: *Prover) SymError!Lowerer {
        assert(self.var_schemas.len == self.rt.model.var_count);
        assert(self.schemas.nodes.items.len > 0);
        var low = try Lowerer.init(
            self.gpa,
            &self.rt.model,
            &self.rt.groups,
            self.rt.pool.?,
            &self.rt.std_ctx,
            &self.enums,
            &self.schemas,
        );
        errdefer low.deinit();
        if (self.opts.smt_budget) |b| low.solver.budget = b;
        try low.init_sym_consts(self.sym_const_ids.items);
        return low;
    }

    pub fn run(self: *Prover) SymError!ProveResult {
        assert(self.var_schemas.len == self.rt.model.var_count);
        assert(self.rt.groups.invariants.len > 0);
        if (try self.check_initiation()) |init_res| return init_res;
        return self.check_consecution();
    }

    pub fn encode_init_def(
        self: *Prover,
        low: *Lowerer,
        st: []const SymValId,
    ) SymError!Driver.LitDef {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.ready);
        return Driver.conj_pred_pair(self.gpa, low, self.rt.groups.init, st, null, true);
    }

    pub fn encode_constraints(self: *Prover, low: *Lowerer, st: []const SymValId) SymError!smt.Lit {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.ready);
        if (self.rt.groups.constraints.len == 0) return smt.lit_true;
        return Driver.conj_pred_lits(self.gpa, low, self.rt.groups.constraints, st, null);
    }

    pub fn encode_action_constraints(
        self: *Prover,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
    ) SymError!smt.Lit {
        assert(cur.len == self.rt.model.var_count);
        assert(nxt.len == self.rt.model.var_count);
        assert(self.rt.ready);
        if (self.rt.groups.action_constraints.len == 0) return smt.lit_true;
        return Driver.conj_pred_lits(self.gpa, low, self.rt.groups.action_constraints, cur, nxt);
    }

    pub fn encode_constraints_pair(
        self: *Prover,
        low: *Lowerer,
        st: []const SymValId,
    ) SymError!Driver.LitDef {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.ready);
        return Driver.conj_pred_pair(self.gpa, low, self.rt.groups.constraints, st, null, false);
    }

    pub fn encode_action_constraints_pair(
        self: *Prover,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
    ) SymError!Driver.LitDef {
        assert(cur.len == self.rt.model.var_count);
        assert(nxt.len == self.rt.model.var_count);
        assert(self.rt.ready);
        return Driver.conj_pred_pair(
            self.gpa,
            low,
            self.rt.groups.action_constraints,
            cur,
            nxt,
            false,
        );
    }

    pub fn encode_all_invs_pos(
        self: *Prover,
        low: *Lowerer,
        st: []const SymValId,
    ) SymError!smt.Lit {
        assert(st.len == self.rt.model.var_count);
        assert(self.rt.groups.invariants.len > 0);
        return Driver.conj_pred_lits(self.gpa, low, self.rt.groups.invariants, st, null);
    }

    pub fn encode_state_eq_concrete(
        self: *Prover,
        low: *Lowerer,
        st: []const SymValId,
        vals: []const ValueId,
    ) SymError!smt.Lit {
        assert(st.len == self.rt.model.var_count);
        assert(vals.len == st.len);
        assert(st.len > 0);
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (st, vals) |sym_v, cv| {
            const csym = try low.sym_from_const_value(cv);
            try conj.append(self.gpa, try low.encode_eq(sym_v, csym));
        }
        return low.solver.mk_and(conj.items);
    }

    fn check_initiation(self: *Prover) SymError!?ProveResult {
        assert(self.rt.groups.invariants.len > 0);
        assert(self.var_schemas.len == self.rt.model.var_count);
        var low = try self.make_lowerer();
        defer low.deinit();
        const s0 = try low.alloc_state(self.var_schemas);
        defer self.gpa.free(s0);
        const init_p = try self.encode_init_def(&low, s0);
        if (init_p.def != smt.lit_true) {
            if (try low.solver.solve(&.{smt.neg(init_p.def)}) != .unsat) {
                return try self.make_unknown(
                    false,
                    "Initial predicate may evaluate an undefined expression.",
                    .{},
                );
            }
        }
        try low.solver.assert_lit(init_p.lit);

        const inv_count = self.rt.groups.invariants.len;
        const inv_lits = try self.gpa.alloc(smt.Lit, inv_count);
        defer self.gpa.free(inv_lits);
        var bad_disj: std.ArrayList(smt.Lit) = .empty;
        defer bad_disj.deinit(self.gpa);
        for (self.rt.groups.invariants, 0..) |inv, i| {
            const lit = try low.lower_pred(inv.root, s0, null, .neg, 0, false);
            const eff = try low.solver.mk_and(&.{ lit, low.last_def });
            inv_lits[i] = eff;
            try bad_disj.append(self.gpa, smt.neg(eff));
        }
        const bad0 = try low.solver.mk_or(bad_disj.items);
        return switch (try low.solver.solve(&.{bad0})) {
            .unsat => null,
            .unknown => try self.make_unknown(
                false,
                "Initiation check returned unknown ({s}).",
                .{@tagName(low.solver.last_unknown)},
            ),
            .sat => try self.finish_init_violation(&low, s0, inv_lits),
        };
    }

    fn finish_init_violation(
        self: *Prover,
        low: *Lowerer,
        s0: []const SymValId,
        inv_lits: []const smt.Lit,
    ) SymError!ProveResult {
        assert(low.solver.has_model);
        assert(s0.len == self.rt.model.var_count);
        assert(inv_lits.len == self.rt.groups.invariants.len);
        const s0_vals = try self.decode_state(low, s0);
        defer self.gpa.free(s0_vals);

        const vname = try self.verify_init_violation(low, s0_vals, inv_lits) orelse {
            return self.make_unknown(
                false,
                "Initiation counterexample rejected during concrete replay.",
                .{},
            );
        };
        var cti = try self.build_cti_init(low, vname, s0_vals);
        errdefer if (cti.violated_invariant.len > 0) cti.deinit(self.gpa);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Initiation (Init => Inv) failed: invariant {s} is violated in an initial state.",
            .{cti.violated_invariant},
        );
        return self.finish_with_msg(.init_violated, false, false, msg, &cti);
    }

    pub fn finish_with_msg(
        self: *Prover,
        triage: CtiTriage,
        init_ok: bool,
        cons_ok: bool,
        msg: []u8,
        cti: ?*CtiResult,
    ) SymError!ProveResult {
        assert(self.rt.groups.invariants.len > 0);
        assert(msg.len > 0);
        assert(cti == null or cti.?.violated_invariant.len > 0);
        var res: ProveResult = .{
            .triage = triage,
            .initiation_proved = init_ok,
            .consecution_proved = cons_ok,
            .invariants_checked = @intCast(self.rt.groups.invariants.len),
            .message = msg,
        };
        if (cti) |c| {
            res.cti = c.*;
            c.* = .{ .violated_invariant = &.{} };
        }
        errdefer res.deinit(self.gpa);
        res.trace_text = try res.format_text(self.gpa, self.opts.diff_trace);
        return res;
    }

    pub fn first_model_viol_inv(
        self: *Prover,
        low: *Lowerer,
        inv_lits: []const smt.Lit,
    ) ?StrId {
        for (self.rt.groups.invariants, inv_lits) |inv, lit| {
            if (!low.solver.model_bool(lit)) return inv.name;
        }
        return null;
    }

    fn verify_init_violation(
        self: *Prover,
        low: *Lowerer,
        s0_vals: []const ValueId,
        inv_lits: []const smt.Lit,
    ) SymError!?StrId {
        assert(low.solver.has_model);
        assert(s0_vals.len == self.rt.model.var_count);
        assert(inv_lits.len == self.rt.groups.invariants.len);
        if (self.sym_const_ids.items.len > 0) return self.first_model_viol_inv(low, inv_lits);
        var step_ws: std.ArrayList(ConcreteWitness) = .empty;
        defer step_ws.deinit(self.gpa);
        try collect_lowerer_witnesses(self.gpa, low, 0, &step_ws);
        if (!try verify_preds_concrete(
            self.gpa,
            &self.rt.model,
            self.rt.pool.?,
            &self.rt.std_ctx,
            self.rt.groups.init,
            s0_vals,
            null,
            step_ws.items,
        )) return null;
        return first_failing_inv_concrete(
            self.gpa,
            &self.rt.model,
            self.rt.pool.?,
            &self.rt.std_ctx,
            self.rt.groups.invariants,
            s0_vals,
        );
    }

    fn check_consecution(self: *Prover) SymError!ProveResult {
        assert(self.rt.groups.invariants.len > 0);
        assert(self.var_schemas.len == self.rt.model.var_count);
        if (self.rt.groups.actions.len == 0) return self.make_proved();
        var low = try self.make_lowerer();
        defer low.deinit();
        const s0 = try low.alloc_state(self.var_schemas);
        defer self.gpa.free(s0);
        const s1 = try low.alloc_state(self.var_schemas);
        defer self.gpa.free(s1);

        try low.solver.assert_lit(try self.encode_all_invs_pos(&low, s0));
        try low.solver.assert_lit(try self.encode_constraints(&low, s0));

        const act_lits = try self.gpa.alloc(smt.Lit, self.rt.groups.actions.len);
        defer self.gpa.free(act_lits);
        var act_def: smt.Lit = smt.lit_true;
        for (self.rt.groups.actions, 0..) |a, ai| {
            act_lits[ai] = try low.lower_pred(a.root, s0, s1, .pos, 1, true);
            act_def = try Driver.conj_def_pair(&low, act_def, low.last_def);
        }
        const act_disj = try low.solver.mk_or(act_lits);
        const c_s1 = try self.encode_constraints_pair(&low, s1);
        const ac_s1 = try self.encode_action_constraints_pair(&low, s0, s1);
        const post_def = try Driver.conj_def_pair(&low, c_s1.def, ac_s1.def);

        const inv_lits = try self.gpa.alloc(smt.Lit, self.rt.groups.invariants.len);
        defer self.gpa.free(inv_lits);
        var post_bad_disj: std.ArrayList(smt.Lit) = .empty;
        defer post_bad_disj.deinit(self.gpa);
        if (post_def != smt.lit_true) try post_bad_disj.append(self.gpa, smt.neg(post_def));
        for (self.rt.groups.invariants, 0..) |inv, ii| {
            const lit = try low.lower_pred(inv.root, s1, null, .neg, 0, false);
            const eff = try low.solver.mk_and(&.{ lit, low.last_def });
            inv_lits[ii] = eff;
            try post_bad_disj.append(self.gpa, smt.neg(eff));
        }
        const bad_post = try low.solver.mk_or(post_bad_disj.items);
        const step_bad = try low.solver.mk_and(&.{ act_disj, bad_post });
        const bad1 = if (act_def != smt.lit_true)
            try low.solver.mk_or(&.{ smt.neg(act_def), step_bad })
        else
            step_bad;

        return switch (try low.solver.solve(&.{bad1})) {
            .unsat => try self.make_proved(),
            .unknown => try self.make_unknown(
                true,
                "Consecution check returned unknown ({s}).",
                .{@tagName(low.solver.last_unknown)},
            ),
            .sat => try self.finish_consecution_sat(
                &low,
                s0,
                s1,
                act_def,
                post_def,
                act_lits,
                inv_lits,
            ),
        };
    }

    fn finish_consecution_sat(
        self: *Prover,
        low: *Lowerer,
        s0: []const SymValId,
        s1: []const SymValId,
        act_def: smt.Lit,
        post_def: smt.Lit,
        act_lits: []const smt.Lit,
        inv_lits: []const smt.Lit,
    ) SymError!ProveResult {
        assert(low.solver.has_model);
        assert(s0.len == self.rt.model.var_count);
        assert(s1.len == s0.len);
        assert(inv_lits.len == self.rt.groups.invariants.len);
        if (act_def != smt.lit_true and !low.solver.model_bool(act_def)) {
            return self.make_unknown(
                true,
                "Consecution encountered an undefined partial expression in Next.",
                .{},
            );
        }
        if (post_def != smt.lit_true and !low.solver.model_bool(post_def)) {
            return self.make_unknown(
                true,
                "Consecution encountered an undefined partial expression in constraints.",
                .{},
            );
        }
        return self.handle_cti(low, s0, s1, act_lits, inv_lits);
    }

    pub const VerifiedCti = struct {
        violated_inv: StrId,
        act_idx: i32,
    };

    pub const ReachTrace = struct { rows: []ValueId, acts: []i32 };

    pub const handle_cti = prover_cti.handle_cti;
    pub const verify_cti = prover_cti.verify_cti;
    pub const verify_cti_concrete = prover_cti.verify_cti_concrete;
    pub const find_concrete_action = prover_cti.find_concrete_action;
    pub const triage_cti = prover_cti.triage_cti;
    pub const unroll_triage_step = prover_cti.unroll_triage_step;
    pub const check_triage_bmc_bug = prover_cti.check_triage_bmc_bug;
    pub const find_bmc_viol_inv = prover_cti.find_bmc_viol_inv;

    pub const decode_and_verify_reach = prover_reach.decode_and_verify_reach;
    pub const finish_bmc_reachable = prover_reach.finish_bmc_reachable;
    pub const wrap_reachable_result = prover_reach.wrap_reachable_result;
    pub const check_garden_of_eden = prover_reach.check_garden_of_eden;
    pub const finish_reachable = prover_reach.finish_reachable;
    pub const verify_reach_prefix = prover_reach.verify_reach_prefix;
    pub const finish_unreachable = prover_reach.finish_unreachable;
    pub const finish_triage_unknown = prover_reach.finish_triage_unknown;
    pub const make_proved = prover_reach.make_proved;
    pub const make_unknown = prover_reach.make_unknown;
    pub const decode_state = prover_reach.decode_state;
    pub const decode_param_ints = prover_reach.decode_param_ints;
    pub const pin_sym_consts = prover_reach.pin_sym_consts;
    pub const build_cti_init = prover_reach.build_cti_init;
    pub const build_cti_two_state = prover_reach.build_cti_two_state;
    pub const format_state_bindings = prover_reach.format_state_bindings;
    pub const build_diff_vars = prover_reach.build_diff_vars;
    pub const format_param_bindings = prover_reach.format_param_bindings;
};
