//! Compiler setup, whole-model compilation and predicate conjunct expansion.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_types = @import("general_ir_types.zig");
const mem_util = @import("mem_util.zig");
const packed_row = @import("packed_row.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const CompiledInvClause = ir_types.CompiledInvClause;
const CompiledPred = ir_types.CompiledPred;
const CompiledAction = ir_types.CompiledAction;
const general_ir = @import("general_ir.zig");
const CompiledModel = general_ir.CompiledModel;
const LiveAtomPlan = general_ir.LiveAtomPlan;
const LiveAtomSpec = general_ir.LiveAtomSpec;
const LiveCompiled = general_ir.LiveCompiled;
const eval_const_node = general_ir.eval_const_node;
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const free_slice_fields = ir_common.free_slice_fields;
const max_unit_locals = ir_common.max_unit_locals;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const rollback_checked = @import("general_ir_comp_tasks.zig").rollback_checked;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const safe_to_promote_const = Compiler.safe_to_promote_const;

pub fn model_has_set_def_thunks(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.def_level.items.len == env.store.defs.items.len);
    for (env.store.defs.items, 0..) |def, i| {
        const d: DefId = @intCast(i);
        if (env.def_level.items[i] != 1 or env.def_impure.items[i]) continue;
        if (def.body == invalid or def.is_recursive) continue;
        if (env.def_params(d).len != 0) continue;
        const bn = env.node(def.body);
        if (bn == .set_filter or bn == .set_map) return true;
    }
    return false;
}

pub fn init(gpa: std.mem.Allocator, env: *ModelEnv) Compiler {
    assert(env.frozen);
    assert(env.pool.consistent());
    return .{ .gpa = gpa, .env = env, .has_set_def_thunks = model_has_set_def_thunks(env) };
}

pub fn deinit(self: *Compiler) void {
    assert(self.code.items.len == self.spans.items.len);
    assert(self.next_local <= max_unit_locals);
    mem_util.deinit_fields(self, self.gpa);
}

pub fn compile_model(self: *Compiler) error{OutOfMemory}!CompiledModel {
    assert(self.env.frozen);
    assert(self.code.items.len == 0);
    const env = self.env;
    var parallel_safe = env.any_shadowed_ops == 0 and
        env.possible.items.len == 0 and
        env.postconditions.items.len == 0;
    const invs = try self.compile_preds(env.invariants.items, false, true, &parallel_safe);
    errdefer self.gpa.free(invs);
    const cons = try self.compile_preds(env.constraints.items, false, false, &parallel_safe);
    errdefer self.gpa.free(cons);
    const acons = try self.compile_preds(
        env.action_constraints.items,
        true,
        false,
        &parallel_safe,
    );
    errdefer self.gpa.free(acons);
    const imps = try self.compile_preds(env.implied_actions.items, true, false, &parallel_safe);
    errdefer self.gpa.free(imps);
    var view_c: ?CompiledPred = null;
    if (env.view) |vp| {
        view_c = try self.compile_one_pred(vp, false, false, null, &parallel_safe);
    }
    const acts = try self.compile_actions(&parallel_safe);
    errdefer self.gpa.free(acts);
    if (env.symmetry) |sp| {
        const mi = self.note_mask(MaskAnalyzer.analyze(env, sp.node, sp.env, false));
        if (!mi.parallel_safe) parallel_safe = false;
    }
    for (env.init_preds.items) |ip| {
        const mi = self.note_mask(MaskAnalyzer.analyze(env, ip.node, ip.env, true));
        if (!mi.parallel_safe) parallel_safe = false;
    }
    for (env.implied_inits.items) |ip| {
        const mi = self.note_mask(MaskAnalyzer.analyze(env, ip.node, ip.env, false));
        if (!mi.parallel_safe) parallel_safe = false;
    }
    try self.compile_pending_rec_defs();
    return self.finish_model(invs, cons, acons, imps, view_c, acts, parallel_safe);
}

pub fn compile_host_exprs(
    self: *Compiler,
    preds: []const eval.Pred,
    allow_nxt: []const bool,
) error{OutOfMemory}!CompiledModel {
    assert(self.env.frozen);
    assert(preds.len == allow_nxt.len);
    const invs = try self.gpa.alloc(CompiledPred, preds.len);
    errdefer self.gpa.free(invs);
    for (preds, allow_nxt, invs) |p, nxt, *dst| {
        const start = self.code.items.len;
        const entry = try self.compile_unit_expr(p.node, p.env, nxt, false);
        const clen: u32 = if (entry == invalid_pc) 0 else @intCast(self.code.items.len - start);
        dst.* = .{ .entry = entry, .code_len = clen, .source_node = p.node };
    }
    try self.compile_pending_rec_defs();
    return self.finish_model(invs, &.{}, &.{}, &.{}, null, &.{}, true);
}

pub fn finish_model(
    self: *Compiler,
    invs: []CompiledPred,
    cons: []CompiledPred,
    acons: []CompiledPred,
    imps: []CompiledPred,
    view_c: ?CompiledPred,
    acts: []CompiledAction,
    parallel_safe: bool,
) error{OutOfMemory}!CompiledModel {
    assert(self.code.items.len == self.spans.items.len);
    assert(self.range_sets.items.len <= packed_row.max_range_caches);
    const inv_masks = build_var_inv_masks(invs);
    var m = try self.take_base_model();
    errdefer free_slice_fields(&m, self.gpa);
    m.inv_clauses = try self.inv_clauses.toOwnedSlice(self.gpa);
    m.range_sets = try self.range_sets.toOwnedSlice(self.gpa);
    m.range_var_masks = build_range_var_masks(m.inv_clauses);
    m.invariants = invs;
    m.constraints = cons;
    m.action_constraints = acons;
    m.implied_actions = imps;
    m.view = view_c;
    m.actions = acts;
    m.var_read_inv_mask = inv_masks.var_inv;
    m.var_subset_univ = self.var_subset_univ;
    m.inv_always_check_mask = inv_masks.always_mask;
    m.parallel_safe = parallel_safe;
    return m;
}

/// Moves the unit's code, spans, constants and rec-def lists out of `self` into a model.
pub fn take_base_model(self: *Compiler) error{OutOfMemory}!CompiledModel {
    assert(self.code.items.len == self.spans.items.len);
    if (self.oom) return error.OutOfMemory;
    var m: CompiledModel = .empty;
    errdefer free_slice_fields(&m, self.gpa);
    m.code = try self.code.toOwnedSlice(self.gpa);
    m.spans = try self.spans.toOwnedSlice(self.gpa);
    m.consts = try self.consts.toOwnedSlice(self.gpa);
    m.def_keys = try self.def_keys.toOwnedSlice(self.gpa);
    m.field_names = try self.field_names.toOwnedSlice(self.gpa);
    m.rec_defs = try self.rec_defs.toOwnedSlice(self.gpa);
    m.ps_filters = try self.ps_filters.toOwnedSlice(self.gpa);
    m.dead_ranges = try self.dead_ranges.toOwnedSlice(self.gpa);
    return m;
}

pub fn build_var_inv_masks(invs: []const CompiledPred) struct {
    var_inv: [64]u64,
    always_mask: u64,
} {
    assert(invs.len <= std.math.maxInt(u32));
    var var_inv: [64]u64 = @splat(0);
    var always_mask: u64 = 0;
    for (invs, 0..) |inv, j| {
        if (j >= 64) break;
        const jbit = @as(u64, 1) << @intCast(j);
        if (!inv.masks_closed or !inv.is_pure_total) {
            always_mask |= jbit;
        } else {
            var m = inv.read_cur_mask;
            while (m != 0) {
                const v: u6 = @intCast(@ctz(m));
                var_inv[v] |= jbit;
                m &= m - 1;
            }
        }
    }
    return .{ .var_inv = var_inv, .always_mask = always_mask };
}

pub fn build_range_var_masks(clauses: []const CompiledInvClause) [packed_row.max_range_caches]u64 {
    assert(clauses.len <= std.math.maxInt(u32));
    var rmasks: [packed_row.max_range_caches]u64 = @splat(0);
    for (clauses) |cl| {
        if (cl.range_cache_idx < packed_row.max_range_caches and cl.target_var < 64) {
            rmasks[cl.range_cache_idx] |= (@as(u64, 1) << @intCast(cl.target_var));
        }
    }
    assert(rmasks.len == packed_row.max_range_caches);
    return rmasks;
}

pub fn compile_live_atoms(
    self: *Compiler,
    specs: []const LiveAtomSpec,
) error{OutOfMemory}!LiveCompiled {
    assert(self.env.frozen);
    assert(self.code.items.len == 0);
    const plans = try self.gpa.alloc(LiveAtomPlan, specs.len);
    errdefer self.gpa.free(plans);
    for (specs, 0..) |sp, k| {
        plans[k] = try self.compile_one_live_atom(sp);
    }
    try self.compile_pending_rec_defs();
    if (self.oom) return error.OutOfMemory;
    return .{ .model = try self.take_base_model(), .atoms = plans };
}

/// True when `scope_id` is root or a single-level INSTANCE whose declared variables all
/// resolve identically (without WITH remapping) to root state variables.
pub fn inst_vars_are_root_vars(self: *const Compiler, scope_id: u32) bool {
    assert(scope_id < self.env.scopes.items.len);
    assert(self.env.frozen);
    const sc = self.env.scopes.items[scope_id];
    if (sc.inst == invalid) return true;
    if (sc.base != scope_id) return false;
    if (self.env.scopes.items[self.env.scope_of(sc.subst_env)].inst != invalid) return false;
    const inst = self.env.store.insts.items[sc.inst];
    const subs = AstStore.get_slice(ast.Subst, &self.env.store.substs, inst.substs);
    var stk: [32]ast.ModuleId = undefined;
    var sp_m: usize = 1;
    stk[0] = sc.module;
    var visited: usize = 0;
    while (sp_m > 0) : (visited += 1) {
        if (visited >= 64) return false;
        sp_m -= 1;
        const mid = stk[sp_m];
        var it = self.env.mod_syms.items[mid].iterator();
        while (it.next()) |e| {
            if (e.value_ptr.kind != .variable) continue;
            const name = e.key_ptr.*;
            if (!self.env.var_index.contains(name)) return false;
            for (subs) |sub| {
                if (sub.target == name) return false;
            }
        }
        const m = self.env.store.modules.items[mid];
        const exts = AstStore.get_slice(ast.StrId, &self.env.store.str_ids, m.extends);
        for (exts) |en| {
            const em = self.env.mod_by_name.get(en) orelse continue;
            if (sp_m >= stk.len) return false;
            stk[sp_m] = em;
            sp_m += 1;
        }
    }
    return true;
}

pub fn compile_one_live_atom(self: *Compiler, sp: LiveAtomSpec) error{OutOfMemory}!LiveAtomPlan {
    assert(self.env.frozen);
    assert(self.code.items.len == self.spans.items.len);
    var plan: LiveAtomPlan = .{};
    if (sp.kind == .skip or sp.node == invalid or sp.env >= self.env.cells.items.len) {
        return plan;
    }
    if (sp.kind == .enabled) {
        if (self.env.var_count() > max_mask_vars) return plan;
        if (!self.inst_vars_are_root_vars(self.env.scope_of(sp.env))) return plan;
        const en = self.env.node(sp.node);
        if (en != .op or en.op.kind != .enabled or en.op.args.len != 1) return plan;
        const inner_id = self.env.node_ids(en.op.args)[0];
        const inner = self.env.node(inner_id);
        const act_node: NodeId = if (inner == .op and inner.op.kind == .angle_act and
            inner.op.args.len == 2)
        blk: {
            const aargs = self.env.node_ids(inner.op.args);
            const vlen_opt = self.env.resolve_unchanged_vars(
                aargs[1],
                sp.env,
                &plan.changed_vars,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return plan;
            };
            plan.changed_len = vlen_opt orelse return plan;
            break :blk aargs[0];
        } else blk: {
            plan.enabled_plain = true;
            break :blk inner_id;
        };
        const mi = self.note_mask(MaskAnalyzer.analyze(self.env, act_node, sp.env, true));
        if (self.oom) return error.OutOfMemory;
        if (!mi.parallel_safe) return plan;
        const entry = try self.compile_unit_action(act_node, sp.env);
        if (entry != invalid_pc) {
            plan.entry = entry;
            plan.code_len = @as(u32, @intCast(self.code.items.len)) - entry;
            plan.is_enabled = true;
        }
        self.env.reset_scratch();
        return plan;
    }
    const is_val = sp.kind == .value_expr;
    const allow_nxt = sp.kind == .action_pred;
    const mi = self.note_mask(MaskAnalyzer.analyze(self.env, sp.node, sp.env, allow_nxt));
    if (self.oom) return error.OutOfMemory;
    if (!mi.parallel_safe) return plan;
    plan.entry = try self.compile_unit_expr(sp.node, sp.env, allow_nxt, !is_val);
    if (plan.entry != invalid_pc) {
        plan.code_len = @as(u32, @intCast(self.code.items.len)) - plan.entry;
        plan.is_value = is_val;
    }
    self.env.reset_scratch();
    return plan;
}

pub const SeenClause = struct { node: NodeId, env: u32 };

pub fn compile_preds(
    self: *Compiler,
    preds: []const eval.Pred,
    allow_nxt: bool,
    dedup_clauses: bool,
    parallel_safe: *bool,
) error{OutOfMemory}![]CompiledPred {
    assert(self.code.items.len == self.spans.items.len);
    assert(preds.len <= std.math.maxInt(u32));
    const out = try self.gpa.alloc(CompiledPred, preds.len);
    errdefer self.gpa.free(out);
    var seen: std.ArrayList(SeenClause) = .empty;
    defer seen.deinit(self.gpa);
    for (preds, 0..) |p, k| {
        out[k] = try self.compile_one_pred(
            p,
            allow_nxt,
            true,
            if (dedup_clauses) &seen else null,
            parallel_safe,
        );
    }
    return out;
}

pub fn compile_one_pred(
    self: *Compiler,
    p: eval.Pred,
    allow_nxt: bool,
    want_bool: bool,
    seen: ?*std.ArrayList(SeenClause),
    parallel_safe: *bool,
) error{OutOfMemory}!CompiledPred {
    assert(p.node != invalid);
    assert(p.env < self.env.cells.items.len);
    const mi = self.note_mask(MaskAnalyzer.analyze(self.env, p.node, p.env, false));
    if (!mi.parallel_safe) parallel_safe.* = false;
    var cp: CompiledPred = .{
        .source_node = p.node,
        .read_cur_mask = mi.read_cur,
        .read_nxt_mask = mi.read_nxt,
        .masks_closed = mi.closed,
        .is_pure_total = mi.pure_total,
    };
    if (self.env.any_shadowed_ops != 0 or !mi.parallel_safe) return cp;
    cp.entry = try self.compile_unit_expr(p.node, p.env, allow_nxt, want_bool);
    if (cp.entry != invalid_pc) {
        cp.code_len = @as(u32, @intCast(self.code.items.len)) - cp.entry;
    }
    if (!allow_nxt and want_bool and cp.entry != invalid_pc and
        cp.masks_closed and cp.is_pure_total)
    {
        try self.compile_pred_clauses(&cp, p.node, p.env, seen);
    }
    self.env.reset_scratch();
    return cp;
}

pub const ClauseItem = struct {
    node: NodeId,
    env: u32,
    q_arity: u8 = 0,
    q_names: [2]StrId = .{ invalid, invalid },
    q_doms: [2]ValueId = .{ none, none },
    q_span: NodeId = invalid,
};

pub fn unwrap_pure_node(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
) error{OutOfMemory}!ClauseItem {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    var cur: ClauseItem = .{ .node = root, .env = root_env };
    var hops: u32 = 0;
    while (hops < 8) : (hops += 1) {
        const e = self.env.node(cur.node);
        if (e == .label) {
            cur.node = e.label.body;
            continue;
        }
        if (e == .ident) {
            if ((try self.resolve_var_id(e.ident.name, e.ident.module_alias, cur.env)) != null) {
                return cur;
            }
            const exp = self.env.expand_goal(cur.node, cur.env) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return cur,
            };
            if (exp) |ex| {
                if (ex.def != invalid and
                    (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
                {
                    return cur;
                }
                cur = .{ .node = ex.node, .env = ex.env };
                continue;
            }
        }
        return cur;
    }
    return cur;
}

pub fn collect_pred_conjuncts(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
    out: *[32]ClauseItem,
) error{OutOfMemory}!?usize {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    var stk: [64]ClauseItem = undefined;
    var sp: usize = 1;
    stk[0] = .{ .node = root, .env = root_env };
    var count: usize = 0;
    var hops: u32 = 0;
    while (sp > 0 and hops < 128) : (hops += 1) {
        sp -= 1;
        const cur = try self.unwrap_pure_node(stk[sp].node, stk[sp].env);
        const e = self.env.node(cur.node);
        if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
            const args = self.env.node_ids(e.op.args);
            if (args.len == 0 or sp + args.len > stk.len) return null;
            var k = args.len;
            while (k > 0) : (sp += 1) {
                k -= 1;
                stk[sp] = .{ .node = args[k], .env = cur.env };
            }
            continue;
        }
        if (count >= out.len) return null;
        out[count] = cur;
        count += 1;
    }
    if (sp > 0 or count == 0) return null;
    return count;
}

pub fn eval_pure_const_node(
    self: *Compiler,
    node: NodeId,
    env_id: u32,
) error{OutOfMemory}!?ValueId {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    if (!self.allow_const_fold) return null;
    const mi = self.note_mask(MaskAnalyzer.analyze(self.env, node, env_id, false));
    if (!mi.parallel_safe or !mi.closed or !mi.pure_total or
        mi.read_cur != 0 or mi.read_nxt != 0) return null;
    return eval_const_node(self.env, node, env_id);
}

pub fn promote_const_or_null(self: *Compiler, val: ValueId) error{OutOfMemory}!?ValueId {
    assert(val != none);
    assert(self.env.pool.consistent());
    return self.env.pool.promote(val) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => blk: {
            self.env.pool.err_msg.clearRetainingCapacity();
            break :blk null;
        },
    };
}

pub fn eval_promoted_const(self: *Compiler, node: NodeId, env_id: u32) error{OutOfMemory}!?ValueId {
    const raw = (try self.eval_pure_const_node(node, env_id)) orelse return null;
    if (!safe_to_promote_const(&self.env.pool, raw, false)) return null;
    return self.promote_const_or_null(raw);
}

pub fn intern_range_set(self: *Compiler, rset: ValueId) error{OutOfMemory}!u16 {
    assert(rset != none);
    assert(!ValuePool.is_scratch(rset));
    assert(self.range_sets.items.len <= packed_row.max_range_caches);
    for (self.range_sets.items, 0..) |existing, i| {
        if (existing == rset) return @intCast(i);
    }
    if (self.range_sets.items.len >= packed_row.max_range_caches) return invalid_u16;
    const idx: u16 = @intCast(self.range_sets.items.len);
    try self.range_sets.append(self.gpa, rset);
    return idx;
}

pub fn has_seen_clause(seen: []const SeenClause, node: NodeId, env: u32) bool {
    assert(node != invalid);
    assert(seen.len <= 1024);
    for (seen) |sc| {
        if (sc.node == node and sc.env == env) return true;
    }
    return false;
}

pub fn try_split_forall_conj(
    self: *Compiler,
    it: ClauseItem,
    out: *[32]ClauseItem,
    count: *usize,
) error{OutOfMemory}!bool {
    assert(it.q_arity == 0);
    assert(it.node != invalid);
    assert(count.* <= out.len);
    const qp = (try self.extract_forall_parts(it)) orelse return false;
    const dom1 = (try self.eval_promoted_const(qp.sets[0].node, qp.sets[0].env)) orelse
        return false;
    if (!self.env.pool.is_set(dom1) or !self.env.pool.enumerable(dom1)) return false;
    var dom2: ValueId = none;
    if (qp.arity == 2) {
        dom2 = (try self.eval_promoted_const(qp.sets[1].node, qp.sets[1].env)) orelse
            return false;
        if (!self.env.pool.is_set(dom2) or !self.env.pool.enumerable(dom2)) return false;
    }
    var sub: [32]ClauseItem = undefined;
    const sn = (try self.collect_pred_conjuncts(qp.body.node, qp.body.env, &sub)) orelse
        return false;
    if (sn < 2 or count.* + sn > out.len) return false;
    var all_mask: u64 = 0;
    var sub_masks: [32]u64 = @splat(0);
    for (sub[0..sn], 0..) |s, si| {
        const smi = self.note_mask(MaskAnalyzer.analyze_with_bounds(
            self.env,
            s.node,
            s.env,
            false,
            qp.names[0..qp.arity],
        ));
        if (!smi.parallel_safe or !smi.closed or !smi.pure_total) return false;
        sub_masks[si] = smi.read_cur;
        all_mask |= smi.read_cur;
    }
    var n_narrow: usize = 0;
    for (sub_masks[0..sn]) |sm| {
        if (sm != all_mask) n_narrow += 1;
    }
    if (n_narrow < 2) return false;
    for (sub[0..sn]) |s| {
        out[count.*] = .{
            .node = s.node,
            .env = s.env,
            .q_arity = qp.arity,
            .q_names = qp.names,
            .q_doms = .{ dom1, dom2 },
            .q_span = it.node,
        };
        count.* += 1;
    }
    return true;
}

pub fn compile_unit_forall_const(
    self: *Compiler,
    body: NodeId,
    body_env: u32,
    names: []const StrId,
    doms: []const ValueId,
    span: NodeId,
) error{OutOfMemory}!u32 {
    assert(body != invalid);
    assert(names.len >= 1);
    assert(names.len <= 2);
    assert(doms.len == names.len);
    assert(span != invalid);
    self.reset_unit(false, false);
    const entry: u32 = @intCast(self.code.items.len);
    var init_pcs: [2]u32 = undefined;
    var body_rels: [2]u16 = undefined;
    var head: u16 = 0;
    for (names, 0..) |nm, k| {
        const slot = self.alloc_locals(1) orelse return rollback_checked(self);
        const cid = (try self.intern_const(doms[k])) orelse return rollback_checked(self);
        _ = try self.emit(.{ .op = .load_const, .a = cid }, span);
        init_pcs[k] = try self.emit(.{ .op = .quant_init, .flags = 1, .a = slot }, span);
        body_rels[k] = self.rel_pc();
        head = (try self.bind_slot(nm, head, slot)) orelse return rollback_checked(self);
    }
    try self.push_task(.{ .kind = .expr, .node = body, .env = body_env, .bind_limit = head });
    try self.run_tasks();
    if (self.aborted) return rollback_checked(self);
    var k: usize = names.len;
    while (k > 0) {
        k -= 1;
        const npc = try self.emit(.{ .op = .quant_next, .flags = 1, .b = body_rels[k] }, span);
        const end_rel = self.rel_pc();
        self.code.items[init_pcs[k]].b = end_rel;
        self.code.items[npc].a = end_rel;
    }
    _ = try self.emit(.{ .op = .ret_bool }, body);
    return if (self.aborted) try rollback_checked(self) else entry;
}

pub fn expand_pred_items(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
    out: *[32]ClauseItem,
) error{OutOfMemory}!?usize {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    var raw: [32]ClauseItem = undefined;
    const rn = (try self.collect_pred_conjuncts(root, root_env, &raw)) orelse return null;
    var count: usize = 0;
    for (raw[0..rn]) |it| {
        if (try self.try_split_forall_conj(it, out, &count)) continue;
        if (count >= out.len) return null;
        out[count] = it;
        count += 1;
    }
    assert(count <= out.len);
    return count;
}
