//! CoreIR compiler setup, whole-model compilation and predicate conjunct expansion.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_comp_recshape = @import("general_ir_comp_recshape.zig");
const ir_total = @import("general_ir_total.zig");
const ir_types = @import("general_ir_types.zig");
const mem_util = @import("mem_util.zig");
const packed_row = @import("packed_row.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const CompiledModel = general_ir.CompiledModel;
const CompiledPred = ir_types.CompiledPred;
const CompiledAction = ir_types.CompiledAction;
const CompiledInvClause = ir_types.CompiledInvClause;
const ClauseItem = ir_comp_ctx.ClauseItem;
const SeenClause = ir_comp_ctx.SeenClause;
const LiveAtomPlan = general_ir.LiveAtomPlan;
const LiveAtomKind = general_ir.LiveAtomKind;
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const none = value.none;

pub fn init(
    gpa: std.mem.Allocator,
    model: *const core_ir.CoreModel,
    pool: *ValuePool,
    strings: *const intern.StringPool,
) Compiler {
    assert(model.var_names.len == model.var_count);
    assert(pool.consistent());
    var has_set_def_thunks = false;
    for (model.defs) |d| {
        if (d.params.len == 0 and !d.is_recursive and !d.impure and d.level == 1) {
            const tg = model.ir.tags[d.body];
            if (tg == .set_filter or tg == .set_map) {
                has_set_def_thunks = true;
                break;
            }
        }
    }
    return .{
        .gpa = gpa,
        .model = model,
        .pool = pool,
        .strings = strings,
        .ctx = .{ .gpa = gpa, .pool = pool },
        .has_set_def_thunks = has_set_def_thunks,
    };
}

pub fn deinit(self: *Compiler) void {
    assert(self.code.items.len == self.spans.items.len);
    assert(self.next_local <= ir_common.max_unit_locals);
    if (self.const_cache.len > 0) self.gpa.free(self.const_cache);
    self.const_cache = &.{};
    self.ctx.deinit();
    inline for (.{
        "code",          "spans",      "consts",      "def_keys",
        "field_names",   "tasks",      "binds",       "patches",
        "thunk_patches", "qf_ctxs",    "ff_ctxs",     "unroll_ctxs",
        "beta_ctxs",     "ho_ctxs",    "hf_ctxs",     "rf_ctxs",
        "qh_ctxs",       "op_ctxs",    "mf_ctxs",     "sfp_ctxs",
        "cf_ctxs",       "uc_ctxs",    "flat_except", "ev_ctxs",
        "inv_clauses",   "range_sets", "rec_defs",    "rec_exprs",
        "rec_caps",      "ps_filters", "dead_ranges",
    }) |nm| {
        @field(self, nm).deinit(self.gpa);
    }
}

fn ensure_const_cache(self: *Compiler) error{OutOfMemory}!void {
    const n = self.ir().consts.len;
    if (n == 0 or self.const_cache.len == n) return;
    assert(self.const_cache.len == 0);
    self.const_cache = try self.gpa.alloc(ValueId, n);
    @memset(self.const_cache, none);
}

fn group_roots(
    self: *const Compiler,
    kind: core_ir.PinsKind,
    out: *std.ArrayList(ExprId),
) error{OutOfMemory}!void {
    out.clearRetainingCapacity();
    for (self.model.groups) |g| {
        if (g.kind == kind) try out.append(self.gpa, g.root);
    }
}

fn has_group(self: *const Compiler, kind: core_ir.PinsKind) bool {
    for (self.model.groups) |g| {
        if (g.kind == kind) return true;
    }
    return false;
}

pub fn compile_model(self: *Compiler) error{OutOfMemory}!CompiledModel {
    assert(self.code.items.len == 0);
    assert(self.model.var_names.len == self.model.var_count);
    try ensure_const_cache(self);
    ir_comp_recshape.compute_fixed_rec_vars(self);
    ir_comp_recshape.compute_fixed_fcn_rec_vars(self);
    var parallel_safe = self.model.any_shadowed_ops == 0 and
        !has_group(self, .possible) and
        !has_group(self, .postcondition);
    var list: std.ArrayList(ExprId) = .empty;
    defer list.deinit(self.gpa);
    try group_roots(self, .invariant, &list);
    const invs = try self.compile_preds(list.items, false, true, &parallel_safe);
    errdefer self.gpa.free(invs);
    const histories = try @import("general_ir_comp_history.zig").compile(self, list.items, invs);
    errdefer self.gpa.free(histories);
    try group_roots(self, .constraint, &list);
    const cons = try self.compile_preds(list.items, false, false, &parallel_safe);
    errdefer self.gpa.free(cons);
    try group_roots(self, .action_constraint, &list);
    const acons = try self.compile_preds(list.items, true, false, &parallel_safe);
    errdefer self.gpa.free(acons);
    try group_roots(self, .implied_action, &list);
    const imps = try self.compile_preds(list.items, true, false, &parallel_safe);
    errdefer self.gpa.free(imps);
    var view_c: ?CompiledPred = null;
    for (self.model.groups) |g| {
        if (g.kind == .view) {
            view_c = try self.compile_one_pred(g.root, false, false, null, &parallel_safe);
            break;
        }
    }
    try group_roots(self, .action, &list);
    const acts = try self.compile_actions(list.items, &parallel_safe);
    errdefer self.gpa.free(acts);
    for (self.model.groups) |g| {
        switch (g.kind) {
            .symmetry, .implied_init => {
                if (!self.analyze_mask(g.root, false).parallel_safe) parallel_safe = false;
            },
            .init => {
                if (!self.analyze_mask(g.root, true).parallel_safe) parallel_safe = false;
            },
            else => {},
        }
    }
    try self.compile_pending_rec_defs();
    var result = try self.finish_model(invs, cons, acons, imps, view_c, acts, parallel_safe);
    result.histories = histories;
    return result;
}

pub fn compile_host_exprs(
    self: *Compiler,
    allow_nxt: []const bool,
) error{OutOfMemory}!CompiledModel {
    assert(self.model.groups.len == allow_nxt.len);
    assert(self.code.items.len == 0);
    try ensure_const_cache(self);
    const invs = try self.gpa.alloc(CompiledPred, allow_nxt.len);
    errdefer self.gpa.free(invs);
    for (self.model.groups, allow_nxt, invs) |g, nxt, *dst| {
        const start = self.code.items.len;
        const entry = try self.compile_unit_expr(g.root, nxt, false);
        const clen: u32 = if (entry == invalid_pc) 0 else @intCast(self.code.items.len - start);
        dst.* = .{ .entry = entry, .code_len = clen };
    }
    try self.compile_pending_rec_defs();
    return self.finish_model(invs, &.{}, &.{}, &.{}, null, &.{}, true);
}

pub fn compile_live_atoms(
    self: *Compiler,
    kinds: []const LiveAtomKind,
) error{OutOfMemory}!struct { model: CompiledModel, atoms: []LiveAtomPlan } {
    assert(self.model.groups.len >= kinds.len);
    assert(self.code.items.len == 0);
    try ensure_const_cache(self);
    var var_tys: [ir_total.max_vars]ir_total.AbsTy = undefined;
    try ir_total.collect_inv_var_tys(self, &var_tys);
    const plans = try self.gpa.alloc(LiveAtomPlan, kinds.len);
    errdefer self.gpa.free(plans);
    for (self.model.groups[0..kinds.len], kinds, plans) |g, kind, *plan| {
        plan.* = try compile_one_live_atom(self, g.root, kind);
        plan.may_error = switch (kind) {
            .skip => false,
            .enabled => try ir_total.live_atom_may_error(self, &var_tys, g.root, false),
            .action_pred => try ir_total.live_atom_may_error(self, &var_tys, g.root, true),
            else => g.may_error and
                try ir_total.live_atom_may_error(self, &var_tys, g.root, false),
        };
    }
    try self.compile_pending_rec_defs();
    if (self.oom) return error.OutOfMemory;
    return .{ .model = try self.take_base_model(), .atoms = plans };
}

fn compile_one_live_atom(
    self: *Compiler,
    root: ExprId,
    kind: LiveAtomKind,
) error{OutOfMemory}!LiveAtomPlan {
    assert(root < self.ir().tags.len);
    var plan: LiveAtomPlan = .{};
    if (kind == .skip) return plan;
    if (kind == .enabled) {
        if (self.model.var_count > general_ir.max_mask_vars) return plan;
        if (self.tag_of(root) != .op or self.op_of(root) != .enabled) return plan;
        const eargs = self.ids_of(root);
        if (eargs.len != 1) return plan;
        const inner = eargs[0];
        const act_expr: ExprId = if (self.tag_of(inner) == .op and
            self.op_of(inner) == .angle_act and self.ids_of(inner).len == 2)
        blk: {
            const aargs = self.ids_of(inner);
            plan.changed_len = self.extract_changed_vars(aargs[1], &plan.changed_vars) orelse
                return plan;
            break :blk aargs[0];
        } else blk: {
            plan.enabled_plain = true;
            break :blk inner;
        };
        if (!self.analyze_mask(act_expr, true).parallel_safe) return plan;
        const mask = @import("general_ir_comp_pure.zig").enabled_mask;
        if (mask(self, act_expr, plan.changed_vars[0..plan.changed_len])) |mi| {
            plan.read_cur_mask = mi.read_cur;
            plan.generator_closed = mi.read_nxt == 0 and
                @popCount(mi.write) == self.model.var_count;
        }
        plan.is_enabled = true;
        const entry = try self.compile_unit_action_mode(act_expr, true);
        if (entry != invalid_pc) {
            plan.entry = entry;
            plan.code_len = @as(u32, @intCast(self.code.items.len)) - entry;
        }
        return plan;
    }
    const is_val = kind == .value_expr;
    const allow_nxt = kind == .action_pred;
    if (!self.analyze_mask(root, allow_nxt).parallel_safe) return plan;
    plan.entry = try self.compile_unit_expr(root, allow_nxt, !is_val);
    if (plan.entry != invalid_pc) {
        plan.code_len = @as(u32, @intCast(self.code.items.len)) - plan.entry;
        plan.is_value = is_val;
    }
    return plan;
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
    errdefer ir_common.free_slice_fields(&m, self.gpa);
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

pub fn take_base_model(self: *Compiler) error{OutOfMemory}!CompiledModel {
    assert(self.code.items.len == self.spans.items.len);
    if (self.oom) return error.OutOfMemory;
    var m: CompiledModel = .empty;
    errdefer ir_common.free_slice_fields(&m, self.gpa);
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
    return rmasks;
}

pub fn compile_preds(
    self: *Compiler,
    roots: []const ExprId,
    allow_nxt: bool,
    dedup_clauses: bool,
    parallel_safe: *bool,
) error{OutOfMemory}![]CompiledPred {
    assert(self.code.items.len == self.spans.items.len);
    const out = try self.gpa.alloc(CompiledPred, roots.len);
    errdefer self.gpa.free(out);
    var seen: std.ArrayList(SeenClause) = .empty;
    defer seen.deinit(self.gpa);
    for (roots, 0..) |root, k| {
        out[k] = try self.compile_one_pred(
            root,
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
    root: ExprId,
    allow_nxt: bool,
    want_bool: bool,
    seen: ?*std.ArrayList(SeenClause),
    parallel_safe: *bool,
) error{OutOfMemory}!CompiledPred {
    assert(root < self.ir().tags.len);
    const mi = self.analyze_mask(root, allow_nxt);
    if (!mi.parallel_safe) parallel_safe.* = false;
    var cp: CompiledPred = .{
        .read_cur_mask = mi.read_cur,
        .read_nxt_mask = mi.read_nxt,
        .masks_closed = mi.closed,
        .is_pure_total = mi.pure_total,
    };
    if (self.model.any_shadowed_ops != 0 or !mi.parallel_safe) return cp;
    cp.entry = try self.compile_unit_expr(root, allow_nxt, want_bool);
    if (cp.entry != invalid_pc) {
        cp.code_len = @as(u32, @intCast(self.code.items.len)) - cp.entry;
    }
    if (!allow_nxt and want_bool and cp.entry != invalid_pc and
        cp.masks_closed and cp.is_pure_total)
    {
        try self.compile_pred_clauses(&cp, root, seen);
    }
    return cp;
}

pub fn collect_pred_conjuncts(
    self: *const Compiler,
    root: ExprId,
    out: *[32]ClauseItem,
) ?usize {
    assert(root < self.ir().tags.len);
    var stk: [64]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var count: usize = 0;
    var hops: u32 = 0;
    while (sp > 0 and hops < 128) : (hops += 1) {
        sp -= 1;
        const cur = self.unwrap_pure_expr(stk[sp]);
        if (self.tag_of(cur) == .op and self.op_of(cur) == .and_) {
            const args = self.ids_of(cur);
            if (args.len == 0 or sp + args.len > stk.len) return null;
            var k = args.len;
            while (k > 0) : (sp += 1) {
                k -= 1;
                stk[sp] = args[k];
            }
            continue;
        }
        if (count >= out.len) return null;
        out[count] = .{ .expr = cur };
        count += 1;
    }
    if (sp > 0 or count == 0) return null;
    return count;
}

pub fn eval_pure_const_expr(self: *Compiler, expr: ExprId) error{OutOfMemory}!?ValueId {
    assert(expr < self.ir().tags.len);
    if (!self.allow_const_fold) return null;
    const mi = self.analyze_mask(expr, false);
    if (!mi.parallel_safe or !mi.closed or mi.read_cur != 0 or mi.read_nxt != 0) return null;
    const saved_err = self.pool.err_msg.items.len;
    defer self.pool.restore_err_len(saved_err);
    const val = core_eval.eval_const_bounded(
        self.gpa,
        self.model,
        self.pool,
        &self.ctx,
        expr,
        ir_common.const_fold_budget,
    ) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.MayErrorSoundnessViolation => null,
    };
    return val;
}

pub fn promote_const_or_null_mode(
    self: *Compiler,
    val: ValueId,
    preserve_derived: bool,
) error{OutOfMemory}!?ValueId {
    assert(val != none);
    assert(self.pool.consistent());
    const res = if (preserve_derived)
        self.pool.promote_preserve_derived(val)
    else
        self.pool.promote(val);
    return res catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => blk: {
            self.pool.err_msg.clearRetainingCapacity();
            break :blk null;
        },
    };
}

pub fn promote_const_or_null(self: *Compiler, val: ValueId) error{OutOfMemory}!?ValueId {
    return promote_const_or_null_mode(self, val, false);
}

pub fn eval_promoted_const(self: *Compiler, expr: ExprId) error{OutOfMemory}!?ValueId {
    const raw = (try self.eval_pure_const_expr(expr)) orelse return null;
    if (!self.safe_to_promote_const(raw, false)) return null;
    return self.promote_const_or_null(raw);
}

pub fn eval_promoted_const_set(
    self: *Compiler,
    expr: ExprId,
    max_elems: u16,
) error{OutOfMemory}!?ValueId {
    assert(expr < self.ir().tags.len);
    assert(max_elems > 0);
    const raw = (try self.eval_pure_const_expr(expr)) orelse return null;
    if (!self.pool.is_set(raw) or !self.pool.enumerable(raw)) return null;
    const ub = Compiler.bounded_set_upper(self.pool, raw, max_elems) orelse return null;
    if (ub == 0) return null;
    const en = self.pool.elems(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.pool.err_msg.clearRetainingCapacity();
            return null;
        },
    };
    const cnt = self.pool.elem_count(en);
    if (cnt == 0 or cnt > max_elems) return null;
    return self.promote_const_or_null(en);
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

pub fn has_seen_clause(seen: []const SeenClause, expr: ExprId) bool {
    assert(expr < std.math.maxInt(u32));
    for (seen) |sc| {
        if (sc.expr == expr) return true;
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
    assert(it.expr < self.ir().tags.len);
    assert(count.* <= out.len);
    const qp = self.extract_forall_parts(it) orelse return false;
    const doms = (try @import("general_ir_comp_clauses.zig").eval_forall_doms(
        self,
        qp.sets,
        qp.arity,
    )) orelse return false;
    const dom1 = doms[0];
    const dom2 = doms[1];
    var sub: [32]ClauseItem = undefined;
    const sn = self.collect_pred_conjuncts(qp.body, &sub) orelse return false;
    if (sn < 2 or count.* + sn > out.len) return false;
    var all_mask: u64 = 0;
    var sub_masks: [32]u64 = @splat(0);
    for (sub[0..sn], 0..) |s, si| {
        const smi = self.analyze_mask_bounds(s.expr, false, qp.syms[0..qp.arity]);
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
            .expr = s.expr,
            .q_arity = qp.arity,
            .q_syms = qp.syms,
            .q_doms = .{ dom1, dom2 },
            .q_span = it.expr,
        };
        count.* += 1;
    }
    return true;
}

pub fn compile_unit_forall_const(
    self: *Compiler,
    body: ExprId,
    syms: []const SymId,
    doms: []const ValueId,
    span: ExprId,
) error{OutOfMemory}!u32 {
    assert(body < self.ir().tags.len);
    assert(syms.len >= 1);
    assert(syms.len <= 2);
    assert(doms.len == syms.len);
    self.reset_unit(false, false);
    const entry: u32 = @intCast(self.code.items.len);
    var init_pcs: [2]u32 = undefined;
    var body_rels: [2]u16 = undefined;
    var head: u16 = 0;
    for (syms, 0..) |sym, k| {
        const slot = self.alloc_locals(1) orelse return self.rollback_checked();
        const cid = (try self.intern_const(doms[k])) orelse return self.rollback_checked();
        _ = try self.emit(.{ .op = .load_const, .a = cid }, span);
        init_pcs[k] = try self.emit(.{ .op = .quant_init, .flags = 1, .a = slot }, span);
        body_rels[k] = self.rel_pc();
        head = (try self.bind_slot(sym, head, slot)) orelse return self.rollback_checked();
    }
    try self.push_task(.{ .kind = .expr, .expr = body, .bind_limit = head });
    try self.run_tasks();
    if (self.aborted) return self.rollback_checked();
    var k: usize = syms.len;
    while (k > 0) {
        k -= 1;
        const npc = try self.emit(.{ .op = .quant_next, .flags = 1, .b = body_rels[k] }, span);
        const end_rel = self.rel_pc();
        self.code.items[init_pcs[k]].b = end_rel;
        self.code.items[npc].a = end_rel;
    }
    _ = try self.emit(.{ .op = .ret_bool }, body);
    return if (self.aborted) try self.rollback_checked() else entry;
}

pub fn expand_pred_items(
    self: *Compiler,
    root: ExprId,
    out: *[32]ClauseItem,
) error{OutOfMemory}!?usize {
    assert(root < self.ir().tags.len);
    var raw: [32]ClauseItem = undefined;
    const rn = self.collect_pred_conjuncts(root, &raw) orelse return null;
    var count: usize = 0;
    for (raw[0..rn]) |it| {
        if (try self.try_split_forall_conj(it, out, &count)) continue;
        if (count >= out.len) return null;
        out[count] = it;
        count += 1;
    }
    return count;
}

comptime {
    _ = mem_util;
    _ = stdlib;
}
