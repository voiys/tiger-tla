//! Temporal property setup, reuse snapshots and quantifier mark rewinding.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const levels = @import("eval_levels.zig");
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const m_init = @import("eval_init.zig");
const memo_stats = @import("eval_memo_stats.zig");
const m_setup_spec = @import("eval_setup_spec.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Error = value.Error;
const SetupError = ev_core.SetupError;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const frames_max: u32 = et.frames_max;
const Pred = et.Pred;
const EvalMark = et.EvalMark;
const ModelEnv = ev_core.ModelEnv;
const deinit = m_init.deinit;
const PropItem = m_setup_spec.PropItem;

pub fn setup_property_one(
    self: *ModelEnv,
    pname: StrId,
    work: *std.ArrayList(PropItem),
) SetupError!void {
    assert(pname != invalid);
    assert(work.items.len == 0);
    const d = try self.root_def(pname, "property");
    const is_thm = self.def_of(d.def).is_theorem;
    const body = try self.resolve_theorem_prop(d.def, d.env, pname);
    if (!is_thm) {
        const prop: Pred = .{ .name = pname, .node = body, .env = d.env };
        if (try self.check_const_pred(prop, "property")) return;
    }
    try work.append(self.gpa, .{
        .node = body,
        .env = d.env,
        .name = pname,
        .depth = 0,
    });
    var guard: u32 = 0;
    while (work.pop()) |item| : (guard += 1) {
        if (item.depth >= 512) return self.fail(
            "Stack overflow while evaluating the specification (recursion too deep).",
            .{},
        );
        if (guard > 1 << 20) return self.config_fail(
            "The property {s} is too large.",
            .{self.name_text(pname)},
        );
        try self.property_part(item, work);
    }
    assert(work.items.len == 0);
}

pub fn property_part(
    self: *ModelEnv,
    item: PropItem,
    work: *std.ArrayList(PropItem),
) SetupError!void {
    const n = item.node;
    const env = item.env;
    const name = item.name;
    const depth = item.depth;
    assert(n != invalid);
    assert(env < self.cells.items.len);
    const e = self.node(n);
    if (e == .bool_lit) {
        if (e.bool_lit) return;
        return self.config_fail(
            "The property of {s} is equal to FALSE",
            .{self.name_text(name)},
        );
    }
    if (e == .let_in) {
        const l = e.let_in;
        const lenv = try self.bind_let(l.defs, l.insts, env);
        return work.append(
            self.gpa,
            .{ .node = l.body, .env = lenv, .name = name, .depth = depth },
        );
    }
    if (e == .subexpr) {
        const sub = try self.resolve_subexpr(n, env);
        return work.append(
            self.gpa,
            .{ .node = sub.node, .env = sub.env, .name = name, .depth = depth + 1 },
        );
    }
    if (e == .quant and e.quant.is_forall and
        try self.unroll_prop_forall(e.quant, item, work))
    {
        return;
    }
    if (e == .op and try self.property_part_op(item, e.op, work)) return;
    if (e == .ident or e == .apply) {
        if (try self.property_part_expand(item, e == .ident, work)) return;
    }
    return self.property_leaf(n, env, name);
}

pub fn property_part_expand(
    self: *ModelEnv,
    item: PropItem,
    as_ident: bool,
    work: *std.ArrayList(PropItem),
) SetupError!bool {
    assert(item.node != invalid);
    assert(item.env < self.cells.items.len);
    const exp = (try self.expand_goal(item.node, item.env)) orelse {
        if (!as_ident) return false;
        const cp: Pred = .{ .name = item.name, .node = item.node, .env = item.env };
        return self.check_const_pred(cp, "property");
    };
    const nm = if (exp.def != invalid) exp.name else item.name;
    const is_thm = exp.def != invalid and self.def_of(exp.def).is_theorem;
    if (as_ident and exp.def != invalid and !is_thm) {
        const cp: Pred = .{ .name = nm, .node = exp.node, .env = exp.env };
        if (try self.check_const_pred(cp, "property")) return true;
    }
    const pnode = if (is_thm)
        try self.resolve_theorem_prop(exp.def, exp.env, nm)
    else
        exp.node;
    try work.append(
        self.gpa,
        .{ .node = pnode, .env = exp.env, .name = nm, .depth = item.depth + 1 },
    );
    return true;
}

pub fn property_leaf(self: *ModelEnv, n: NodeId, env: u32, name: StrId) SetupError!void {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    const mod = self.scopes.items[self.scope_of(env)].module;
    const info = try self.eval_level_opts(n, env, mod, &.{}, true);
    if (info.level <= 1) {
        return self.implied_inits.append(self.gpa, .{ .name = name, .node = n, .env = env });
    }
    if (info.level == 3) {
        return self.live_props.append(self.gpa, .{ .name = name, .node = n, .env = env });
    }
    assert(info.level == 2);
    return self.config_fail(
        "The property {s} is an action-level formula; TLC can only check action p" ++
            "roperties of the form [][A]_v.",
        .{self.name_text(name)},
    );
}

pub fn property_part_op(
    self: *ModelEnv,
    item: PropItem,
    o: @FieldType(ast.Expr, "op"),
    work: *std.ArrayList(PropItem),
) SetupError!bool {
    const n = item.node;
    const env = item.env;
    const name = item.name;
    assert(n != invalid);
    assert(env < self.cells.items.len);
    if (o.kind == .and_op or o.kind == .conj_list) {
        const args = self.node_ids(o.args);
        var k = args.len;
        while (k > 0) {
            k -= 1;
            try work.append(
                self.gpa,
                .{ .node = args[k], .env = env, .name = name, .depth = item.depth },
            );
        }
        return true;
    }
    if (o.kind != .always) return false;
    const arg = self.node_ids(o.args)[0];
    const ae = self.node(arg);
    if (ae == .op and ae.op.kind == .box_act) {
        try self.implied_actions.append(self.gpa, .{ .name = name, .node = arg, .env = env });
        return true;
    }
    const mod = self.scopes.items[self.scope_of(env)].module;
    const info = try self.eval_level_opts(arg, env, mod, &.{}, true);
    if (info.level < 2) {
        const nm = if (ae == .ident) ae.ident.name else name;
        try self.invariants.append(self.gpa, .{ .name = nm, .node = arg, .env = env });
        return true;
    }
    try self.live_props.append(self.gpa, .{ .name = name, .node = n, .env = env });
    return true;
}

/// Unrolls bounded `\A` over properties whose bound set evaluates in the empty state
/// (TLC's `SpecProcessor.processConfigProps` `OPCODE_bf`): an empty bound is a tautology
/// (exit 77) and each element unrolls into a separate property conjunct.
pub fn unroll_prop_forall(
    self: *ModelEnv,
    q: @FieldType(ast.Expr, "quant"),
    item: PropItem,
    work: *std.ArrayList(PropItem),
) SetupError!bool {
    const env = item.env;
    const name = item.name;
    assert(q.is_forall);
    assert(q.body != invalid);
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, q.bounds)) |b| {
        if (b.set_node == invalid or try self.level_of(b.set_node, env) >= 2) return false;
    }
    var envs: std.ArrayList(u32) = .empty;
    defer envs.deinit(self.gpa);
    self.pool.fault_origin = .ordinary;
    self.all_bindings(q.bounds, env, &envs) catch |err| switch (err) {
        error.EvalFailed => {
            if (self.pool.fault_origin == .module) return error.PropertyDomainFailed;
            self.abort();
            return false;
        },
        else => |e| return e,
    };
    if (envs.items.len == 0) {
        return self.config_fail(
            "Temporal formula is a tautology (its negation is unsatisfiable).",
            .{},
        );
    }
    if (envs.items.len > 1024) return false;
    var k = envs.items.len;
    while (k > 0) {
        k -= 1;
        try work.append(self.gpa, .{
            .node = q.body,
            .env = envs.items[k],
            .name = name,
            .depth = item.depth,
        });
    }
    return true;
}

/// Ends setup: every value a persistent binding refers to moves to the permanent arena, and
/// the cells, scopes and lazy functions built so far are kept across `reset_scratch`.
pub fn freeze(self: *ModelEnv) SetupError!void {
    assert(!self.frozen);
    for (self.cells.items) |*c| {
        if (c.kind == .val) c.a = try self.pool.promote_keep_lazy(c.a);
        c.cache = none;
    }
    self.cells_frozen = @intCast(self.cells.items.len);
    self.scopes_frozen = @intCast(self.scopes.items.len);
    self.lazy_frozen = @intCast(self.lazy_fns.items.len);
    self.lazy_vals_frozen = @intCast(self.lazy_state_vals.items.len);
    try self.node_cache.resize(self.gpa, self.store.nodes.items.len);
    @memset(self.node_cache.items, .{});
    self.frozen = true;
    try levels.setup_scope_constants(self);
    self.compiled = try general_ir.CompiledModel.build(self.gpa, self);
    self.reset_scratch();
    assert(self.frames.items.len == 0);
}

/// Appends a frozen local value binding chained onto `parent_env` for synthetic predicates.
pub fn bind_frozen_val(
    self: *ModelEnv,
    parent_env: u32,
    name: StrId,
    val: ValueId,
) error{OutOfMemory}!u32 {
    assert(self.frozen);
    assert(parent_env < self.cells_frozen);
    assert(name != invalid);
    assert(val != none);
    assert(self.cells.items.len == self.cells_frozen);
    const sc = self.scope_of(parent_env);
    const idx: u32 = @intCast(self.cells.items.len);
    try self.cells.append(self.gpa, .{
        .kind = .val,
        .name = name,
        .next = parent_env,
        .scope = sc,
        .a = val,
    });
    self.cells_frozen = @intCast(self.cells.items.len);
    return idx;
}

/// Grows `node_cache` to cover newly synthesized AST nodes after `freeze`.
pub fn sync_node_cache(self: *ModelEnv) error{OutOfMemory}!void {
    assert(self.frozen);
    assert(self.node_cache.items.len <= self.store.nodes.items.len);
    const old = self.node_cache.items.len;
    const target = self.store.nodes.items.len;
    if (target == old) return;
    try self.node_cache.resize(self.gpa, target);
    @memset(self.node_cache.items[old..], .{});
}

/// Installs a synthetic `Permutations(S_0) \cup ...` predicate on `self.symmetry` for
/// `--auto-symmetry`, keeping the exact AST shape expected by downstream direct-sym loaders.
pub fn install_auto_symmetry(
    self: *ModelEnv,
    strings: *intern.StringPool,
    store: *AstStore,
    sets: []const ValueId,
) error{OutOfMemory}!Pred {
    assert(self.frozen);
    assert(self.store == store);
    assert(sets.len > 0);
    assert(sets.len <= 8);
    assert(!strings.read_only);
    self.reset_scratch();
    const alias_sid = try strings.intern(self.gpa, "__tiger_auto_sym__");
    const perm_sid = try strings.intern(self.gpa, "Permutations");
    const pred_sid = try strings.intern(self.gpa, "__AutoSymmetry");
    self.auto_sym_alias = alias_sid;
    var cur_env = self.scopes.items[self.root_scope].root;
    var apply_nodes: [8]NodeId = undefined;
    for (sets, 0..) |set_val, i| {
        var name_buf: [32]u8 = undefined;
        const set_name = std.fmt.bufPrint(&name_buf, "__auto_sym_set_{d}", .{i}) catch unreachable;
        const set_sid = try strings.intern(self.gpa, set_name);
        const promoted = self.pool.promote(set_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        cur_env = try self.bind_frozen_val(cur_env, set_sid, promoted);
        const id_node = try store.add_node(self.gpa, .{ .ident = .{
            .name = set_sid,
            .module_alias = invalid,
        } }, .{});
        const arg_slice = try AstStore.add_slice(NodeId, &store.node_ids, self.gpa, &.{id_node});
        apply_nodes[i] = try store.add_node(self.gpa, .{ .apply = .{
            .op_name = perm_sid,
            .module_alias = alias_sid,
            .args = arg_slice,
        } }, .{});
    }
    var root_node = apply_nodes[0];
    for (apply_nodes[1..sets.len]) |an| {
        const pair = [2]NodeId{ root_node, an };
        const args = try AstStore.add_slice(NodeId, &store.node_ids, self.gpa, &pair);
        root_node = try store.add_node(self.gpa, .{ .op = .{ .kind = .cup, .args = args } }, .{});
    }
    try self.sync_node_cache();
    const pred: Pred = .{ .name = pred_sid, .node = root_node, .env = cur_env };
    self.symmetry = pred;
    assert(self.node_cache.items.len == store.nodes.items.len);
    return pred;
}

/// Forgets every value and binding made since setup (call between state expansions).
pub fn reset_scratch(self: *ModelEnv) void {
    assert(self.frozen);
    assert(self.drivers.items.len == 0);
    self.abort();
    value.truncate_list(&self.cells, self.cells_frozen);
    value.truncate_list(&self.scopes, self.scopes_frozen);
    value.truncate_list(&self.lazy_fns, self.lazy_frozen);
    value.truncate_list(&self.lazy_state_vals, self.lazy_vals_frozen);
    self.lazy_index.clear();
    self.memo.clear();
    self.scratch_pure_calls.clearRetainingCapacity();
    self.scratch_op_memo.clear();
    memo_stats.on_reset_scratch(self);
    value.truncate_list(&self.eval_marks, 0);
    value.truncate_list(&self.goals, 0);
    self.cdot_extra_generated = 0;
    self.scope_tmp.clear();
    self.pool.reset_scratch();
}

/// Frozen post-setup snapshot enabling infallible, leak-free repeated runs on one `ModelEnv`.
pub const ReuseSnapshot = struct {
    pool: ValuePool.PermSnapshot,
    def_cache_keys: []u64,
    def_cache_vals: []ValueId,
    scope_cache_keys: []u64,
    scope_cache_vals: []u32,
    ctx_rng: u64,
    ctx_config: stdlib.Config,

    pub fn deinit(self: *ReuseSnapshot, gpa: std.mem.Allocator) void {
        assert(self.def_cache_keys.len == self.def_cache_vals.len);
        assert(self.scope_cache_keys.len == self.scope_cache_vals.len);
        self.pool.deinit(gpa);
        gpa.free(self.def_cache_keys);
        gpa.free(self.def_cache_vals);
        gpa.free(self.scope_cache_keys);
        gpa.free(self.scope_cache_vals);
        self.* = undefined;
    }
};

/// Captures the frozen evaluator and pool state right after setup for repeated model reuse.
pub fn capture_reuse_snapshot(
    self: *const ModelEnv,
    gpa: std.mem.Allocator,
) error{OutOfMemory}!ReuseSnapshot {
    assert(self.frozen);
    assert(!self.is_worker);
    assert(self.frames.items.len == 0);
    var pool_snap = try self.pool.capture_perm_snapshot(gpa);
    errdefer pool_snap.deinit(gpa);
    const dn = self.def_cache.count();
    const def_keys = try gpa.alloc(u64, dn);
    errdefer gpa.free(def_keys);
    const def_vals = try gpa.alloc(ValueId, dn);
    errdefer gpa.free(def_vals);
    var di: usize = 0;
    var dit = self.def_cache.iterator();
    while (dit.next()) |e| : (di += 1) {
        def_keys[di] = e.key_ptr.*;
        def_vals[di] = e.value_ptr.*;
    }
    const sn = self.scope_cache.count();
    const scope_keys = try gpa.alloc(u64, sn);
    errdefer gpa.free(scope_keys);
    const scope_vals = try gpa.alloc(u32, sn);
    var si: usize = 0;
    var sit = self.scope_cache.iterator();
    while (sit.next()) |e| : (si += 1) {
        scope_keys[si] = e.key_ptr.*;
        scope_vals[si] = e.value_ptr.*;
    }
    assert(di == dn);
    assert(si == sn);
    return .{
        .pool = pool_snap,
        .def_cache_keys = def_keys,
        .def_cache_vals = def_vals,
        .scope_cache_keys = scope_keys,
        .scope_cache_vals = scope_vals,
        .ctx_rng = self.ctx.rng,
        .ctx_config = self.ctx.config,
    };
}

/// Infallibly resets all mutable evaluator, cache, and permanent-pool state back to `snap`.
pub fn restore_reuse_snapshot(self: *ModelEnv, snap: *const ReuseSnapshot) void {
    assert(self.frozen);
    assert(!self.is_worker);
    assert(snap.def_cache_keys.len <= self.def_cache.capacity());
    self.abort();
    @import("eval_filter_cache.zig").clear(self);
    self.pool.restore_perm_snapshot(&snap.pool);
    value.truncate_list(&self.cells, self.cells_frozen);
    for (self.cells.items) |*c| c.cache = none;
    value.truncate_list(&self.scopes, self.scopes_frozen);
    value.truncate_list(&self.lazy_fns, self.lazy_frozen);
    value.truncate_list(&self.lazy_state_vals, self.lazy_vals_frozen);
    self.lazy_index.clear();
    self.memo.clear();
    self.pure_calls.clearRetainingCapacity();
    self.scratch_pure_calls.clearRetainingCapacity();
    self.memo_nodes = 0;
    self.memo_ids = 0;
    self.perm_op_memo.clearRetainingCapacity();
    self.scratch_op_memo.clear();
    self.tlc_cache.clearRetainingCapacity();
    self.scope_tmp.clear();
    self.def_cache.clearRetainingCapacity();
    for (snap.def_cache_keys, snap.def_cache_vals) |k, v| {
        self.def_cache.putAssumeCapacity(k, v);
    }
    self.scope_cache.clearRetainingCapacity();
    for (snap.scope_cache_keys, snap.scope_cache_vals) |k, v| {
        self.scope_cache.putAssumeCapacity(k, v);
    }
    self.op_memo_pending.clearRetainingCapacity();
    self.op_memo_stats.clearRetainingCapacity();
    self.op_memo_promotes = 0;
    self.op_memo_probes = 0;
    if (self.op_memo.len > 0) @memset(self.op_memo, .{});
    self.ce_capture = false;
    self.ce_rows.clearRetainingCapacity();
    self.ce_acts.clearRetainingCapacity();
    self.loaded_trace_rows.clearRetainingCapacity();
    self.loaded_trace_len = 0;
    self.loaded_trace_lasso = 0;
    value.truncate_list(&self.goals, 0);
    value.truncate_list(&self.scratch_list, 0);
    self.ctx.reset_for_reuse(snap.ctx_rng, snap.ctx_config);
    self.assumptions_checked = false;
    self.reads_cur = 0;
    self.reads_nxt = 0;
    self.impure_calls = 0;
    self.nonpure_calls = 0;
    self.err_node = invalid;
    self.err_nested = false;
    self.step_budget = null;
    self.cdot_extra_generated = 0;
    self.epoch = if (self.epoch == std.math.maxInt(u32)) 1 else self.epoch + 1;
    assert(self.frames.items.len == 0);
}

pub const ScratchMark = struct {
    cells: usize,
    scopes: usize,
    lazy: usize,
};

/// Captures the current scratch environment watermarks so transient compiler resolution
/// (`expand_goal`, `MaskAnalyzer`) can roll back cells, scopes, and lazy handles together.
pub fn mark_scratch(self: *const ModelEnv) ScratchMark {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.scopes.items.len >= self.scopes_frozen);
    assert(self.lazy_fns.items.len >= self.lazy_frozen);
    return .{
        .cells = self.cells.items.len,
        .scopes = self.scopes.items.len,
        .lazy = self.lazy_fns.items.len,
    };
}

/// Restores scratch cells, scopes, and lazy function handles back to `mark`.
pub fn restore_scratch_env(self: *ModelEnv, mark: ScratchMark) void {
    assert(mark.cells >= self.cells_frozen);
    assert(mark.cells <= self.cells.items.len);
    assert(mark.scopes >= self.scopes_frozen);
    assert(mark.scopes <= self.scopes.items.len);
    assert(mark.lazy >= self.lazy_frozen);
    assert(mark.lazy <= self.lazy_fns.items.len);
    const scopes_shrank = mark.scopes < self.scopes.items.len;
    const lazy_shrank = mark.lazy < self.lazy_fns.items.len;
    memo_stats.prune_scratch(self, mark.cells);
    value.truncate_list(&self.cells, mark.cells);
    value.truncate_list(&self.scopes, mark.scopes);
    value.truncate_list(&self.lazy_fns, mark.lazy);
    if (lazy_shrank) self.trim_lazy_vals();
    if (scopes_shrank) {
        self.scope_tmp.clear();
        self.scratch_pure_calls.clearRetainingCapacity();
    }
    if (lazy_shrank) self.lazy_index.clear();
    self.scratch_op_memo.clear();
}

pub fn can_rewind_eval(self: *const ModelEnv) bool {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.frames.items.len > 0);
    return !self.is_worker and self.pool.shared_perm == null;
}

pub fn push_eval_mark(self: *ModelEnv, frame_depth: u32) Error!void {
    assert(self.can_rewind_eval());
    assert(frame_depth < self.frames.items.len);
    const pm = self.pool.push_scratch_mark();
    errdefer self.pool.pop_scratch_mark(pm);
    try self.eval_marks.append(self.gpa, .{
        .pool = pm,
        .cells = @intCast(self.cells.items.len),
        .scopes = @intCast(self.scopes.items.len),
        .lazy = @intCast(self.lazy_fns.items.len),
        .frame_depth = frame_depth,
    });
}

pub fn pop_eval_mark(self: *ModelEnv) void {
    assert(self.eval_marks.items.len > 0);
    const m = self.eval_marks.pop().?;
    assert(self.pool.scratch_rewind_depth > 0);
    self.pool.pop_scratch_mark(m.pool);
}

pub fn unwind_eval_marks(self: *ModelEnv, min_depth: usize) void {
    assert(min_depth <= self.frames.items.len);
    while (self.eval_marks.items.len > 0) {
        const top_m = self.eval_marks.items[self.eval_marks.items.len - 1];
        if (top_m.frame_depth < min_depth) break;
        self.pop_eval_mark();
    }
    assert(min_depth > 0 or self.eval_marks.items.len == 0);
}

pub fn rewind_to_state(
    self: *ModelEnv,
    pm: value.PoolScratchMark,
    cells_len: u32,
    scopes_len: u32,
    lazy_len: u32,
) void {
    assert(!self.is_worker);
    assert(self.pool.shared_perm == null);
    assert(cells_len >= self.cells_frozen);
    assert(cells_len <= self.cells.items.len);
    const scopes_shrank = scopes_len < self.scopes.items.len;
    const lazy_shrank = lazy_len < self.lazy_fns.items.len;
    self.pool.rewind_scratch(pm);
    memo_stats.prune_scratch(self, cells_len);
    value.truncate_list(&self.cells, cells_len);
    value.truncate_list(&self.scopes, scopes_len);
    value.truncate_list(&self.lazy_fns, lazy_len);
    if (lazy_shrank) self.trim_lazy_vals();
    if (scopes_shrank) {
        self.scope_tmp.clear();
        self.scratch_pure_calls.clearRetainingCapacity();
    }
    if (lazy_shrank) self.lazy_index.clear();
    self.memo.clear();
    self.scratch_op_memo.clear();
    // No epoch bump: the cells this rewind keeps cache only values below the mark. A cache
    // stored above it pinned the mark (`pin_marks_for_cache`), which then advances instead
    // of rewinding (`advance_pinned_mark`). Bumping the epoch here dropped every LET cache
    // at each per-element rewind of a filter or quantifier, so a LET value read in the body
    // (`RR` of TransitiveClosure's TC4) was evaluated again for every element.
}

/// Pins every scratch mark that `cell_id`, a cell a rewind of the mark keeps (older than
/// the mark, or than its keep point), now caches a value above: that rewind would free the
/// value under the cache. Marks nest, so the walk stops at the first mark that would not
/// keep the cell.
pub fn pin_marks_for_cache(self: *ModelEnv, cell_id: u32) void {
    assert(cell_id < self.cells.items.len);
    assert(self.eval_marks.items.len <= frames_max);
    var i = self.eval_marks.items.len;
    while (i > 0) {
        i -= 1;
        const m = &self.eval_marks.items[i];
        const kept_cells = if (m.has_keep) m.keep_cells else m.cells;
        assert(kept_cells >= m.cells);
        if (cell_id >= kept_cells) return;
        m.pinned = true;
    }
}

/// Advances the innermost scratch mark forward to keep newly built values (such as a pinned
/// cache entry or a retained batched Init row) alive while reclaiming later rejections.
pub fn advance_top_mark(self: *ModelEnv) void {
    assert(self.eval_marks.items.len > 0);
    assert(self.pool.scratch_rewind_depth > 0);
    const m = &self.eval_marks.items[self.eval_marks.items.len - 1];
    self.pool.advance_scratch_mark(&m.pool);
    m.cells = @intCast(self.cells.items.len);
    m.scopes = @intCast(self.scopes.items.len);
    m.lazy = @intCast(self.lazy_fns.items.len);
    m.has_keep = false;
    m.pinned = false;
}

/// Keeps everything allocated since the innermost mark (the pinned cache value included)
/// and moves the mark up to here: later rewinds reclaim from this point on.
pub fn advance_pinned_mark(self: *ModelEnv) void {
    assert(self.eval_marks.items.len > 0);
    assert(self.eval_marks.items[self.eval_marks.items.len - 1].pinned);
    advance_top_mark(self);
}

pub fn rewind_mark_if_large(self: *ModelEnv, m: EvalMark) void {
    const cur_e = self.pool.scratch_count();
    assert(cur_e >= m.pool.entries);
    assert(self.eval_marks.items.len > 0);
    const scr_delta = cur_e -| m.pool.entries;
    const cell_delta = self.cells.items.len -| m.cells;
    const scope_delta = self.scopes.items.len -| m.scopes;
    if (scr_delta >= 16384 or cell_delta >= 16384 or scope_delta >= 32) {
        if (m.pinned) return self.advance_pinned_mark();
        self.rewind_to_state(m.pool, m.cells, m.scopes, m.lazy);
    }
}

pub fn maybe_rewind_quant_mark(self: *ModelEnv) void {
    assert(self.eval_marks.items.len > 0);
    assert(self.pool.scratch_rewind_depth > 0);
    self.rewind_mark_if_large(self.eval_marks.items[self.eval_marks.items.len - 1]);
}
