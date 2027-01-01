//! Temporal-formula lowering from AST + evaluator environments into `liveness.TempExprPool`.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself: formulas are lowered with an explicit work stack.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const liveness = @import("liveness.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const TempId = liveness.TempId;
const invalid = intern.invalid_id;
const OomError = error{OutOfMemory};

/// `ENABLED <<A>>_v` nodes synthesized for every `WF_v(A)` / `SF_v(A)` node (keyed by it).
pub const EnabledMap = std.AutoHashMapUnmanaged(NodeId, NodeId);
pub const lower_steps_max: u32 = 1 << 22;
/// Bindings a quantifier around a temporal formula may expand to.
pub const quant_envs_max: u32 = 1 << 16;

comptime {
    assert(quant_envs_max < lower_steps_max);
}

pub fn record_eval_error(
    gpa: Allocator,
    env: *eval.ModelEnv,
    err_text: *std.ArrayList(u8),
    err: eval.Error,
) liveness.EvalError {
    assert(env.frozen);
    assert(env.cells.items.len >= env.cells_frozen);
    if (err == error.OutOfMemory) return error.OutOfMemory;
    err_text.clearRetainingCapacity();
    err_text.appendSlice(gpa, env.error_text()) catch return error.OutOfMemory;
    // Reentrant Init/Next predicates borrow a suspended driver and its scratch.
    if (env.drivers.items.len == 0) env.reset_scratch();
    return error.EvalFailed;
}

// ==================================================================== lowering to TempExprPool

pub const AtomWhat = enum(u8) {
    /// the node itself, a state or action predicate
    pred,
    /// `v' = v` for the subscript node `v`
    unchanged,
    /// a synthesized `ENABLED <<A>>_v` node
    enabled,
};

pub const Atom = struct {
    what: AtomWhat,
    kind: liveness.AtomKind,
    node: NodeId,
    env: u32,
    name: StrId,
    unchanged_vars: [64]u8 = undefined,
    unchanged_len: u8 = 0,
    has_unchanged_vars: bool = false,
};

pub const LowerError = liveness.Error || error{Unsupported};

/// One step of the lowering: enter `node` in `env`, or (`exit`) combine the lowered arguments
/// of an operator, or the `count` lowered bodies of a quantifier.
const Item = struct {
    node: NodeId,
    env: u32,
    exit: bool,
    depth: u16 = 0,
    count: u32 = 0,
};

/// A node to visit, in the environment it is evaluated in, while computing a static level.
const Walk = struct {
    node: NodeId,
    env: u32,
};

/// The innermost local binding of a name in an environment.
const Local = union(enum) {
    none,
    /// a bound value (a quantifier variable, a literal argument)
    value,
    /// an argument evaluated lazily: its node in the caller's environment
    thunk: struct { node: NodeId, env: u32, cell: u32 },
    /// a LET definition, operator argument or instance
    other,
};

/// Lowers fairness conditions and properties (AST + evaluator environments) into a
/// `TempExprPool`, registering every state/action/ENABLED atom it meets. IF, LET, bounded
/// quantifiers and definitions around temporal formulas are expanded with persistent evaluator
/// environments (constant conditions and sets are evaluated once, here).
pub const Lowerer = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    pool: *liveness.TempExprPool,
    enabled: *const EnabledMap,
    atoms: std.ArrayList(Atom) = .empty,
    stack: std.ArrayList(Item) = .empty,
    results: std.ArrayList(TempId) = .empty,
    walk: std.ArrayList(Walk) = .empty,
    /// quantifier bindings: the environments bound so far, and the next round
    envs: std.ArrayList(u32) = .empty,
    envs_next: std.ArrayList(u32) = .empty,
    /// the elements of the quantifier set being bound
    elems: std.ArrayList(ValueId) = .empty,
    /// the evaluator's error text when an evaluation during lowering failed
    err_text: std.ArrayList(u8) = .empty,
    name: StrId = invalid,
    in_fairness: bool = false,
    split_safety: bool = false,
    guarded_safety: std.AutoHashMapUnmanaged(u32, void) = .empty,
    prop_idx: u32 = invalid,
    property_cells: u32 = 0,
    why: []const u8 = "",
    why_node: NodeId = invalid,
    fault: @import("types.zig").EvalFault = .{},

    pub fn deinit(self: *Lowerer) void {
        assert(self.atoms.items.len < invalid);
        assert(self.env.frozen);
        mem_util.deinit_fields(self, self.gpa);
    }

    fn node(self: *const Lowerer, n: NodeId) ast.Expr {
        assert(n != invalid);
        assert(n < self.env.store.nodes.items.len);
        return self.env.store.node(n);
    }

    fn args_of(self: *const Lowerer, r: ast.RangeSlice) []const NodeId {
        assert(r.start <= self.env.store.node_ids.items.len);
        assert(r.len < invalid);
        return ast.AstStore.get_slice(NodeId, &self.env.store.node_ids, r);
    }

    fn unsupported(self: *Lowerer, n: NodeId, why: []const u8) LowerError {
        assert(why.len > 0);
        assert(n != invalid);
        self.why = why;
        self.why_node = n;
        return error.Unsupported;
    }

    /// Keeps the evaluator's error text for the report and drops its scratch state.
    fn eval_failed(self: *Lowerer, err: eval.Error) LowerError {
        assert(self.env.frozen);
        self.fault = self.env.pool.fault(.temporal_lower);
        const res = record_eval_error(self.gpa, self.env, &self.err_text, err);
        // Only the persistent bindings made before the failure are left.
        assert(self.env.cells.items.len == self.env.cells_frozen);
        return res;
    }

    pub fn lower(self: *Lowerer, p: eval.Pred) LowerError!TempId {
        assert(p.node != invalid);
        assert(self.stack.items.len == 0);
        self.name = p.name;
        self.property_cells = self.env.cells_frozen;
        const base = self.results.items.len;
        try self.push_item(p.node, p.env, 0);
        var steps: u32 = 0;
        while (self.stack.pop()) |item| : (steps += 1) {
            if (item.depth >= 512 or self.stack.items.len >= 512 or steps >= lower_steps_max) {
                self.err_text.clearRetainingCapacity();
                try self.err_text.appendSlice(
                    self.gpa,
                    "Stack overflow while evaluating the specification (recursion too deep).",
                );
                return error.EvalFailed;
            }
            if (item.exit) try self.combine(item) else try self.enter(item);
        }
        assert(self.results.items.len == base + 1);
        return self.results.pop().?;
    }

    fn push(self: *Lowerer, t: TempId) LowerError!void {
        assert(t < self.pool.count());
        assert(self.results.items.len < invalid);
        try self.results.append(self.gpa, t);
    }

    fn push_item(self: *Lowerer, n: NodeId, env: u32, depth: u16) OomError!void {
        assert(n < self.env.store.nodes.items.len);
        assert(env < self.env.cells.items.len);
        try self.stack.append(self.gpa, .{
            .node = n,
            .env = env,
            .exit = false,
            .depth = depth,
        });
    }

    fn enter(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        switch (self.node(item.node)) {
            .bool_lit => |b| return self.push(try self.pool.bool_const(self.gpa, b)),
            .op => |o| return self.enter_op(item, o.kind, self.args_of(o.args)),
            .ident, .apply => return self.enter_name(item),
            .if_expr, .case_expr, .let_in, .quant => return self.enter_compound(item),
            .label => |lb| return self.push_item(lb.body, item.env, item.depth),
            .temporal_quant => return self.unsupported(item.node, "temporal quantifier"),
            else => return self.enter_atom(item),
        }
    }

    fn enter_op(
        self: *Lowerer,
        item: Item,
        kind: ast.OpKind,
        args: []const NodeId,
    ) LowerError!void {
        assert(item.node != invalid);
        assert(args.len < invalid);
        switch (kind) {
            .wf, .sf => return self.push(try self.fairness(item, kind, args)),
            .box_act, .angle_act => return self.push(
                try self.subscripted(kind, item.node, args, item.env),
            ),
            .always, .eventually, .leads_to => return self.descend(item, args),
            .not_op, .and_op, .or_op, .conj_list, .disj_list, .imp => {
                if (try self.level(item.node, item.env) < liveness.level_temporal) {
                    return self.enter_atom(item);
                }
                if (kind == .imp and self.split_safety) {
                    try self.guarded_safety.put(self.gpa, self.prop_idx, {});
                }
                return self.descend(item, args);
            },
            else => return self.enter_atom(item),
        }
    }

    fn descend(self: *Lowerer, item: Item, args: []const NodeId) LowerError!void {
        assert(args.len > 0);
        assert(!item.exit);
        try self.stack.append(self.gpa, .{ .node = item.node, .env = item.env, .exit = true });
        var k = args.len;
        while (k > 0) {
            k -= 1;
            try self.push_item(args[k], item.env, item.depth);
        }
    }

    /// IF, CASE, LET or a bounded quantifier: constant-folds IF conditions and empty constant
    /// quantifier domains below temporal level to match TLC (`Liveness.astToLiveAppl`); otherwise
    /// IF selects its constant branch, LET binds its scope, quantifiers expand over constant sets,
    /// and CASE around a temporal formula is rejected.
    fn enter_compound(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        if (try self.level(item.node, item.env) < liveness.level_temporal) {
            return self.enter_non_temporal_compound(item);
        }
        const env = item.env;
        switch (self.node(item.node)) {
            .if_expr => |i| return self.enter_if(item, i.cond, i.then_br, i.else_br),
            .case_expr => return self.unsupported(item.node, "CASE around a temporal formula"),
            .let_in => |l| {
                const inner = self.env.bind_let_defs(env, l.defs, l.insts) catch |e|
                    return self.eval_failed(e);
                return self.push_item(l.body, inner, item.depth);
            },
            .quant => |q| return self.enter_quant(item, q.bounds, q.body),
            else => unreachable,
        }
    }

    fn enter_non_temporal_compound(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        const env = item.env;
        switch (self.node(item.node)) {
            .if_expr => |i| return self.enter_if(item, i.cond, i.then_br, i.else_br),
            .let_in => |l| {
                const inner = self.env.bind_let_defs(env, l.defs, l.insts) catch |e|
                    return self.eval_failed(e);
                return self.push_item(l.body, inner, item.depth);
            },
            .quant => |q| {
                if (try self.quant_const_empty(q.bounds, env)) {
                    return self.push(try self.pool.bool_const(self.gpa, q.is_forall));
                }
                return self.enter_atom(item);
            },
            .case_expr => return self.enter_atom(item),
            else => unreachable,
        }
    }

    fn quant_const_empty(self: *Lowerer, bounds: ast.RangeSlice, env: u32) LowerError!bool {
        assert(bounds.len > 0);
        assert(env != invalid);
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds);
        for (bs) |b| {
            if (b.set_node == invalid) return false;
            if (try self.level(b.set_node, env) != liveness.level_constant) return false;
        }
        var any_empty = false;
        const prev_cap = self.env.pool.enum_cap;
        self.env.pool.enum_cap = @min(prev_cap, quant_envs_max);
        defer self.env.pool.enum_cap = prev_cap;
        defer self.env.reset_scratch();
        for (bs) |b| {
            const s = self.env.eval_const_bounded(b.set_node, env, false, 65_536) catch |e| {
                if (e == error.OutOfMemory) return error.OutOfMemory;
                self.env.ctx.assert_failed = false;
                self.env.pool.msg_reset();
                return false;
            };
            if (!self.env.pool.is_set(s) or !self.env.pool.enumerable(s)) {
                self.env.pool.msg_reset();
                return false;
            }
            const ks = self.env.pool.known_size(s);
            const empty = if (ks >= 0 and !self.env.pool.is_raw_set(s)) ks == 0 else blk: {
                const c = self.env.pool.elems(s) catch |e| {
                    if (e == error.OutOfMemory) return error.OutOfMemory;
                    self.env.ctx.assert_failed = false;
                    self.env.pool.msg_reset();
                    return false;
                };
                break :blk self.env.pool.elem_count(c) == 0;
            };
            if (empty) any_empty = true;
        }
        return any_empty;
    }

    fn enter_if(
        self: *Lowerer,
        item: Item,
        cond: NodeId,
        then_br: NodeId,
        else_br: NodeId,
    ) LowerError!void {
        assert(cond != invalid);
        assert(then_br != invalid);
        const env = item.env;
        // A state-level guard can still reduce in the empty state by short circuit.
        // Keep translation of the selected branch outside the speculative evaluation.
        const pred: eval.Pred = .{ .name = self.name, .node = cond, .env = env };
        const choice: ?bool = self.env.eval_pred(pred, null, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => null,
        };
        self.env.reset_scratch();
        if (choice) |yes| {
            return self.push_item(if (yes) then_br else else_br, env, item.depth);
        }
        self.env.ctx.assert_failed = false;
        self.env.pool.msg_reset();
        // A guarded safety obligation is evaluated only once its antecedent activates
        // the monitor. Keep its state predicate lazy until then.
        if (self.split_safety and try self.level(item.node, env) < liveness.level_temporal) {
            var guarded = false;
            for (self.stack.items, 0..) |parent, i| {
                if (!parent.exit) continue;
                const e = self.node(parent.node);
                if (e != .op) continue;
                if (e.op.kind == .imp) {
                    // While translating the antecedent the consequent is still queued.
                    const rhs = self.args_of(e.op.args)[1];
                    guarded = i + 1 == self.stack.items.len or
                        self.stack.items[i + 1].node != rhs or self.stack.items[i + 1].exit;
                } else if (guarded and e.op.kind == .always) return self.enter_atom(item);
            }
        }
        try self.descend(item, &.{ cond, then_br, else_br });
    }

    /// `\A` / `\E` over constant sets: the body once per binding, joined when they are lowered.
    fn enter_quant(
        self: *Lowerer,
        item: Item,
        bounds: ast.RangeSlice,
        body: NodeId,
    ) LowerError!void {
        assert(body != invalid);
        assert(!item.exit);
        try self.bind_bounds(item, bounds);
        const count: u32 = @intCast(self.envs.items.len);
        try self.stack.append(self.gpa, .{
            .node = item.node,
            .env = item.env,
            .exit = true,
            .count = count,
        });
        var k = count;
        while (k > 0) {
            k -= 1;
            try self.push_item(body, self.envs.items[k], item.depth);
        }
        assert(self.stack.items.len >= count + 1);
    }

    /// Fills `envs` with one environment per binding of `bounds` (every set evaluated in
    /// `item.env`; `x, y \in S` binds each name over `S`).
    fn bind_bounds(self: *Lowerer, item: Item, bounds: ast.RangeSlice) LowerError!void {
        assert(bounds.len > 0);
        assert(item.env != invalid);
        const store = self.env.store;
        self.envs.clearRetainingCapacity();
        try self.envs.append(self.gpa, item.env);
        for (ast.AstStore.get_slice(ast.Bound, &store.bounds, bounds)) |b| {
            if (b.set_node == invalid) {
                const why = "an unbounded quantifier around a temporal formula";
                return self.unsupported(item.node, why);
            }
            self.elems.clearRetainingCapacity();
            self.env.eval_set_elements(b.set_node, item.env, &self.elems) catch |e|
                return self.eval_failed(e);
            const names = ast.AstStore.get_slice(StrId, &store.str_ids, b.names);
            assert(names.len > 0);
            if (b.is_tuple) {
                try self.bind_round(item.node, names, true);
            } else for (names) |*name| try self.bind_round(item.node, name[0..1], false);
        }
    }

    /// Extends every environment in `envs` by each element of `elems` bound to `names` (one
    /// name, or the components of a tuple pattern).
    fn bind_round(self: *Lowerer, n: NodeId, names: []const StrId, tuple: bool) LowerError!void {
        assert(names.len > 0);
        assert(tuple or names.len == 1);
        const total = @as(u64, self.envs.items.len) * self.elems.items.len;
        if (total > quant_envs_max) {
            const why = "a quantifier with too many bindings around a temporal formula";
            return self.unsupported(n, why);
        }
        self.envs_next.clearRetainingCapacity();
        for (self.envs.items) |parent| {
            for (self.elems.items) |v| {
                const env = if (tuple)
                    try self.bind_tuple(parent, names, v)
                else
                    self.env.bind_const(parent, names[0], v) catch |e| return self.eval_failed(e);
                try self.envs_next.append(self.gpa, env);
            }
        }
        std.mem.swap(std.ArrayList(u32), &self.envs, &self.envs_next);
        assert(self.envs.items.len == total);
    }

    /// `parent` with the tuple pattern `names` bound to the components of `v`.
    fn bind_tuple(self: *Lowerer, parent: u32, names: []const StrId, v: ValueId) LowerError!u32 {
        assert(names.len > 0);
        assert(parent != invalid);
        const p = &self.env.pool;
        if (p.tag(v) != .tuple or p.fcn_len(v) != names.len) {
            const e = p.fail_value("A tuple pattern of a temporal quantifier cannot match ", v, "");
            return self.eval_failed(e);
        }
        var env = parent;
        for (names, 0..) |name, k| {
            const part = p.fcn_val_at(v, @intCast(k));
            env = self.env.bind_const(env, name, part) catch |e| return self.eval_failed(e);
        }
        return env;
    }

    /// A use of a name: a temporal definition is expanded in its own environment (arguments
    /// bound lazily in the caller's), a parameter is followed to its temporal argument, and
    /// anything below temporal level is an atom.
    fn enter_name(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        const name, const alias, const args = switch (self.node(item.node)) {
            .ident => |i| .{ i.name, i.module_alias, @as([]const NodeId, &.{}) },
            .apply => |a| .{ a.op_name, a.module_alias, self.args_of(a.args) },
            else => unreachable,
        };
        const resolved = try self.resolve(item.env, alias, name);
        const def = resolved orelse {
            if (alias == invalid) switch (self.local_binding(item.env, name)) {
                .thunk => |t| if (try self.level(t.node, t.env) >= liveness.level_temporal) {
                    // SpecProcessor expands top-level calls before lowering. TLC rejects
                    // a temporal formal introduced by expanding a residual application.
                    if (t.cell >= self.property_cells) {
                        return self.unsupported(item.node, "a temporal formal");
                    }
                    return self.push_item(t.node, t.env, item.depth + 1);
                },
                else => {},
            };
            return self.enter_atom(item);
        };
        if (try self.level(item.node, item.env) < liveness.level_temporal) {
            return self.enter_atom(item);
        }
        const dn = self.env.store.defs.items[def.def];
        if (dn.body == invalid or dn.params.len != args.len) {
            return self.unsupported(item.node, "a temporal operator used without its arguments");
        }
        var env = def.env;
        if (args.len > 0) {
            env = self.env.bind_call_args(def.env, def.def, item.env, args) catch |e|
                return self.eval_failed(e);
        }
        try self.push_item(dn.body, env, item.depth + 1);
    }

    /// The user definition `alias!name` denotes in `env`; null for a variable, constant,
    /// parameter or builtin, or a name that does not resolve there.
    fn resolve(
        self: *Lowerer,
        env: u32,
        alias: StrId,
        name: StrId,
    ) LowerError!?eval.ModelEnv.ResolvedDef {
        assert(name != invalid);
        assert(env != invalid);
        return self.env.resolve_def_in_env(env, alias, name) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.reset_scratch();
            return null;
        };
    }

    /// The innermost local binding of `name` in `env`, following the evaluator's cell chain to
    /// the scope's root (an unnamed LET instance binds definitions only, which `resolve` finds).
    fn local_binding(self: *const Lowerer, env: u32, name: StrId) Local {
        assert(name != invalid);
        const cells = self.env.cells.items;
        assert(env < cells.len);
        var c = env;
        var guard: usize = 0;
        while (c != invalid and guard <= cells.len) : (guard += 1) {
            const cell = cells[c];
            if (cell.kind == .root) return .none;
            if (cell.kind != .inst_open and cell.name == name) return switch (cell.kind) {
                .val => .value,
                .thunk => .{ .thunk = .{ .node = cell.a, .env = cell.b, .cell = c } },
                else => .other,
            };
            c = cell.next;
        }
        return .none;
    }

    fn enter_atom(self: *Lowerer, item: Item) LowerError!void {
        assert(item.node != invalid);
        assert(!item.exit);
        var lvl = try self.level(item.node, item.env);
        if (lvl >= liveness.level_temporal) {
            return self.unsupported(item.node, "a temporal formula in this position");
        }
        if (lvl == liveness.level_constant) {
            // Like TLC's getLevelBound, count unused LET definitions and ignored arguments
            // before evaluating an apparently constant predicate without a state.
            const mod = self.env.scopes.items[self.env.scope_of(item.env)].module;
            const bound = self.env.eval_level_opts(item.node, item.env, mod, &.{}, true) catch |e|
                return self.eval_failed(e);
            lvl = bound.level;
        }
        if (lvl == liveness.level_constant) {
            const p: eval.Pred = .{ .name = self.name, .node = item.node, .env = item.env };
            // TLC evaluates constant atoms before enumerating even an empty initial set.
            const yes = self.env.eval_pred(p, null, null) catch |e| return self.eval_failed(e);
            self.env.reset_scratch();
            return self.push(try self.pool.bool_const(self.gpa, yes));
        }
        const is_state = lvl <= liveness.level_state;
        const kind: liveness.AtomKind = if (is_state) .state_pred else .action_pred;
        try self.push(try self.atom(kind, .pred, item.node, item.env));
    }

    fn atom(
        self: *Lowerer,
        kind: liveness.AtomKind,
        what: AtomWhat,
        n: NodeId,
        env: u32,
    ) LowerError!TempId {
        assert(n != invalid);
        assert(env != invalid);
        var index: u32 = 0;
        while (index < self.atoms.items.len) : (index += 1) {
            const a = self.atoms.items[index];
            if (a.what == what and a.node == n and a.env == env) break;
        }
        if (index == self.atoms.items.len) {
            var a: Atom = .{
                .what = what,
                .kind = kind,
                .node = n,
                .env = env,
                .name = self.name,
            };
            if (what == .unchanged) {
                const resolved = self.env.resolve_unchanged_vars(
                    n,
                    env,
                    &a.unchanged_vars,
                ) catch |err| return self.eval_failed(err);
                if (resolved) |ulen| {
                    a.unchanged_len = ulen;
                    a.has_unchanged_vars = true;
                }
            }
            try self.atoms.append(self.gpa, a);
        }
        const prev_len = self.pool.atoms.items.len;
        const tid = try self.pool.add_atom(self.gpa, kind, index);
        const atom_idx = self.pool.node(tid).a;
        if (self.pool.atoms.items.len > prev_len) {
            self.pool.atoms.items[atom_idx].from_fairness = self.in_fairness;
        } else if (!self.in_fairness) {
            self.pool.atoms.items[atom_idx].from_fairness = false;
        }
        return tid;
    }

    /// `WF_v(A)` / `SF_v(A)` (args `[v, A]`).
    fn fairness(
        self: *Lowerer,
        item: Item,
        kind: ast.OpKind,
        args: []const NodeId,
    ) LowerError!TempId {
        assert(kind == .wf or kind == .sf);
        assert(args.len == 2);
        const en_node = self.enabled.get(item.node) orelse {
            return self.unsupported(item.node, "fairness condition without an ENABLED node");
        };
        const en = try self.atom(.enabled_angle, .enabled, en_node, item.env);
        const angle_node = ast.AstStore.get_slice(
            NodeId,
            &self.env.store.node_ids,
            self.node(en_node).op.args,
        )[0];
        const angle = try self.subscripted(
            .angle_act,
            angle_node,
            &.{ args[1], args[0] },
            item.env,
        );
        if (kind == .wf) return self.pool.weak_fair(self.gpa, en, angle);
        return self.pool.strong_fair(self.gpa, en, angle);
    }

    /// `[A]_v` / `<<A>>_v` (args `[A, v]`). Keeps a single short-circuiting atom when `v` is not
    /// a pure variable tuple so a false `A` (or true `A` for `[A]_v`) never evaluates `v`.
    fn subscripted(
        self: *Lowerer,
        kind: ast.OpKind,
        whole_node: NodeId,
        args: []const NodeId,
        env: u32,
    ) LowerError!TempId {
        assert(kind == .box_act or kind == .angle_act);
        assert(args.len == 2);
        if (kind == .box_act) {
            var unch_vars: [64]u8 = undefined;
            const resolved = self.env.resolve_unchanged_vars(
                args[1],
                env,
                &unch_vars,
            ) catch |err| return self.eval_failed(err);
            if (resolved == null) return self.atom(.action_pred, .pred, whole_node, env);
        }
        const act = try self.atom(.action_pred, .pred, args[0], env);
        const unchanged = try self.atom(.action_pred, .unchanged, args[1], env);
        if (kind == .box_act) return self.pool.box_action(self.gpa, act, unchanged);
        return self.pool.angle_action(self.gpa, act, unchanged);
    }

    /// Joins the lowered results on top of `results`: an operator's arguments, or the bodies of
    /// a quantifier (none: `\A` is TRUE and `\E` FALSE).
    fn combine(self: *Lowerer, item: Item) LowerError!void {
        assert(item.exit);
        const count: usize = switch (self.node(item.node)) {
            .op => |o| o.args.len,
            .quant => item.count,
            .if_expr => 3,
            else => unreachable,
        };
        assert(self.results.items.len >= count);
        const start = self.results.items.len - count;
        // TLC translates all three operands before collapsing a non-temporal IF
        // back into one atom. Only the selected branch runs at each state.
        if (self.node(item.node) == .if_expr and
            try self.level(item.node, item.env) < liveness.level_temporal)
        {
            self.results.shrinkRetainingCapacity(start);
            return self.enter_atom(.{ .node = item.node, .env = item.env, .exit = false });
        }
        const kids = self.results.items[start..];
        const t: TempId = switch (self.node(item.node)) {
            .op => |o| try self.combine_op(o.kind, kids),
            .quant => |q| try self.pool.junction(self.gpa, q.is_forall, kids),
            .if_expr => blk: {
                // Lowering state-guarded `IF P THEN A ELSE B` as `(P => A) /\ (~P => B)` negates
                // cleanly to `(P /\ ~A) \/ (~P /\ ~B)` with no spurious `~A /\ ~B` DNF group.
                if (self.pool.level(kids[0]) <= liveness.level_state) {
                    const neg_c = try self.pool.negate(self.gpa, kids[0]);
                    const then_imp = try self.pool.implies(self.gpa, kids[0], kids[1]);
                    const else_imp = try self.pool.implies(self.gpa, neg_c, kids[2]);
                    break :blk try self.pool.conj2(self.gpa, then_imp, else_imp);
                }
                const yes_br = try self.pool.conj2(self.gpa, kids[0], kids[1]);
                const neg_c = try self.pool.negate(self.gpa, kids[0]);
                const no_br = try self.pool.conj2(self.gpa, neg_c, kids[2]);
                break :blk try self.pool.disj2(self.gpa, yes_br, no_br);
            },
            else => unreachable,
        };
        self.results.shrinkRetainingCapacity(start);
        try self.push(t);
    }

    fn combine_op(self: *Lowerer, kind: ast.OpKind, kids: []const TempId) LowerError!TempId {
        assert(kids.len > 0);
        assert(kids.len >= 2 or kind == .not_op or kind == .always or kind == .eventually or
            kind == .conj_list or kind == .disj_list);
        const gpa = self.gpa;
        const p = self.pool;
        return switch (kind) {
            .not_op => try p.negate(gpa, kids[0]),
            .and_op, .conj_list => try p.junction(gpa, true, kids),
            .or_op, .disj_list => try p.junction(gpa, false, kids),
            .imp => try p.implies(gpa, kids[0], kids[1]),
            .always => try p.always(gpa, kids[0]),
            .eventually => try p.eventually(gpa, kids[0]),
            .leads_to => try p.leads_to(gpa, kids[0], kids[1]),
            else => unreachable,
        };
    }

    // ---------------------------------------------------------------- static levels

    /// Unified scoped level analysis via `ModelEnv.node_level_in_env` (K11).
    fn level(self: *Lowerer, root: NodeId, env: u32) LowerError!u8 {
        assert(root != invalid);
        assert(env != invalid);
        const lvl = self.env.node_level_in_env(root, env) catch |e| return self.eval_failed(e);
        assert(lvl <= liveness.level_temporal);
        return lvl;
    }
};
