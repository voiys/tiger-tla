//! Spec conjunct splitting into init / next / actions, invariants and properties.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const eval_cold = @import("eval_cold.zig");
const intern = @import("intern.zig");
const m_resolve = @import("eval_resolve.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const SetupError = ev_core.SetupError;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const binder_width: u32 = et.binder_width;
const Pred = et.Pred;
const ModelEnv = ev_core.ModelEnv;
const or_oom = eval_cold.or_oom;
const Res = m_resolve.Res;

pub fn spec_conjunct(
    self: *ModelEnv,
    n: NodeId,
    env: u32,
    name: StrId,
    next_seen: *bool,
) SetupError!void {
    assert(n != invalid);
    const e = self.node(n);
    if (e == .ident) {
        const res = try self.resolve_ref(e.ident.name, e.ident.module_alias, env, &.{});
        if (res.kind == .sym and res.sym.kind == .variable) {
            return self.config_fail(
                "The specification cannot be the bare variable {s}.",
                .{self.name_text(e.ident.name)},
            );
        }
    }
    if (e == .op and e.op.kind == .always) {
        const arg = self.node_ids(e.op.args)[0];
        const ae = self.node(arg);
        if (ae == .op and ae.op.kind == .box_act) {
            if (next_seen.*) return self.config_fail(
                "TLC cannot handle a specification with more than one next-state " ++
                    "relation ([][Next]_v conjunct).",
                .{},
            );
            next_seen.* = true;
            const box_args = self.node_ids(ae.op.args);
            try self.check_box_subscript(box_args[1], env);
            const next_node = box_args[0];
            const ne = self.node(next_node);
            const nn = if (ne == .ident) ne.ident.name else name;
            return self.split_next(next_node, env, nn);
        }
        if (!(ae == .op and (ae.op.kind == .eventually or ae.op.kind == .wf or
            ae.op.kind == .sf)))
        {
            return self.fail(
                "TLC cannot handle the temporal formula [](...) in SPECIFICATION.",
                .{},
            );
        }
    }
    const lvl = try self.level_of(n, env);
    if (lvl <= 1) return self.spec_const_or_init(n, env, name, lvl);
    if (lvl == 3) return self.fairness.append(
        self.gpa,
        .{ .name = name, .node = n, .env = env },
    );
    assert(lvl == 2);
    return self.config_fail(
        "TLC cannot handle a conjunct of the specification that is an action form" ++
            "ula outside [][...]_v.",
        .{},
    );
}

/// Expands the subscript `v` of `[][Next]_v` during setup so cyclic subscript redefinitions
/// (such as `CONSTANT vars <- ReDefVars` where `ReDefVars == <<vars, z>>`) overflow in setup,
/// matching TLC's `SpecProcessor`.
pub fn check_box_subscript(self: *ModelEnv, root: NodeId, env0: u32) SetupError!void {
    assert(root != invalid);
    assert(env0 < self.cells.items.len);
    const Item = struct { node: NodeId, env: u32, depth: u32 };
    var stack: std.ArrayList(Item) = .empty;
    defer stack.deinit(self.gpa);
    try stack.append(self.gpa, .{ .node = root, .env = env0, .depth = 0 });
    var steps: u32 = 0;
    while (stack.pop()) |it| : (steps += 1) {
        if (it.depth >= 256) return self.fail(
            "Stack overflow while evaluating the specification (recursion too deep).",
            .{},
        );
        if (steps >= 4096) break;
        const e = self.node(it.node);
        if (e == .op) {
            for (self.node_ids(e.op.args)) |el| {
                try stack.append(self.gpa, .{ .node = el, .env = it.env, .depth = it.depth });
            }
            continue;
        }
        if (e == .let_in) {
            const l = e.let_in;
            const lenv = try self.bind_let(l.defs, l.insts, it.env);
            try stack.append(self.gpa, .{ .node = l.body, .env = lenv, .depth = it.depth });
            continue;
        }
        if (e == .label) {
            try stack.append(
                self.gpa,
                .{ .node = e.label.body, .env = it.env, .depth = it.depth },
            );
            continue;
        }
        if (e == .subexpr) {
            const sub = try self.resolve_subexpr(it.node, it.env);
            try stack.append(
                self.gpa,
                .{ .node = sub.node, .env = sub.env, .depth = it.depth + 1 },
            );
            continue;
        }
        if (e == .ident or e == .apply) {
            const exp = (try self.expand_goal(it.node, it.env)) orelse continue;
            try stack.append(
                self.gpa,
                .{ .node = exp.node, .env = exp.env, .depth = it.depth + 1 },
            );
        }
    }
}

pub const Expansion = et.Expansion;

const NodeRef = struct { name: StrId, alias: StrId, args: RangeSlice };

pub inline fn ident_or_apply_ref(e: ast.Expr) ?NodeRef {
    return switch (e) {
        .ident => |i| .{ .name = i.name, .alias = i.module_alias, .args = .{} },
        .apply => |a| .{ .name = a.op_name, .alias = a.module_alias, .args = a.args },
        else => null,
    };
}

pub fn expand_def_res(
    self: *ModelEnv,
    name: StrId,
    alias: StrId,
    res: Res,
    args: []const NodeId,
    env: u32,
) Error!?Expansion {
    assert(name != invalid);
    assert(res.kind == .sym);
    var d: DefId = invalid;
    var denv: u32 = invalid;
    if (self.res_override_in(res, self.scope_of(env), alias != invalid)) |ov| {
        if (ov.def == invalid) return null;
        d = ov.def;
        denv = self.over_env(ov);
    } else if (res.sym.kind == .def) {
        d = res.sym.id;
        denv = self.scopes.items[res.scope].root;
    } else return null;
    const def = self.def_of(d);
    if (def.inst_id != invalid or def.body == invalid) return null;
    if (self.def_params(d).len != args.len) return null;
    const benv = try self.bind_args(d, denv, args, env);
    assert(benv < self.cells.items.len);
    return .{ .node = def.body, .env = benv, .name = name, .def = d };
}

/// Splits the next-state relation into actions (disjuncts, \E over constant sets, and
/// definitions applied to constant arguments), in TLC's order.
pub fn split_next(self: *ModelEnv, root: NodeId, env0: u32, name0: StrId) SetupError!void {
    assert(root != invalid);
    self.has_next = true;
    self.next_root = .{ .name = name0, .node = root, .env = env0 };
    var work: std.ArrayList(u32) = .empty;
    defer work.deinit(self.gpa);
    try work.appendSlice(self.gpa, &.{ root, env0, name0, invalid });
    var guard: u32 = 0;
    while (work.items.len > 0) : (guard += 1) {
        if (guard > 1 << 22) return self.config_fail(
            "The next-state relation is too large to split.",
            .{},
        );
        const def = work.pop().?;
        const name = work.pop().?;
        const env = work.pop().?;
        const n = work.pop().?;
        if (try self.split_one(n, env, name, &work)) continue;
        try self.add_action(n, env, name, def);
    }
    assert(work.items.len == 0);
}

pub fn split_one(
    self: *ModelEnv,
    n: NodeId,
    env: u32,
    name: StrId,
    work: *std.ArrayList(u32),
) SetupError!bool {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    switch (self.node(n)) {
        .let_in => |l| {
            try work.appendSlice(
                self.gpa,
                &.{ l.body, try self.bind_let(l.defs, l.insts, env), name, invalid },
            );
            return true;
        },
        .label => |lb| {
            try work.appendSlice(self.gpa, &.{ lb.body, env, name, invalid });
            return true;
        },
        .subexpr => {
            const sub = (try or_oom(self.resolve_subexpr(n, env))) orelse return false;
            try work.appendSlice(self.gpa, &.{ sub.node, sub.env, name, invalid });
            return true;
        },
        .ident, .apply => {
            const ne = self.node(n);
            const args: RangeSlice = if (ne == .apply) ne.apply.args else .{};
            for (self.node_ids(args)) |a| {
                if (try self.level_of(a, env) != 0) return false;
            }
            const got = (try or_oom(self.expand_goal(n, env))) orelse return false;
            const exp = got orelse return false;
            try work.appendSlice(self.gpa, &.{ exp.node, exp.env, exp.name, exp.def });
            return true;
        },
        .op => |o| {
            if (o.kind != .or_op and o.kind != .disj_list) return false;
            const args = self.node_ids(o.args);
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try work.appendSlice(self.gpa, &.{ args[k], env, name, invalid });
            }
            return true;
        },
        .quant => |q| {
            if (q.is_forall) return false;
            return self.split_exists(q.bounds, q.body, env, name, work);
        },
        else => return false,
    }
}

const split_exists_step_budget: u64 = 16_384;
const split_exists_env_limit: usize = 4096;

pub fn split_exists(
    self: *ModelEnv,
    bounds: RangeSlice,
    body: NodeId,
    env: u32,
    name: StrId,
    work: *std.ArrayList(u32),
) SetupError!bool {
    assert(@as(u64, bounds.start) + bounds.len <= std.math.maxInt(u32));
    if (self.symbolic_setup and try self.symbolic_skip_exists_split(bounds, env)) return false;
    var envs: std.ArrayList(u32) = .empty;
    defer envs.deinit(self.gpa);
    const prev_cap = self.pool.enum_cap;
    self.pool.enum_cap = @min(prev_cap, @as(u32, @intCast(split_exists_env_limit)));
    defer self.pool.enum_cap = prev_cap;
    all_bindings_bounded(
        self,
        bounds,
        env,
        &envs,
        split_exists_step_budget,
        split_exists_env_limit,
    ) catch |err| switch (err) {
        error.EvalFailed => {
            self.abort();
            self.ctx.assert_failed = false;
            self.pool.err_msg.clearRetainingCapacity();
            return false;
        },
        else => |x| return x,
    };
    if (envs.items.len == 0) return false;
    var k = envs.items.len;
    while (k > 0) {
        k -= 1;
        try work.appendSlice(self.gpa, &.{ body, envs.items[k], name, invalid });
    }
    assert(envs.items.len > 0);
    return true;
}

/// Bounded variant of `all_bindings` for speculative `Next` action splitting: bails out
/// without evaluating huge constant bounds before `Init` has run.
fn all_bindings_bounded(
    self: *ModelEnv,
    bounds: RangeSlice,
    env: u32,
    out: *std.ArrayList(u32),
    step_budget: u64,
    env_limit: usize,
) Error!void {
    assert(step_budget > 0);
    assert(env_limit > 0);
    const base: u32 = @intCast(self.aux.items.len);
    defer self.aux.shrinkRetainingCapacity(base);
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds), 0..) |b, k| {
        if (b.set_node == invalid) return self.fail(
            "TLC cannot handle unbounded quantification.",
            .{},
        );
        const s = try self.eval_const_bounded(b.set_node, env, false, step_budget);
        try self.add_binders(bounds.start + @as(u32, @intCast(k)), s);
    }
    const count: u32 = (@as(u32, @intCast(self.aux.items.len)) - base) / binder_width;
    if (!self.binders_start(base, count)) return;
    var guard: u64 = 0;
    while (true) : (guard += 1) {
        assert(guard <= env_limit);
        if (out.items.len >= env_limit) return error.EvalFailed;
        try out.append(self.gpa, try self.binders_env(base, count, env));
        if (!self.binders_next(base, count, true)) break;
    }
}

pub fn symbolic_skip_exists_split(self: *ModelEnv, bounds: RangeSlice, env: u32) SetupError!bool {
    assert(self.symbolic_setup);
    assert(@as(u64, bounds.start) + bounds.len <= self.store.bounds.items.len);
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
        if (b.set_node == invalid) return true;
        const s = self.eval(b.set_node, env) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.abort();
                return true;
            },
        };
        if (!self.pool.is_set(s)) return true;
        const sz = self.pool.known_size(s);
        if (sz < 0 or sz > 16) return true;
    }
    return false;
}

/// The environments of every binding of `bounds` (first bound variable fastest).
pub fn all_bindings(
    self: *ModelEnv,
    bounds: RangeSlice,
    env: u32,
    out: *std.ArrayList(u32),
) Error!void {
    assert(@as(u64, bounds.start) + bounds.len <= std.math.maxInt(u32));
    const base: u32 = @intCast(self.aux.items.len);
    defer self.aux.shrinkRetainingCapacity(base);
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds), 0..) |b, k| {
        if (b.set_node == invalid) return self.fail(
            "TLC cannot handle unbounded quantification.",
            .{},
        );
        const s = try self.eval(b.set_node, env);
        try self.add_binders(bounds.start + @as(u32, @intCast(k)), s);
    }
    const count: u32 = (@as(u32, @intCast(self.aux.items.len)) - base) / binder_width;
    if (!self.binders_start(base, count)) return;
    var guard: u64 = 0;
    while (true) : (guard += 1) {
        assert(guard < 1 << 40);
        try out.append(self.gpa, try self.binders_env(base, count, env));
        if (!self.binders_next(base, count, true)) break;
    }
}

pub fn add_action(self: *ModelEnv, n: NodeId, env: u32, name: StrId, def: DefId) SetupError!void {
    assert(n != invalid);
    const start: u32 = @intCast(self.texts.items.len);
    if (def != invalid and self.def_params(def).len > 0) {
        try self.texts.append(self.gpa, '(');
        for (self.def_params(def), 0..) |prm, k| {
            if (k > 0) try self.texts.append(self.gpa, ',');
            try self.param_text(env, prm.name);
        }
        try self.texts.append(self.gpa, ')');
    }
    const len: u32 = @as(u32, @intCast(self.texts.items.len)) - start;
    try self.actions.append(
        self.gpa,
        .{ .name = name, .params_start = start, .params_len = len, .node = n, .env = env },
    );
    assert(self.actions.items.len > 0);
}

pub fn param_text(self: *ModelEnv, env: u32, name: StrId) SetupError!void {
    assert(env < self.cells.items.len);
    const c = self.lookup_local(env, name) orelse return self.texts.append(self.gpa, '?');
    const cell = self.cells.items[c];
    var v: ValueId = none;
    if (cell.kind == .val) v = cell.a;
    if (cell.kind == .thunk) {
        v = self.eval(cell.a, cell.b) catch |err| switch (err) {
            error.EvalFailed => blk: {
                self.abort();
                break :blk none;
            },
            else => |x| return x,
        };
    }
    if (v == none) return self.texts.append(self.gpa, '?');
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(self.gpa);
    try self.pool.format_value(v, &buf);
    try self.texts.appendSlice(self.gpa, buf.items);
    assert(buf.items.len > 0);
}

pub fn check_const_pred(self: *ModelEnv, p: Pred, what: []const u8) SetupError!bool {
    assert(p.node != invalid);
    assert(p.env < self.cells.items.len);
    const mod = self.scopes.items[self.scope_of(p.env)].module;
    const info = try self.eval_level_opts(p.node, p.env, mod, &.{}, true);
    if (info.level != 0 or info.impure) return false;
    const v = self.eval_const_bounded(p.node, p.env, false, 1 << 20) catch |err| switch (err) {
        error.EvalFailed => {
            self.ctx.assert_failed = false;
            self.pool.err_msg.clearRetainingCapacity();
            return false;
        },
        else => return err,
    };
    if (self.pool.tag(v) != .bool_v) return false;
    if (self.pool.bool_of(v)) return true;
    return self.config_fail(
        "The {s} of {s} is equal to FALSE",
        .{ what, self.name_text(p.name) },
    );
}

pub fn named_pred(self: *ModelEnv, name: StrId, what: []const u8, max_level: u8) SetupError!Pred {
    assert(name != invalid);
    const rd = try self.root_def(name, what);
    const d = rd.def;
    if (self.def_of(d).is_sequent or self.def_of(d).body == invalid) {
        return self.config_fail(
            "The theorem {s} cannot be checked as an {s}.",
            .{ self.name_text(name), what },
        );
    }
    if (self.def_params(d).len > 0) return self.config_fail(
        "The {s} {s} cannot take arguments.",
        .{ what, self.name_text(name) },
    );
    if (try self.def_level_in(d, rd.env) > max_level) {
        return self.config_fail(
            "The {s} {s} is not a state predicate (it has primed variables or tem" ++
                "poral operators).",
            .{ what, self.name_text(name) },
        );
    }
    assert(self.def_of(d).body != invalid);
    return .{ .name = name, .node = self.def_of(d).body, .env = rd.env };
}

pub fn setup_named_preds(self: *ModelEnv) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    const cfg = self.cfg;
    for (cfg.invariants.items) |n| {
        const p = try self.named_pred(n, "invariant", 1);
        _ = try self.check_const_pred(p, "invariant");
        try self.invariants.append(self.gpa, p);
    }
    for (cfg.constraints.items) |n| try self.constraints.append(
        self.gpa,
        try self.named_pred(n, "constraint", 1),
    );
    for (cfg.action_constraints.items) |n| {
        try self.action_constraints.append(
            self.gpa,
            try self.named_pred(n, "action constraint", 2),
        );
    }
    if (cfg.view != invalid) self.view = try self.named_pred(cfg.view, "view", 1);
    // TLC resolves ALIAS lazily during trace printing and records _ALIASEvalError on failure
    // rather than failing model setup with exit 151.
    if (cfg.alias != invalid) {
        self.alias = self.named_pred(cfg.alias, "alias", 2) catch |err| switch (err) {
            error.ConfigFailed => blk: {
                self.pool.err_msg.clearRetainingCapacity();
                break :blk null;
            },
            else => return err,
        };
    }
    if (cfg.symmetry != invalid) self.symmetry = try self.named_pred(
        cfg.symmetry,
        "symmetry",
        0,
    );
    for (cfg.postconditions.items) |n| {
        try self.postconditions.append(self.gpa, try self.named_pred(n, "postcondition", 1));
    }
    for (cfg.possible.items) |n| {
        const p = try self.named_pred(n, "possible", 2);
        const lvl = try self.level_of(p.node, p.env);
        try self.possible.append(self.gpa, p);
        try self.possible_is_action.append(self.gpa, lvl == 2);
    }
    if (cfg.rl_reward != invalid) self.rl_reward = try self.named_pred(
        cfg.rl_reward,
        "RL reward",
        2,
    );
    assert(self.invariants.items.len == cfg.invariants.items.len);
}

pub const PropItem = struct {
    node: NodeId,
    env: u32,
    name: StrId,
    depth: u32,
};

/// PROPERTIES: [][A]_v becomes an action property, []P an invariant, a state predicate an
/// implied initial condition, anything temporal a liveness property.
pub fn resolve_theorem_prop(
    self: *ModelEnv,
    d: DefId,
    env: u32,
    name: StrId,
) SetupError!NodeId {
    assert(d < self.store.defs.items.len);
    assert(env < self.cells.items.len);
    const def = self.def_of(d);
    if (def.is_sequent or def.body == invalid) {
        return self.config_fail(
            "The theorem {s} cannot be checked as a property.",
            .{self.name_text(name)},
        );
    }
    if (!def.is_theorem) return def.body;
    const body = self.node(def.body);
    if (body != .op or body.op.kind != .imp) return def.body;
    const args = self.node_ids(body.op.args);
    if (args.len != 2) return def.body;
    if (try self.theorem_lhs_matches_spec(args[0], env)) return args[1];
    if (self.node(args[0]) == .ident and try self.is_spec_like_ident(args[0], env)) {
        return self.config_fail(
            "The theorem {s} cannot be checked as a property.",
            .{self.name_text(name)},
        );
    }
    return def.body;
}

pub fn theorem_lhs_matches_spec(self: *ModelEnv, lhs: NodeId, env: u32) error{OutOfMemory}!bool {
    assert(lhs != invalid);
    assert(env < self.cells.items.len);
    if (self.cfg.spec_name == invalid) return false;
    const e = self.node(lhs);
    if (e != .ident or e.ident.module_alias != invalid) return false;
    if (self.has_non_identity_substs(env)) return false;
    const spec = self.root_def(self.cfg.spec_name, "specification");
    const spec_rd = (try or_oom(spec)) orelse return false;
    const res = (try or_oom(self.resolve_ref(e.ident.name, invalid, env, &.{}))) orelse
        return false;
    return res.kind == .sym and res.sym.kind == .def and res.sym.id == spec_rd.def;
}

pub fn has_non_identity_substs(self: *const ModelEnv, env: u32) bool {
    assert(env < self.cells.items.len);
    assert(self.scopes.items.len > 0);
    var sc = self.scope_of(env);
    var depth: u32 = 0;
    while (sc != invalid and depth < 64) : (depth += 1) {
        const scope = self.scopes.items[sc];
        if (scope.inst != invalid) {
            const in = self.store.insts.items[scope.inst];
            for (AstStore.get_slice(ast.Subst, &self.store.substs, in.substs)) |sub| {
                const se = self.node(sub.expr);
                if (se != .ident or se.ident.module_alias != invalid or
                    se.ident.name != sub.target)
                {
                    return true;
                }
            }
        }
        if (scope.subst_env == invalid) break;
        sc = self.scope_of(scope.subst_env);
    }
    return false;
}

pub fn is_spec_like_ident(self: *ModelEnv, lhs: NodeId, env: u32) error{OutOfMemory}!bool {
    assert(lhs != invalid);
    assert(env < self.cells.items.len);
    const e = self.node(lhs);
    if (e != .ident or e.ident.module_alias != invalid) return false;
    const res = (try or_oom(self.resolve_ref(e.ident.name, invalid, env, &.{}))) orelse
        return false;
    if (res.kind != .sym or res.sym.kind != .def) return false;
    const sc_root = self.scopes.items[res.scope].root;
    const lvl = (try or_oom(self.def_level_in(res.sym.id, sc_root))) orelse return false;
    return lvl == 3;
}

pub fn setup_properties(self: *ModelEnv) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    var work: std.ArrayList(PropItem) = .empty;
    defer work.deinit(self.gpa);
    for (self.cfg.properties.items) |pname| {
        try self.setup_property_one(pname, &work);
    }
    assert(work.items.len == 0);
}
