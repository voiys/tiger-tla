//! Enumeration drivers: CASE, expansion, backtracking and variable names.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const m_setup_spec = @import("eval_setup_spec.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const hops_max: u32 = et.hops_max;
const binder_width: u32 = et.binder_width;
const Goal = et.Goal;
const Driver = et.Driver;
const ModelEnv = ev_core.ModelEnv;
const Expansion = m_setup_spec.Expansion;
const ident_or_apply_ref = m_setup_spec.ident_or_apply_ref;

pub fn drv_case(self: *ModelEnv, di: u32, g: Goal, arms_r: RangeSlice, k: u32) Error!void {
    assert(di < self.drivers.items.len);
    const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, arms_r);
    if (k < arms.len) {
        self.drv_wait(di, .case_guard);
        self.drv_pend(di, g, k, 0);
        return self.push_eval(arms[k].guard, g.env, false);
    }
    const other = self.node(g.node).case_expr.other;
    if (other == invalid) return self.undefined_case();
    assert(other != invalid);
    try self.drv_prepend(di, .expr, other, g.env);
}

pub fn drv_next_bound(self: *ModelEnv, di: u32, bounds: RangeSlice, env: u32, k: u32) Error!void {
    assert(k < bounds.len);
    assert(self.drv(di).pending == .bound_set);
    const b = self.bound_at(bounds.start + k);
    if (b.set_node == invalid) return self.fail(
        "TLC cannot handle unbounded quantification.",
        .{},
    );
    try self.push_eval(b.set_node, env, false);
}

/// A use of an operator argument bound to a subexpression selector: `node` in `env`, with the
/// use's `args` (evaluated in `caller`); its expansion is named `name`.
pub const SubReq = struct {
    node: NodeId,
    env: u32,
    args: []const NodeId,
    caller: u32,
    name: StrId,
};
const ExpandStep = union(enum) { done: ?Expansion, sub: SubReq };

/// A use of a definition, LET definition, operator argument or substitution, expanded to its
/// body (TLC enumerates inside definitions), or null for builtins and plain values.
pub fn expand_goal(self: *ModelEnv, n: NodeId, env: u32) Error!?Expansion {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    const q = switch (try self.expand_step(n, env)) {
        .done => |exp| return exp,
        .sub => |q| q,
    };
    const sr = try self.resolve_subexpr_apply(q.node, q.env, q.args, &.{}, q.caller);
    return .{ .node = sr.node, .env = sr.env, .name = q.name, .def = invalid };
}

/// `expand_goal`, except that an operator argument bound to a subexpression selector comes
/// back as that selector, still to resolve.
pub fn expand_step(self: *ModelEnv, n: NodeId, env: u32) Error!ExpandStep {
    assert(n != invalid);
    const ref = ident_or_apply_ref(self.node(n)) orelse return .{ .done = null };
    const all = self.node_ids(ref.args);
    const res = try self.resolve_ref(ref.name, ref.alias, env, all);
    assert(res.skip <= all.len);
    const args = all[res.skip..];
    const name = ref.name;
    switch (res.kind) {
        .sym => return .{ .done = try self.expand_def_res(name, ref.alias, res, args, env) },
        .expr => if (args.len == 0) {
            return .{ .done = .{
                .node = res.node,
                .env = res.env,
                .name = name,
                .def = invalid,
            } };
        },
        .lambda => {
            const exp = try self.expand_lambda(res.node, res.env, args, env, name);
            return .{ .done = exp };
        },
        .local => return self.expand_local(res.cell, args, env, name),
        else => {},
    }
    return .{ .done = null };
}

pub fn expand_local(
    self: *ModelEnv,
    cell: u32,
    args: []const NodeId,
    env: u32,
    name: StrId,
) Error!ExpandStep {
    assert(cell < self.cells.items.len);
    assert(env < self.cells.items.len);
    const c = self.cells.items[cell];
    switch (c.kind) {
        .thunk => if (args.len == 0) {
            return .{ .done = .{ .node = c.a, .env = c.b, .name = name, .def = invalid } };
        },
        .let_val => if (args.len == 0) {
            const body = self.def_of(c.a).body;
            return .{ .done = .{ .node = body, .env = c.b, .name = name, .def = invalid } };
        },
        .op_let, .op_def => if (self.def_params(c.a).len == args.len) {
            const e2 = try self.bind_args(c.a, c.b, args, env);
            const body = self.def_of(c.a).body;
            return .{ .done = .{ .node = body, .env = e2, .name = name, .def = c.a } };
        },
        .op_lambda => return .{ .done = try self.expand_lambda(c.a, c.b, args, env, name) },
        .op_subexpr => return .{ .sub = .{
            .node = c.a,
            .env = c.b,
            .args = args,
            .caller = env,
            .name = name,
        } },
        else => {},
    }
    return .{ .done = null };
}

pub fn expand_lambda(
    self: *ModelEnv,
    lam: NodeId,
    lenv: u32,
    args: []const NodeId,
    env: u32,
    name: StrId,
) Error!?Expansion {
    assert(lenv < self.cells.items.len);
    assert(env < self.cells.items.len);
    const l = self.node(lam).lambda;
    const params = AstStore.get_slice(ast.Param, &self.store.params, l.params);
    if (params.len != args.len) return null;
    var e = lenv;
    for (params, args) |prm, a| e = try self.bind_arg(e, prm, a, env);
    return .{ .node = l.body, .env = e, .name = name, .def = invalid };
}

pub fn drv_pending(self: *ModelEnv, di: u32, d: Driver) Error!void {
    assert(di < self.drivers.items.len);
    assert(self.cells.items.len >= self.cells_frozen);
    const v = self.take();
    self.drv(di).pending = .none;
    switch (d.pending) {
        .test_true => if (!try self.want_bool(v, "action conjunct")) return self.drv_fail(di),
        .assign => try self.drv_assign(di, d.pg_a, v),
        .in_assign => try self.drv_choose_elem(di, d.pg_a, v),
        .subset_assign => {
            if (!self.pool.is_set(v)) return self.pool.fail_value(
                "Attempted to compute SUBSET of the non-set value ",
                v,
                "",
            );
            try self.drv_choose_elem(di, d.pg_a, try self.pool.mk_subset(v));
        },
        .if_cond => {
            const b = try self.want_bool(v, "IF condition");
            try self.drv_prepend(di, .expr, if (b) d.pg_a else d.pg_b, d.pg_env);
        },
        .imp_ante => if (try self.want_bool(v, "=>")) try self.drv_prepend(
            di,
            .expr,
            d.pg_a,
            d.pg_env,
        ),
        .case_guard => {
            const ce = self.node(d.pg_node).case_expr;
            const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, ce.arms);
            if (try self.want_bool(v, "CASE guard")) return self.drv_prepend(
                di,
                .expr,
                arms[d.pg_a].body,
                d.pg_env,
            );
            try self.drv_case(
                di,
                .{ .kind = .expr, .node = d.pg_node, .env = d.pg_env, .next = invalid },
                ce.arms,
                d.pg_a + 1,
            );
        },
        .bound_set => try self.drv_bound_done(di, d, v),
        .unch_enabled => {
            if (self.lookup_enabled(di, d.pg_a)) |now| {
                if (!try self.pool.value_eq(now, v)) return self.drv_fail(di);
            } else try self.drv_assign(di, d.pg_a, v);
        },
        .fcn_apply => try self.drv_fcn_apply_done(di, d, v),
        .fcn_body => try self.drv_prepend(di, .expr, d.pg_node, v),
        .cdot_lhs => try self.drv_cdot_start_rhs(di, d),
        .none => unreachable,
    }
}

pub fn drv_start_cdot(self: *ModelEnv, di: u32, g: Goal, args: []const NodeId) Error!void {
    assert(di < self.drivers.items.len);
    assert(args.len == 2);
    const buf_idx = try self.alloc_cdot_buf();
    self.drv_wait(di, .cdot_lhs);
    self.drv_pend(di, g, buf_idx, args[1]);
    try self.start_cdot_lhs(args[0], g.env, buf_idx);
}

pub fn drv_cdot_start_rhs(self: *ModelEnv, di: u32, d: Driver) Error!void {
    assert(di < self.drivers.items.len);
    const buf_idx = d.pg_a;
    const rhs = d.pg_b;
    assert(buf_idx < self.cdot_bufs.items.len);
    assert(rhs != invalid);
    const n = self.var_count();
    const step_w = @max(n, 1);
    const count: u32 = @intCast(self.cdot_bufs.items[buf_idx].items.len / step_w);
    if (d.mode == .next) self.cdot_extra_generated += count;
    if (count == 0) {
        self.truncate_cdot_bufs(buf_idx);
        return self.drv_fail(di);
    }
    const saved_cur = self.cur;
    const u_slot: u32 = @intCast(self.state_mem.items.len);
    var cp = self.cp_here(di, .cdot_rhs);
    cp.node = rhs;
    cp.env = d.pg_env;
    cp.idx = 1;
    cp.count = count;
    cp.state_mem_len = u_slot;
    cp.cdot_buf = buf_idx;
    try self.new_cp(di, cp);
    try self.state_mem.resize(self.gpa, u_slot + n);
    if (n > 0) {
        @memcpy(
            self.state_mem.items[u_slot .. u_slot + n],
            self.cdot_bufs.items[buf_idx].items[0..n],
        );
    }
    self.cur = u_slot;
    self.bump_epoch();
    try self.drv_prepend(di, .cdot_restore, saved_cur, 0);
    try self.drv_prepend(di, .expr, rhs, d.pg_env);
}

/// Evaluates `f[arg]` in action/init/enabled position: if `f` is a lazy function without a
/// matching EXCEPT override, binds its parameters and continues driving its body (matching
/// TLC's `getNextStatesApplSwitch` / `enabledAppl` / `getInitStatesAppl`).
pub fn drv_fcn_apply_done(self: *ModelEnv, di: u32, d: Driver, v: ValueId) Error!void {
    assert(di < self.drivers.items.len);
    assert(d.pending == .fcn_apply);
    const fa = self.node(d.pg_node).fcn_apply;
    const args = self.node_ids(fa.args);
    assert(args.len > 0);
    try self.aux.append(self.gpa, v);
    if (d.pg_a < args.len) {
        const dd = self.drv(di);
        dd.pending = .fcn_apply;
        dd.pg_a = d.pg_a + 1;
        return self.push_eval(args[d.pg_a], d.pg_env, false);
    }
    const vals = self.aux.items[d.pg_b..];
    assert(vals.len == args.len + 1);
    const fv = vals[0];
    const arg = if (args.len == 1) vals[1] else try self.pool.mk_tuple(
        try self.copy_vals(vals[1..]),
    );
    self.aux.shrinkRetainingCapacity(d.pg_b);
    if (self.pool.tag(fv) == .lazy_fcn) {
        const parts = self.lazy_parts(fv);
        const body_lvl = try self.node_level_in_env(parts.body, parts.lfn.env);
        if (body_lvl < 2) {
            self.drv_wait(di, .test_true);
            return self.push_apply_lazy(fv, arg, false);
        }
        if (try self.lazy_override_lookup(fv, arg)) |ov| {
            if (!try self.want_bool(ov, "action conjunct")) return self.drv_fail(di);
            return;
        }
        self.drv_wait(di, .fcn_body);
        self.drv_pend(
            di,
            .{ .kind = .expr, .node = parts.body, .env = d.pg_env, .next = invalid },
            0,
            0,
        );
        try self.push_op(.apply_lazy, false, fv, arg);
        self.top().d = 1;
        return;
    }
    if (!self.pool.is_fcn_like(fv)) {
        if (self.pool.is_set(fv) or self.pool.tag(fv) == .int_v) return self.pool.fail_value(
            "A non-function (",
            fv,
            ") was applied as a function.",
        );
    }
    const res = try self.pool.fcn_apply(fv, arg);
    if (!try self.want_bool(res, "action conjunct")) return self.drv_fail(di);
}

pub fn drv_assign(self: *ModelEnv, di: u32, var_idx: u32, v: ValueId) Error!void {
    const d = self.drv(di);
    if (d.mode == .enabled) {
        assert(var_idx != invalid);
        assert(self.lookup_enabled(di, var_idx) == null);
        try self.enabled_binds.append(self.gpa, .{ .name = var_idx, .val = v });
        d.n_assigned += 1;
        return;
    }
    assert(var_idx < self.var_count());
    assert(self.state_mem.items[d.target + var_idx] == none);
    self.state_mem.items[d.target + var_idx] = v;
    d.n_assigned += 1;
    try self.trail.append(self.gpa, var_idx);
}

/// x' \in S: one choice point over the elements of S.
pub fn drv_choose_elem(self: *ModelEnv, di: u32, var_idx: u32, s: ValueId) Error!void {
    assert(di < self.drivers.items.len);
    assert(s != none);
    if (!self.pool.is_set(s)) return self.pool.fail_value(
        "Attempted to enumerate the non-set value ",
        s,
        "",
    );
    if (self.drv(di).mode == .init and self.pool.should_stream(s)) {
        return @import("eval_init_stream.zig").choose_elem_cursor(self, di, var_idx, s);
    }
    const c = try self.pool.elems(s);
    const n = self.pool.elem_count(c);
    if (n == 0) return self.drv_fail(di);
    const cache = @import("eval_filter_cache.zig");
    const selection = if (self.init_mode and self.selections.items.len != 0)
        try cache.lookup(self, di, var_idx, c)
    else
        invalid;
    const first = cache.next(self, selection, 0, n);
    if (first == n) return self.drv_fail(di);
    const second = cache.next(self, selection, first + 1, n);
    if (second < n) {
        var cp = self.cp_here(di, .elems);
        cp.set = c;
        cp.selection = selection;
        cp.idx = second;
        cp.count = n;
        cp.var_idx = var_idx;
        try self.new_cp(di, cp);
    }
    try self.drv_assign(di, var_idx, self.pool.elem_at(c, first));
}

pub fn drv_bound_done(self: *ModelEnv, di: u32, d: Driver, s: ValueId) Error!void {
    const q = self.node(d.pg_node).quant;
    const bidx = d.pg_a;
    assert(bidx < q.bounds.len);
    assert(d.pending == .bound_set);
    if (d.pg_c == 0 and q.bounds.len == 1 and bidx == 0) {
        const b = self.bound_at(q.bounds.start);
        const tag = self.pool.tag(s);
        const lazy_subset = tag == .subset or tag == .k_subset;
        if (!b.is_tuple and b.names.len == 1 and lazy_subset) {
            return drv_exists_cursor(self, di, d, q.body, b, s);
        }
    }
    try self.add_binders(q.bounds.start + bidx, s);
    if (bidx + 1 < q.bounds.len) {
        const dd = self.drv(di);
        dd.pending = .bound_set;
        dd.pg_a = bidx + 1;
        return self.drv_next_bound(di, q.bounds, d.pg_env, bidx + 1);
    }
    const base = d.pg_b;
    const count: u32 = (@as(u32, @intCast(self.aux.items.len)) - base) / binder_width;
    if (d.pg_c == 1) return self.drv_forall(di, base, count, q.body, d.pg_env);
    if (!self.binders_start(base, count)) {
        self.aux.shrinkRetainingCapacity(base);
        return self.drv_fail(di);
    }
    var cp = self.cp_here(di, .exists);
    cp.node = q.body;
    cp.env = d.pg_env;
    cp.aux_base = base;
    cp.binders = count;
    try self.new_cp(di, cp);
    try self.drv_prepend(di, .expr, q.body, try self.binders_env(base, count, d.pg_env));
}

/// `\E x \in SUBSET S : P` (or `kSubset`) in an action: one choice point that streams the
/// subsets through a `ProductCursor` instead of materializing all of them.
pub fn drv_exists_cursor(
    self: *ModelEnv,
    di: u32,
    d: Driver,
    body: NodeId,
    b: ast.Bound,
    s: ValueId,
) Error!void {
    assert(di < self.drivers.items.len);
    assert(!b.is_tuple);
    assert(b.names.len == 1);
    var first: ValueId = none;
    const cidx: u32 = cidx: {
        // `cur` owns its buffers until `push_cursor` moves it into `cursors`.
        var cur = try value.ProductCursor.init(&self.pool, s, none, .{});
        errdefer cur.deinit(self.gpa);
        first = (try cur.next(&self.pool)) orelse {
            cur.deinit(self.gpa);
            return self.drv_fail(di);
        };
        break :cidx try self.push_cursor(cur);
    };
    var cp = self.cp_here(di, .exists_cursor);
    cp.node = body;
    cp.env = d.pg_env;
    cp.cursor = cidx;
    cp.bind_name = self.str_ids(b.names)[0];
    {
        // once the choice point is on `cps`, `pop_cp` owns the cursor
        errdefer self.pop_cursor(cidx);
        try self.new_cp(di, cp);
    }
    assert(first != none);
    const env1 = try self.bind_val(d.pg_env, cp.bind_name, first);
    try self.drv_prepend(di, .expr, body, env1);
}

/// \A in an action: a conjunction over all bindings, in TLC's order.
pub fn drv_forall(
    self: *ModelEnv,
    di: u32,
    base: u32,
    count: u32,
    body: NodeId,
    env: u32,
) Error!void {
    assert(di < self.drivers.items.len);
    var envs: std.ArrayList(u32) = .empty;
    defer envs.deinit(self.gpa);
    if (self.binders_start(base, count)) {
        var guard: u64 = 0;
        while (true) : (guard += 1) {
            assert(guard < 1 << 40);
            try envs.append(self.gpa, try self.binders_env(base, count, env));
            if (!self.binders_next(base, count, true)) break;
        }
    }
    self.aux.shrinkRetainingCapacity(base);
    var k = envs.items.len;
    while (k > 0) {
        k -= 1;
        try self.drv_prepend(di, .expr, body, envs.items[k]);
    }
}

/// UNCHANGED e: a variable is assigned its current value (or compared with it), a tuple is
/// split, a definition expanded; anything else is compared as a value.
pub fn drv_unchanged(self: *ModelEnv, di: u32, g: Goal) Error!void {
    assert(di < self.drivers.items.len);
    assert(g.node != invalid);
    const e = self.node(g.node);
    if (e == .op and e.op.kind == .tuple) {
        const items = self.node_ids(e.op.args);
        var k = items.len;
        while (k > 0) {
            k -= 1;
            try self.drv_prepend(di, .unchanged, items[k], g.env);
        }
        return;
    }
    if (self.drv(di).mode == .enabled) {
        if (try self.as_var_name(g.node, g.env, di)) |name| {
            self.drv_wait(di, .unch_enabled);
            self.drv_pend(di, g, name, 0);
            return self.push_eval(g.node, g.env, false);
        }
    } else if (try self.as_var(g.node, g.env)) |idx| {
        const d = self.drv(di).*;
        const old = self.state_mem.items[self.cur + idx];
        if (old == none) return self.undefined_ident(self.vars.items[idx]);
        self.reads_cur += 1;
        const now = self.state_mem.items[d.target + idx];
        if (now == none) return self.drv_assign(di, idx, old);
        if (!try self.pool.value_eq(now, old)) return self.drv_fail(di);
        return;
    }
    if (!try is_param_apply(self, g.node, g.env)) {
        if (try self.expand_goal(g.node, g.env)) |exp| return self.drv_prepend(
            di,
            .unchanged,
            exp.node,
            exp.env,
        );
    }
    self.drv_wait(di, .test_true);
    try self.push_unch(g.node, g.env, false);
}

/// True when `n` applies a non-instance operator to >= 1 user argument (`I(x)`). TLC does
/// not expand such applications when looking for an assignment or UNCHANGED LHS.
fn is_param_apply(self: *ModelEnv, n: NodeId, env: u32) Error!bool {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    const e = self.node(n);
    if (e != .apply) return false;
    const all = self.node_ids(e.apply.args);
    if (all.len == 0) return false;
    const res = try self.resolve_ref(e.apply.op_name, e.apply.module_alias, env, all);
    return all.len > res.skip;
}

/// The variable `lhs` assigns: `x'` in an action, `x` in an initial predicate (also through
/// definitions, LET and operator arguments). Returns a root variable index for `.init`/`.next`,
/// or a variable `StrId` for `.enabled`; null when not an unassigned variable.
pub fn target_var(self: *ModelEnv, di: u32, lhs: NodeId, env: u32) Error!?u32 {
    assert(di < self.drivers.items.len);
    const d = self.drv(di).*;
    if (d.mode == .enabled) {
        if (self.prime_depth != 0) return null;
        const name = (try self.primed_var_name(lhs, env, di)) orelse return null;
        if (self.lookup_enabled(di, name) != null) return null;
        return name;
    }
    var idx: ?u32 = null;
    if (d.mode == .init) {
        idx = try self.as_var(lhs, env);
    } else if (self.prime_depth == 0) {
        if (try self.primed_var_name(lhs, env, invalid)) |name| {
            idx = self.var_index.get(name);
        }
    }
    const i = idx orelse return null;
    assert(i < self.var_count());
    if (self.state_mem.items[d.target + i] != none) return null;
    return i;
}

pub fn primed_var_name(self: *ModelEnv, lhs: NodeId, env0: u32, cutoff_di: u32) Error!?StrId {
    assert(lhs != invalid);
    assert(env0 < self.cells.items.len);
    var n = lhs;
    var env = env0;
    var hops: u32 = 0;
    while (hops < hops_max) : (hops += 1) {
        switch (self.node(n)) {
            .op => |o| {
                if (o.kind != .prime) return null;
                return self.as_var_name(self.node_ids(o.args)[0], env, cutoff_di);
            },
            .let_in => |l| {
                env = try self.bind_let(l.defs, l.insts, env);
                n = l.body;
            },
            .label => |lb| n = lb.body,
            .subexpr => {
                const sr = try self.resolve_subexpr(n, env);
                n = sr.node;
                env = sr.env;
            },
            .ident, .apply => {
                if (try is_param_apply(self, n, env)) return null;
                const exp = try self.expand_goal(n, env) orelse return null;
                n = exp.node;
                env = exp.env;
            },
            else => return null,
        }
    }
    assert(hops == hops_max);
    return null;
}

pub fn as_var(self: *ModelEnv, n0: NodeId, env0: u32) Error!?u32 {
    assert(n0 != invalid);
    assert(env0 < self.cells.items.len);
    const name = (try self.as_var_name(n0, env0, invalid)) orelse return null;
    return self.var_index.get(name);
}

/// The variable name `n` denotes, looking through definitions, LET, operator arguments and
/// instance substitutions (stopping at `cutoff_di`'s barrier when inside `ENABLED`); null for
/// anything else.
pub fn as_var_name(self: *ModelEnv, n0: NodeId, env0: u32, cutoff_di: u32) Error!?StrId {
    assert(n0 != invalid);
    assert(env0 < self.cells.items.len);
    var n = n0;
    var env = env0;
    var hops: u32 = 0;
    while (hops < hops_max) : (hops += 1) {
        const e = self.node(n);
        if (e == .let_in) {
            env = try self.bind_let(e.let_in.defs, e.let_in.insts, env);
            n = e.let_in.body;
            continue;
        }
        if (e == .label) {
            n = e.label.body;
            continue;
        }
        if (e == .subexpr) {
            const sr = try self.resolve_subexpr(n, env);
            n = sr.node;
            env = sr.env;
            continue;
        }
        const ref = ident_or_apply_ref(e) orelse return null;
        const args = self.node_ids(ref.args);
        const res = try self.resolve_ref_cutoff(ref.name, ref.alias, env, args, cutoff_di);
        if (args.len > res.skip) return null;
        if (res.kind == .sym and res.sym.kind == .variable) {
            if (res.skip != args.len) return null;
            return res.name;
        }
        if (res.kind == .expr and res.skip == args.len) {
            n = res.node;
            env = res.env;
            continue;
        }
        const exp = try self.expand_goal(n, env) orelse return null;
        n = exp.node;
        env = exp.env;
    }
    assert(hops == hops_max);
    return null;
}
