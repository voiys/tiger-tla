//! Lazy function domains / memo, then the first enumeration drivers.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const NodeId = ast.NodeId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const enabled_state_base: u32 = et.enabled_state_base;
const Frame = et.Frame;
const Mode = et.Mode;
const Pending = et.Pending;
const GoalKind = et.GoalKind;
const Goal = et.Goal;
const CpKind = et.CpKind;
const Cp = et.Cp;
const Driver = et.Driver;
const ModelEnv = ev_core.ModelEnv;

pub fn lazy_prepare_dom(
    self: *ModelEnv,
    bounds: RangeSlice,
    sets: []const ValueId,
    arg: ValueId,
    soft: bool,
) Error!DomCheck {
    assert(arg != none);
    const base = self.aux.items.len;
    try self.lazy_positions(bounds, sets, &self.aux);
    const n = self.aux.items.len - base;
    assert(n > 0);
    if (n > 1 and (self.pool.tag(arg) != .tuple or self.pool.fcn_len(arg) != n)) {
        return if (soft) .miss else .oob;
    }
    return .ok;
}

const DomCheck = enum { ok, wait, miss, oob };

/// Checks each domain position of a lazy function call, yielding to `.mem` for `filter_set`.
pub fn lazy_check_dom(self: *ModelEnv, abase: u32, arg: ValueId, soft: bool) Error!DomCheck {
    assert(abase <= self.aux.items.len);
    assert(arg != none);
    const p = &self.pool;
    const n: u32 = @intCast(self.aux.items.len - abase);
    const t = self.top();
    while (t.c < n) : ({
        t.c += 1;
        t.step = 3;
    }) {
        const x = if (n == 1) arg else p.kid(arg, t.c);
        const dom_s = self.aux.items[abase + t.c];
        if (t.step != 8 and p.tag(dom_s) == .set_enum and p.has_lazy(dom_s)) {
            t.step = 7;
            try self.push_op(.force, false, dom_s, 0);
            return .wait;
        }
        if (try p.try_fast_contains(dom_s, x)) |yes| {
            if (!yes) return if (soft) .miss else .oob;
            continue;
        }
        const base = try p.mem_begin(dom_s, x);
        switch (try p.mem_step(base, null)) {
            .done => |yes| if (!yes) return if (soft) .miss else .oob,
            .filter => |flt| {
                t.step = 4;
                try self.push_mem_resumed(base, flt.handle, flt.val, flt.dom);
                return .wait;
            },
        }
    }
    return .ok;
}

pub fn lazy_override_lookup(self: *ModelEnv, lf: ValueId, arg: ValueId) Error!?ValueId {
    assert(lf != none);
    const e = self.pool.get(lf);
    assert(e.tag == .lazy_fcn);
    var k: u32 = e.n;
    while (k > 0) {
        k -= 1;
        if (try self.pool.value_eq(
            self.pool.kid(lf, k),
            arg,
        )) return self.pool.kid(lf, e.n + k);
    }
    return null;
}

pub fn lazy_lookup(self: *ModelEnv, lf: ValueId, arg: ValueId) Error!?ValueId {
    assert(lf != none);
    if (try self.lazy_override_lookup(lf, arg)) |v| return v;
    const e = self.pool.get(lf);
    assert(e.tag == .lazy_fcn);
    if (self.lazy_parts(lf).rec == invalid) return null;
    const fp128 = self.pool.value_fp(arg) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    const fp = fp128.fold64();
    const hit = self.memo.get(.{ .handle = e.b, .fp = fp }) orelse return null;
    if (!try self.pool.value_eq(hit.arg, arg)) return null;
    return hit.result;
}

pub fn memo_put(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.op == .apply_lazy);
    const fp = (self.pool.value_fp(f.b) catch return).fold64();
    const h = self.pool.get(f.a).b;
    try self.memo.put(self.gpa, .{ .handle = h, .fp = fp }, .{ .arg = f.b, .result = v });
}

pub fn lazy_bind(
    self: *ModelEnv,
    env0: u32,
    bounds: RangeSlice,
    pos_len: u32,
    arg: ValueId,
) Error!u32 {
    assert(env0 < self.cells.items.len);
    assert(pos_len > 0);
    if (pos_len == 1) return self.bind_bound(env0, self.bound_at(bounds.start), arg);
    var env = env0;
    var i: u32 = 0;
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
        const cnt: u32 = if (b.is_tuple) 1 else b.names.len;
        var j: u32 = 0;
        while (j < cnt) : (j += 1) {
            const x = self.pool.kid(arg, i);
            env = if (b.is_tuple) try self.bind_tuple(env, b.names, x) else try self.bind_val(
                env,
                self.str_ids(b.names)[j],
                x,
            );
            i += 1;
        }
    }
    assert(i == pos_len);
    return env;
}

pub fn begin_lazy_not_in_domain(self: *ModelEnv, f: Frame, is_rec: bool) Error!void {
    assert(f.op == .apply_lazy);
    assert(f.abase <= self.aux.items.len);
    if (!is_rec and f.abase < self.aux.items.len) {
        var prod: u64 = 1;
        var ok = true;
        for (self.aux.items[f.abase..]) |ds| {
            if (!self.pool.enumerable(ds)) {
                ok = false;
                break;
            }
            var sz = self.pool.known_size(ds);
            if (sz < 0) {
                sz = self.pool.set_size(ds) catch |err| switch (err) {
                    error.EvalFailed => -1,
                    else => |e| return e,
                };
            }
            if (sz < 0 or sz > 1024) {
                ok = false;
                break;
            }
            prod = prod *| @as(u64, @intCast(sz));
            if (prod > 1024) {
                ok = false;
                break;
            }
        }
        if (ok) {
            self.aux.shrinkRetainingCapacity(f.abase);
            self.vstack.shrinkRetainingCapacity(f.vbase);
            self.top().step = 5;
            return self.push_op(.force, false, f.a, 0);
        }
    }
    return self.not_in_domain(f.b);
}

pub fn lazy_not_in_domain_fmt(self: *ModelEnv, fv: ValueId, arg: ValueId) Error {
    assert(fv != none);
    assert(arg != none);
    const p = &self.pool;
    var single: std.ArrayList(u8) = .empty;
    defer single.deinit(self.gpa);
    try p.format_value(fv, &single);
    p.msg_reset();
    try p.msg_text("In applying the function\n");
    if (p.tag(fv) == .fcn and single.items.len > 80 and p.fcn_len(fv) > 0) {
        const n = p.fcn_len(fv);
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            try p.msg_text(if (i == 0) "( " else "  ");
            try p.msg_val(try p.fcn_dom_at(fv, i));
            try p.msg_text(" :> ");
            try p.msg_val(p.fcn_val_at(fv, i));
            try p.msg_text(if (i + 1 < n) " @@\n" else " )");
        }
    } else {
        try p.msg_text(single.items);
    }
    try p.msg_text(",\nthe first argument is:\n");
    try p.msg_val(arg);
    try p.msg_text("\nwhich is not in its domain.\n");
    return error.EvalFailed;
}

pub fn not_in_domain(self: *ModelEnv, arg: ValueId) Error {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(arg != none);
    return self.pool.fail_value(
        "Attempted to apply function to argument ",
        arg,
        ", which is not in the domain of the function.",
    );
}

// ================================================================ enumeration drivers

const goals_max: u32 = 1 << 20;

pub fn cons_goal(self: *ModelEnv, kind: GoalKind, n: NodeId, env: u32, next: u32) Error!u32 {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    if (self.goals.items.len >= goals_max) {
        return self.fail(
            "Stack overflow while evaluating the specification (recursion too deep).",
            .{},
        );
    }
    const id: u32 = @intCast(self.goals.items.len);
    try self.goals.append(self.gpa, .{ .kind = kind, .node = n, .env = env, .next = next });
    return id;
}

pub fn trail_len(self: *const ModelEnv, mode: Mode) u32 {
    assert(self.frozen);
    assert(self.drivers.items.len < (1 << 20));
    const n = if (mode == .enabled) self.enabled_binds.items.len else self.trail.items.len;
    return @intCast(n);
}

/// Starts enumerating the satisfying assignments of the goal list `goals`: initial states
/// (init), successor states (next), or just whether one exists (enabled).
pub fn start_driver_goals(
    self: *ModelEnv,
    mode: Mode,
    goals: u32,
    goals_base: u32,
    action: u32,
) Error!void {
    assert(self.frozen);
    assert(goals_base <= self.goals.items.len);
    assert(mode != .cdot_lhs);
    const di: u32 = @intCast(self.drivers.items.len);
    assert(di < (1 << 20));
    var target: u32 = undefined;
    var en_scope: u32 = invalid;
    switch (mode) {
        .init => target = self.cur,
        .next => target = self.nxt,
        .enabled => {
            assert(goals != invalid);
            assert(goals < self.goals.items.len);
            target = enabled_state_base + di;
            en_scope = self.scope_of(self.goals.items[goals].env);
        },
        .cdot_lhs => unreachable,
    }
    assert(target != invalid);
    try self.drivers.append(self.gpa, .{
        .mode = mode,
        .goals = goals,
        .goals_base = goals_base,
        .cp_base = @intCast(self.cps.items.len),
        .trail_base = self.trail_len(mode),
        .state_mem_base = @intCast(self.state_mem.items.len),
        .cdot_buf_base = @intCast(self.cdot_bufs.items.len),
        .target = target,
        .saved_cur = self.cur,
        .saved_nxt = self.nxt,
        .saved_init = self.init_mode,
        .saved_prime = self.prime_depth,
        .en_scope = en_scope,
        .action = action,
    });
    if (mode == .enabled) {
        self.nxt = target;
        self.init_mode = false;
        self.prime_depth = 0;
    }
    try self.push_op(.driver, false, di, 0);
}

pub fn start_cdot_lhs(self: *ModelEnv, lhs: NodeId, env: u32, out_buf: u32) Error!void {
    assert(self.frozen);
    assert(lhs < self.store.nodes.items.len);
    assert(out_buf < self.cdot_bufs.items.len);
    const di: u32 = @intCast(self.drivers.items.len);
    assert(di < (1 << 20));
    const goals_base: u32 = @intCast(self.goals.items.len);
    const state_mem_base: u32 = @intCast(self.state_mem.items.len);
    const n = self.var_count();
    try self.state_mem.resize(self.gpa, state_mem_base + n);
    @memset(self.state_mem.items[state_mem_base..], none);
    const g = try self.cons_goal(.expr, lhs, env, invalid);
    try self.drivers.append(self.gpa, .{
        .mode = .cdot_lhs,
        .goals = g,
        .goals_base = goals_base,
        .cp_base = @intCast(self.cps.items.len),
        .trail_base = self.trail_len(.cdot_lhs),
        .state_mem_base = state_mem_base,
        .cdot_buf_base = @intCast(self.cdot_bufs.items.len),
        .cdot_out = out_buf,
        .target = state_mem_base,
        .saved_cur = self.cur,
        .saved_nxt = self.nxt,
        .saved_init = self.init_mode,
        .saved_prime = self.prime_depth,
        .action = invalid,
    });
    self.nxt = state_mem_base;
    self.init_mode = false;
    self.prime_depth = 0;
    try self.push_op(.driver, false, di, 0);
}

pub fn start_driver(self: *ModelEnv, mode: Mode, n: NodeId, env: u32, action: u32) Error!void {
    assert(n < self.store.nodes.items.len);
    const goals_base: u32 = @intCast(self.goals.items.len);
    const g = try self.cons_goal(.expr, n, env, invalid);
    assert(g < self.goals.items.len);
    try self.start_driver_goals(mode, g, goals_base, action);
}

pub fn drv(self: *ModelEnv, di: u32) *Driver {
    assert(di < self.drivers.items.len);
    assert(di == self.drivers.items.len - 1);
    return &self.drivers.items[di];
}

pub fn step_driver(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    const d = self.drv(f.a).*;
    assert(f.op == .driver);
    if (d.pending != .none) return self.drv_pending(f.a, d);
    if (d.backtrack) return self.drv_backtrack(f.a);
    if (d.goals == invalid) return self.drv_solution(f.a);
    const g = self.goals.items[d.goals];
    self.drv(f.a).goals = g.next;
    switch (g.kind) {
        .expr => try self.drv_goal(f.a, g),
        .unchanged => try self.drv_unchanged(f.a, g),
        .not_unchanged => {
            self.drv_wait(f.a, .test_true);
            try self.push_unch(g.node, g.env, true);
        },
        .cdot_restore => {
            assert(g.node < self.state_mem.items.len);
            self.cur = g.node;
            self.bump_epoch();
        },
    }
}

pub fn drv_wait(self: *ModelEnv, di: u32, p: Pending) void {
    assert(p != .none);
    const d = self.drv(di);
    assert(d.pending == .none);
    d.pending = p;
}

pub fn drv_test(self: *ModelEnv, di: u32, g: Goal) Error!void {
    assert(di < self.drivers.items.len);
    assert(g.kind == .expr);
    self.drv_wait(di, .test_true);
    try self.push_eval(g.node, g.env, false);
}

pub fn drv_prepend(self: *ModelEnv, di: u32, kind: GoalKind, n: NodeId, env: u32) Error!void {
    assert(di < self.drivers.items.len);
    const d = self.drv(di);
    const rest = d.goals;
    const g = try self.cons_goal(kind, n, env, rest);
    self.drv(di).goals = g;
    assert(self.goals.items[g].next == rest);
}

pub fn drv_prepend_all(self: *ModelEnv, di: u32, nodes: []const NodeId, env: u32) Error!void {
    assert(di < self.drivers.items.len);
    var k = nodes.len;
    while (k > 0) {
        k -= 1;
        try self.drv_prepend(di, .expr, nodes[k], env);
    }
    assert(self.drv(di).goals != invalid or nodes.len == 0);
}

pub fn new_cp(self: *ModelEnv, di: u32, cp: Cp) Error!void {
    const d = self.drv(di);
    assert(cp.trail == self.trail_len(d.mode));
    assert(cp.n_assigned == d.n_assigned);
    var pushed = cp;
    const wants_mark = d.mode == .init or (d.mode == .next and cp.kind == .exists_cursor);
    if (wants_mark and self.can_rewind_eval()) {
        try self.push_eval_mark(@intCast(self.frames.items.len - 1));
        pushed.has_eval_mark = true;
    }
    errdefer if (pushed.has_eval_mark) self.pop_eval_mark();
    try self.cps.append(self.gpa, pushed);
}

pub fn pop_cp(self: *ModelEnv) void {
    assert(self.cps.items.len > 0);
    const cp = self.cps.pop().?;
    assert(!cp.has_eval_mark or self.eval_marks.items.len > 0);
    if (cp.has_eval_mark) self.pop_eval_mark();
    if (cp.kind == .exists_cursor or cp.kind == .elems_cursor) self.pop_cursor(cp.cursor);
}

pub fn maybe_rewind_cp_mark(self: *ModelEnv, cp: Cp) void {
    if (!cp.has_eval_mark) return;
    assert(self.eval_marks.items.len > 0);
    const m = self.eval_marks.items[self.eval_marks.items.len - 1];
    assert(self.pool.scratch_rewind_depth > 0);
    if (m.pool.entries < self.init_row_scr_floor) {
        @import("eval_setup_props.zig").advance_top_mark(self);
        return;
    }
    self.rewind_mark_if_large(m);
}

pub fn cp_here(self: *ModelEnv, di: u32, kind: CpKind) Cp {
    assert(di < self.drivers.items.len);
    const d = self.drv(di);
    const tlen = self.trail_len(d.mode);
    assert(d.trail_base <= tlen);
    return .{
        .kind = kind,
        .goals = d.goals,
        .goals_len = @intCast(self.goals.items.len),
        .trail = tlen,
        .n_assigned = d.n_assigned,
        .cur = self.cur,
        .aux_base = @intCast(self.aux.items.len),
    };
}

pub fn drv_goal(self: *ModelEnv, di: u32, g: Goal) Error!void {
    assert(di < self.drivers.items.len);
    assert(g.node != invalid);
    const d = self.drv(di).*;
    const all = d.mode != .enabled and d.n_assigned == self.var_count();
    if (all) return self.drv_test(di, g);
    switch (self.node(g.node)) {
        .op => |o| try self.drv_op(di, g, o.kind, self.node_ids(o.args)),
        .if_expr => |i| {
            self.drv_wait(di, .if_cond);
            self.drv_pend(di, g, i.then_br, i.else_br);
            try self.push_eval(i.cond, g.env, false);
        },
        .case_expr => |c| try self.drv_case(di, g, c.arms, 0),
        .let_in => |l| try self.drv_prepend(
            di,
            .expr,
            l.body,
            try self.bind_let(l.defs, l.insts, g.env),
        ),
        .quant => |q| {
            self.drv_wait(di, .bound_set);
            self.drv_pend(di, g, 0, @intCast(self.aux.items.len));
            self.drv(di).pg_c = @intFromBool(q.is_forall);
            try self.drv_next_bound(di, q.bounds, g.env, 0);
        },
        .ident, .apply => {
            if (try self.expand_goal(g.node, g.env)) |exp| return self.drv_prepend(
                di,
                .expr,
                exp.node,
                exp.env,
            );
            try self.drv_test(di, g);
        },
        .label => |lb| try self.drv_prepend(di, .expr, lb.body, g.env),
        .subexpr => {
            const sr = try self.resolve_subexpr(g.node, g.env);
            try self.drv_prepend(di, .expr, sr.node, sr.env);
        },
        .apply_expr => |ae| {
            if (self.node(ae.callee) == .subexpr) {
                const sr = try self.resolve_subexpr_apply(g.node, g.env, &.{}, &.{}, g.env);
                return self.drv_prepend(di, .expr, sr.node, sr.env);
            }
            try self.drv_test(di, g);
        },
        .fcn_apply => |fa| {
            self.drv_wait(di, .fcn_apply);
            self.drv_pend(di, g, 0, @intCast(self.aux.items.len));
            try self.push_eval(fa.fcn, g.env, d.mode != .init);
        },
        else => try self.drv_test(di, g),
    }
}

pub fn drv_pend(self: *ModelEnv, di: u32, g: Goal, a: u32, b: u32) void {
    assert(di < self.drivers.items.len);
    const d = self.drv(di);
    d.pg_node = g.node;
    d.pg_env = g.env;
    d.pg_a = a;
    d.pg_b = b;
    assert(d.pending != .none);
}

pub fn drv_op(
    self: *ModelEnv,
    di: u32,
    g: Goal,
    kind: ast.OpKind,
    args: []const NodeId,
) Error!void {
    assert(di < self.drivers.items.len);
    assert(g.node != invalid);
    const mode = self.drv(di).mode;
    switch (kind) {
        .and_op, .conj_list => return self.drv_prepend_all(di, args, g.env),
        .or_op, .disj_list => {
            if (args.len == 0) return self.drv_fail(di);
            if (args.len > 1) {
                var cp = self.cp_here(di, .disj);
                cp.node = g.node;
                cp.env = g.env;
                cp.idx = 1;
                cp.count = @intCast(args.len);
                try self.new_cp(di, cp);
            }
            return self.drv_prepend(di, .expr, args[0], g.env);
        },
        .imp => {
            self.drv_wait(di, .imp_ante);
            self.drv_pend(di, g, args[1], 0);
            return self.push_eval(args[0], g.env, false);
        },
        .eq, .in_set, .subseteq => if (kind != .subseteq or
            try self.find_shadowed_op(.subseteq, g.env) == null)
        {
            if (try self.target_var(di, args[0], g.env)) |v| {
                const p: Pending = switch (kind) {
                    .eq => .assign,
                    .in_set => .in_assign,
                    else => .subset_assign,
                };
                self.drv_wait(di, p);
                self.drv_pend(di, g, v, 0);
                return self.push_eval(args[1], g.env, false);
            }
        },
        .unchanged => if (mode != .init) return self.drv_prepend(
            di,
            .unchanged,
            args[0],
            g.env,
        ),
        .box_act => if (mode != .init) {
            var cp = self.cp_here(di, .alt_goal);
            cp.node = args[1];
            cp.env = g.env;
            cp.alt_kind = .unchanged;
            try self.new_cp(di, cp);
            return self.drv_prepend(di, .expr, args[0], g.env);
        },
        .angle_act => if (mode != .init) {
            try self.drv_prepend(di, .not_unchanged, args[1], g.env);
            return self.drv_prepend(di, .expr, args[0], g.env);
        },
        .cdot => if (mode != .init) return self.drv_start_cdot(di, g, args),
        else => {},
    }
    try self.drv_test(di, g);
}

pub fn drv_fail(self: *ModelEnv, di: u32) Error!void {
    assert(di < self.drivers.items.len);
    const d = self.drv(di);
    assert(d.pending == .none);
    d.backtrack = true;
}
