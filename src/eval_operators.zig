//! Standard operators: sets, junctions, domains.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const NodeId = ast.NodeId;
const invalid = intern.invalid_id;
const none = value.none;
const Frame = et.Frame;
const ModelEnv = ev_core.ModelEnv;

pub fn set_op1(self: *ModelEnv, s: ValueId, t: value.Tag) Error!ValueId {
    assert(s != none);
    assert(t == .subset);
    if (!self.pool.is_set(s)) return self.pool.fail_value(
        "Attempted to compute SUBSET of the non-set value ",
        s,
        "",
    );
    return self.pool.mk_subset(s);
}

pub fn cross(self: *ModelEnv, xs: []const ValueId) Error!ValueId {
    assert(xs.len <= std.math.maxInt(u32));
    for (xs) |s| {
        if (!self.pool.is_set(s)) return self.pool.fail_value(
            "Attempted to compute the cartesian product with the non-set value ",
            s,
            "",
        );
    }
    assert(xs.len >= 2);
    return self.pool.mk_cross(try self.copy_vals(xs));
}

pub fn fcn_set(self: *ModelEnv, d: ValueId, r: ValueId) Error!ValueId {
    assert(r != none);
    if (!self.pool.is_set(d)) return self.pool.fail_value(
        "Attempted to form a set of functions from the non-set value ",
        d,
        "",
    );
    if (!self.pool.is_set(r)) return self.pool.fail_value(
        "Attempted to form a set of functions to the non-set value ",
        r,
        "",
    );
    assert(d != none);
    return self.pool.mk_fcn_set(d, r);
}

/// /\ and \/ (n-ary), short-circuiting left to right: untaken operands are never evaluated.
pub fn ev_junction(self: *ModelEnv, f: Frame, kind: ast.OpKind, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    const is_and = kind == .and_op or kind == .conj_list;
    if (f.step > 0) {
        const b = try self.want_bool(self.take(), if (is_and) "/\\" else "\\/");
        if (b != is_and) return self.finish(self.pool.mk_bool(b));
    }
    if (f.step == args.len) return self.finish(self.pool.mk_bool(is_and));
    assert(f.step < args.len);
    self.top().step = f.step + 1;
    try self.push_eval(args[f.step], f.env, f.lazy);
}

pub fn ev_implies(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(args.len == 2);
    switch (f.step) {
        0 => {
            self.top().step = 1;
            try self.push_eval(args[0], f.env, f.lazy);
        },
        1 => {
            if (!try self.want_bool(self.take(), "=>")) return self.finish(
                self.pool.mk_bool(true),
            );
            self.top().step = 2;
            try self.push_eval(args[1], f.env, f.lazy);
        },
        else => try self.finish(self.pool.mk_bool(try self.want_bool(self.take(), "=>"))),
    }
}

pub fn ev_membership(self: *ModelEnv, f: Frame, in: bool, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 4) return self.pool.fail_value(
        "Attempted to check membership in the non-set value\n",
        self.take(),
        "",
    );
    if (f.step == 5) {
        self.vstack.items[f.vbase] = self.take();
        self.top().d |= 1;
        self.top().step = 2;
    } else if (f.step == 6) {
        self.vstack.items[f.vbase + 1] = self.take();
        self.top().d |= 2;
        self.top().step = 2;
    }
    if (f.step < 2) {
        // Keep filtered sets lazy on the RHS while propagating KeepLazy to both sides.
        self.top().step = f.step + 1;
        const rhs = f.step == 1;
        return self.push_eval_mode(args[f.step], f.env, f.lazy, rhs);
    }
    assert(self.vstack.items.len == f.vbase + 2);
    const xs = self.args_slice(f);
    const x = xs[0];
    const s = xs[1];
    if (self.pool.tag(s) == .lazy_fcn) {
        // Not a set: force it (as an eager evaluation would) for the error message.
        self.top().step = 4;
        return self.push_op(.force, false, s, 0);
    }
    const forced_bits = self.top().d;
    if ((forced_bits & 1) == 0 and self.pool.tag(s) != .fcn_set and
        self.pool.has_lazy(x))
    {
        self.top().step = 5;
        return self.push_op(.force, false, x, 0);
    }
    if ((forced_bits & 2) == 0 and self.pool.tag(s) == .set_enum and self.pool.has_lazy(s)) {
        self.top().step = 6;
        return self.push_op(.force, false, s, 0);
    }
    if (self.pool.tag(x) == .lazy_fcn and self.pool.tag(s) == .fcn_set) {
        const ex = self.pool.get(x);
        if (ex.i > 0 and ex.i != none) {
            const dom: ValueId = @intCast(ex.i);
            _ = try self.pool.set_size(dom);
        }
    }
    if (try self.pool.try_fast_contains(s, x)) |yes| {
        return self.finish(self.pool.mk_bool(yes == in));
    }
    const base = try self.pool.mem_begin(s, x);
    switch (try self.pool.mem_step(base, null)) {
        .done => |yes| return self.finish(self.pool.mk_bool(yes == in)),
        .filter => |flt| {
            const t = self.top();
            t.op = .mem;
            t.a = @intCast(base);
            t.x = @intFromBool(!in);
            t.step = 1;
            return self.push_filter_pred(flt.handle, flt.val, flt.dom);
        },
    }
}

/// Starts the predicate of lazy filter `handle` on `val`, an element of its domain `dom`.
/// A tuple of another length in an enumerated domain fails the predicate without binding,
/// as the eager filter skips it (`filter_skip_arity`).
pub fn push_filter_pred(self: *ModelEnv, handle: u32, val: ValueId, dom: ValueId) Error!void {
    assert(handle < self.lazy_fns.items.len);
    assert(val != none);
    const lf = self.lazy_fns.items[handle];
    const sf = self.node(lf.node).set_filter;
    const skip_len = if (dom == none) 0 else self.filter_skip_arity(dom, sf.bound);
    if (self.is_tuple_of_other_len(val, skip_len)) {
        return self.vstack.append(self.gpa, self.pool.mk_bool(false));
    }
    const env = try self.bind_bound(lf.env, sf.bound, val);
    try self.push_eval(sf.pred, env, false);
}

pub fn push_mem_resumed(
    self: *ModelEnv,
    base: usize,
    handle: u32,
    val: ValueId,
    dom: ValueId,
) Error!void {
    assert(base <= self.pool.mem_stack.items.len);
    assert(handle < self.lazy_fns.items.len);
    assert(val != none);
    try self.push(.{
        .op = .mem,
        .step = 1,
        .vbase = @intCast(self.vstack.items.len),
        .abase = @intCast(self.aux.items.len),
        .a = @intCast(base),
        .x = 0,
    });
    try self.push_filter_pred(handle, val, dom);
}

pub fn step_mem(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.op == .mem);
    const ok: ?bool = if (f.step == 1) try self.want_bool(
        self.take(),
        "set filter predicate",
    ) else null;
    switch (try self.pool.mem_step(f.a, ok)) {
        .done => |yes| try self.finish(self.pool.mk_bool(yes != (f.x == 1))),
        .filter => |flt| {
            self.top().step = 1;
            try self.push_filter_pred(flt.handle, flt.val, flt.dom);
        },
    }
}

/// A \subseteq B: handles nested lazy `filter_set`s in B via `mem_step`.
pub fn ev_subseteq(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(args.len == 2);
    const p = &self.pool;
    if (f.step < 10) {
        if (!try self.collect_lazy_force(f, args, .deep)) return;
        const xs = self.args_slice(f);
        var a = xs[0];
        var b = xs[1];
        if (!p.is_set(a) or !p.is_set(b)) return self.finish(try stdlib.subseteq(p, a, b));
        while (p.tag(a) == .subset and p.tag(b) == .subset) {
            a = p.get(a).a;
            b = p.get(b).a;
        }
        if (!p.enumerable(a) or (p.tag(a) == .interval and p.tag(b) == .interval)) {
            return self.finish(try stdlib.subseteq(p, a, b));
        }
        const t = self.top();
        t.a = try p.elems(a);
        t.b = b;
        t.c = 0;
        t.step = 10;
    } else if (f.step == 11) {
        if (!p.bool_of(self.take())) return self.finish(p.mk_bool(false));
        const t = self.top();
        t.c += 1;
        t.step = 10;
    }
    if (try self.scan_set_membership(true, true, 11)) return;
    return self.finish(p.mk_bool(true));
}

pub fn bind_bound(self: *ModelEnv, env: u32, b: ast.Bound, v: ValueId) Error!u32 {
    assert(v != none);
    if (b.is_tuple) return self.bind_tuple(env, b.names, v);
    assert(b.names.len >= 1);
    return self.bind_val(env, self.str_ids(b.names)[0], v);
}

pub fn save_ctx(self: *ModelEnv) void {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.frames.items.len > 0);
    const t = self.top();
    t.a = self.cur;
    t.b = self.nxt;
    t.c = @intFromBool(self.init_mode);
}

pub fn restore_ctx(self: *ModelEnv, f: Frame) void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.c <= 1);
    self.cur = f.a;
    self.nxt = f.b;
    self.init_mode = f.c == 1;
    self.prime_depth -= 1;
}

pub fn enter_primed(self: *ModelEnv) Error!void {
    assert(self.cells.items.len >= self.cells_frozen);
    if (self.nxt == invalid) {
        return self.fail(
            "Attempted to evaluate a primed expression where no next state is ava" ++
                "ilable (the expression is not a state-level expression).",
            .{},
        );
    }
    self.save_ctx();
    self.cur = self.nxt;
    self.nxt = invalid;
    self.init_mode = false;
    self.prime_depth += 1;
    assert(self.cur != invalid);
}

pub fn ev_prime(self: *ModelEnv, f: Frame, arg: NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 1) {
        self.restore_ctx(f);
        return self.finish(self.take());
    }
    try self.enter_primed();
    self.top().step = 1;
    try self.push_eval(arg, f.env, f.lazy);
}

/// UNCHANGED e (or, with `negate`, its negation) as a child frame.
pub fn push_unch(self: *ModelEnv, n: NodeId, env: u32, negate: bool) Error!void {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    try self.push(.{
        .op = .unch,
        .node = n,
        .env = env,
        .vbase = @intCast(self.vstack.items.len),
        .abase = @intCast(self.aux.items.len),
        .x = @intFromBool(negate),
    });
}

/// e in this state, then e in the next state, then compare.
pub fn step_unch(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.op == .unch);
    switch (f.step) {
        0 => {
            if (self.nxt == invalid) return self.fail(
                "Attempted to evaluate UNCHANGED where no next state is available.",
                .{},
            );
            self.top().step = 1;
            try self.push_eval(f.node, f.env, false);
        },
        1 => {
            self.top().d = self.take();
            try self.enter_primed();
            self.top().step = 2;
            try self.push_eval(f.node, f.env, false);
        },
        else => {
            const v1 = self.take();
            self.restore_ctx(f);
            const same = try self.pool.value_eq(f.d, v1);
            try self.finish(self.pool.mk_bool(same != (f.x == 1)));
        },
    }
}

/// [A]_v and <<A>>_v as predicates on a pair of states.
pub fn ev_act(self: *ModelEnv, f: Frame, kind: ast.OpKind, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(args.len == 2);
    if (f.step == 0) {
        self.top().step = 1;
        return self.push_eval(args[0], f.env, false);
    }
    if (f.step == 1) {
        const a = try self.want_bool(self.take(), "action");
        if (kind == .box_act and a) return self.finish(self.pool.mk_bool(true));
        if (kind == .angle_act and !a) return self.finish(self.pool.mk_bool(false));
        self.top().step = 2;
        return self.push_unch(args[1], f.env, kind == .angle_act);
    }
    try self.finish(self.take());
}

pub fn ev_enabled(self: *ModelEnv, f: Frame, arg: NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    if (f.step == 1) return self.finish(self.take());
    if (!self.frozen) return self.fail(
        "Cannot evaluate ENABLED during specification setup.",
        .{},
    );
    self.top().step = 1;
    try self.start_driver(.enabled, arg, f.env, invalid);
    assert(self.top().op == .driver);
}

pub fn bump_epoch(self: *ModelEnv) void {
    assert(self.cells.items.len >= self.cells_frozen);
    self.epoch +%= 1;
    if (self.epoch == 0) self.epoch = 1;
    assert(self.epoch != 0);
}

pub fn alloc_cdot_buf(self: *ModelEnv) Error!u32 {
    assert(self.cdot_bufs.items.len < invalid);
    const idx: u32 = @intCast(self.cdot_bufs.items.len);
    try self.cdot_bufs.append(self.gpa, .empty);
    assert(self.cdot_bufs.items.len == idx + 1);
    return idx;
}

pub fn truncate_cdot_bufs(self: *ModelEnv, to: u32) void {
    assert(to <= self.cdot_bufs.items.len);
    while (self.cdot_bufs.items.len > to) {
        var cb = self.cdot_bufs.pop().?;
        cb.deinit(self.gpa);
    }
    assert(self.cdot_bufs.items.len == to);
}

/// Evaluates `(A \cdot B)(s, t)` as a boolean: TRUE iff some complete state `u` satisfies
/// `A(s, u)` and `B(u, t)`.
pub fn ev_cdot(self: *ModelEnv, f: Frame, lhs: NodeId, rhs: NodeId) Error!void {
    assert(lhs != invalid);
    assert(rhs != invalid);
    assert(f.vbase <= self.vstack.items.len);
    const buf_idx = try self.alloc_cdot_buf();
    self.top().* = .{
        .op = .cdot_eval,
        .node = rhs,
        .env = f.env,
        .step = 0,
        .vbase = f.vbase,
        .abase = f.abase,
        .a = buf_idx,
        .c = self.cur,
    };
    try self.start_cdot_lhs(lhs, f.env, buf_idx);
}

pub fn step_cdot_eval(self: *ModelEnv, f: Frame) Error!void {
    assert(f.op == .cdot_eval);
    assert(f.a < self.cdot_bufs.items.len);
    const n = self.var_count();
    const step_w = @max(n, 1);
    if (f.step == 0) {
        _ = self.take();
        const count: u32 = @intCast(self.cdot_bufs.items[f.a].items.len / step_w);
        if (count == 0) {
            self.truncate_cdot_bufs(f.a);
            return self.finish(self.pool.mk_bool(false));
        }
        const u_slot: u32 = @intCast(self.state_mem.items.len);
        try self.state_mem.resize(self.gpa, u_slot + n);
        const t = self.top();
        t.step = 1;
        t.b = 0;
        t.d = u_slot;
        t.x = count;
    } else {
        const ok = try self.want_bool(self.take(), "\\cdot");
        if (ok or f.b >= f.x) {
            self.cur = f.c;
            self.bump_epoch();
            value.truncate_list(&self.state_mem, f.d);
            self.truncate_cdot_bufs(f.a);
            return self.finish(self.pool.mk_bool(ok));
        }
    }
    const t = self.top();
    if (n > 0) {
        const src = self.cdot_bufs.items[t.a].items[@as(usize, t.b) * n ..][0..n];
        @memcpy(self.state_mem.items[t.d .. t.d + n], src);
    }
    self.cur = t.d;
    self.bump_epoch();
    t.b += 1;
    try self.push_eval(f.node, f.env, false);
}

pub fn ev_domain(self: *ModelEnv, f: Frame, arg: NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 0) {
        self.top().step = 1;
        return self.push_eval(arg, f.env, f.lazy);
    }
    if (f.step == 2) return self.finish(self.take());
    const v = self.take();
    if (self.pool.tag(v) != .lazy_fcn) return self.finish(try self.pool.domain(v));
    self.top().step = 2;
    try self.push_op(.force, true, v, 1);
}
