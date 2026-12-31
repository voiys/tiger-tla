//! EXCEPT with `@`, function definitions and lazy function entry.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const m_resolve_bind = @import("eval_resolve_bind.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const at_name: StrId = et.at_name;
const binder_width: u32 = et.binder_width;
const LazyFn = et.LazyFn;
const Frame = et.Frame;
const ModelEnv = ev_core.ModelEnv;
const is_enabled_state = m_resolve_bind.is_enabled_state;

/// [x \in S |-> e]: explicit when every domain set is enumerable, the function is not
/// recursive, and the caller does not request lazy evaluation (TLC's `EvalControl.KeepLazy`).
pub fn ev_fcn_def(
    self: *ModelEnv,
    f: Frame,
    bounds: RangeSlice,
    body: NodeId,
    rec_name: StrId,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    if (f.step == 0) {
        if (rec_name != invalid or f.lazy) return self.ev_lazy_fcn_def(f, bounds);
        const count = try self.eval_bound_sets(f, bounds, true) orelse return;
        if (self.top().x == 1) {
            const dom: ValueId = if (self.top().d != 0) self.top().d else none;
            return self.finish(
                try self.pool.mk_lazy_fcn_dom(
                    try self.lazy_handle(f.node, f.env),
                    dom,
                    &.{},
                    &.{},
                ),
            );
        }
        if (!self.binders_start(f.abase, count)) return self.finish(self.pool.empty_tuple);
        const t = self.top();
        t.step = 1;
        t.d = count;
        return self.push_eval(body, try self.binders_env(f.abase, count, f.env), false);
    }
    try self.aux.append(self.gpa, try self.binders_key(f.abase, f.d));
    if (self.binders_next(f.abase, f.d, false)) {
        return self.push_eval(body, try self.binders_env(f.abase, f.d, f.env), false);
    }
    const keys = self.aux.items[f.abase + f.d * binder_width ..];
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(self.gpa);
    try dom.appendSlice(self.gpa, keys);
    const vals = try self.copy_vals(self.args_slice(f));
    assert(dom.items.len == vals.len);
    try self.finish(try self.pool.mk_fcn_pairs(dom.items, vals));
}

/// The domain point of the current binding: the value itself for one binder, else a tuple.
pub fn binders_key(self: *ModelEnv, base: u32, count: u32) Error!ValueId {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(count > 0);
    if (count == 1) return self.binder_value(base, 0);
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(self.gpa);
    var k: u32 = 0;
    while (k < count) : (k += 1) try xs.append(self.gpa, self.binder_value(base, k));
    return self.pool.mk_tuple(xs.items);
}

// ---------------------------------------------------------------- EXCEPT

/// [f EXCEPT !p1 = e1, !p2 = e2]. Frame fields: a = the function so far, b = update index,
/// c = path keys evaluated, d = phase (0 keys, 1 waiting for a lazy old value, 2 waiting for
/// the new value). Path keys live on the value stack, the functions along the path in aux as
/// (function, position) pairs.
pub fn ev_except(self: *ModelEnv, f0: Frame, base: NodeId, updates_r: RangeSlice) Error!void {
    assert(f0.vbase <= self.vstack.items.len);
    const ups = AstStore.get_slice(ast.ExceptUpdate, &self.store.except_updates, updates_r);
    if (f0.step == 0) {
        self.top().step = 1;
        return self.push_eval(base, f0.env, true);
    }
    if (f0.step == 1) {
        const t = self.top();
        t.a = self.take();
        t.b = 0;
        t.c = 0;
        t.d = 0;
        t.step = 2;
    }
    const f = self.top().*;
    if (f.d == 2) return self.except_rebuild(f, self.take());
    if (f.d == 1) {
        const v = self.take();
        if (self.except_miss) {
            self.except_miss = false;
            return self.except_skip(f);
        }
        const path = AstStore.get_slice(
            ast.ExceptPathElem,
            &self.store.except_paths,
            ups[f.b].path,
        );
        const done_k: u32 = @intCast((self.aux.items.len - f.abase) / 2);
        self.top().d = 0;
        return self.except_descend(self.top().*, @intCast(path.len), ups[f.b], done_k, v);
    }
    if (f.b == ups.len) return self.finish(f.a);
    const path = AstStore.get_slice(
        ast.ExceptPathElem,
        &self.store.except_paths,
        ups[f.b].path,
    );
    assert(path.len > 0);
    if (f.c > 0) {
        const fkey: u64 = (@as(u64, f.b) << 32) | f.c;
        const prev = self.vstack.items[f.vbase + f.c - 1];
        if (f.x != fkey and self.pool.has_lazy(prev)) {
            self.top().x = fkey;
            _ = self.take();
            return self.push_op(.force, false, prev, 0);
        }
    }
    if (f.c < path.len) {
        const elem = path[f.c];
        self.top().c = f.c + 1;
        if (elem.is_field) return self.vstack.append(
            self.gpa,
            try self.pool.mk_str(elem.field_name),
        );
        return self.push_eval(elem.key_node, f.env, f.lazy);
    }
    try self.except_descend(f, @intCast(path.len), ups[f.b], 0, f.a);
}

/// Walks the path down to the point being replaced and asks for the new value.
pub fn except_descend(
    self: *ModelEnv,
    f: Frame,
    m: u32,
    up: ast.ExceptUpdate,
    start_k: u32,
    start_v: ValueId,
) Error!void {
    assert(m > 0);
    assert(self.vstack.items.len == f.vbase + m);
    var v = start_v;
    var k: u32 = start_k;
    while (k < m) : (k += 1) {
        const key = self.vstack.items[f.vbase + k];
        if (self.pool.tag(v) == .lazy_fcn) {
            try self.aux.appendSlice(self.gpa, &.{ v, invalid });
            self.top().d = 1;
            try self.push_apply_lazy(v, key, true);
            self.top().d = 2;
            return;
        }
        if (!self.pool.is_fcn_like(v)) return self.pool.fail_value(
            "Attempted to apply EXCEPT to the non-function value\n",
            v,
            "",
        );
        const pos = try self.pool.fcn_find(v, key) orelse return self.except_skip(f);
        try self.aux.appendSlice(self.gpa, &.{ v, pos });
        v = self.pool.fcn_val_at(v, pos);
    }
    try self.except_value(f, up, v);
}

/// A key outside the domain leaves the function unchanged (the new value is not evaluated).
pub fn except_skip(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.op == .eval);
    value.truncate_list(&self.vstack, f.vbase);
    value.truncate_list(&self.aux, f.abase);
    const t = self.top();
    t.b = f.b + 1;
    t.c = 0;
    t.d = 0;
}

pub fn except_value(self: *ModelEnv, f: Frame, up: ast.ExceptUpdate, old: ValueId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(old != none);
    const env = try self.bind_val(f.env, at_name, old);
    self.top().d = 2;
    try self.push_eval(up.value, env, f.lazy);
}

pub fn except_rebuild(self: *ModelEnv, f: Frame, new_v: ValueId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    const pairs = self.aux.items[f.abase..];
    assert(pairs.len % 2 == 0);
    var v = new_v;
    var k: usize = pairs.len / 2;
    while (k > 0) {
        k -= 1;
        const g = pairs[2 * k];
        const pos = pairs[2 * k + 1];
        if (pos == invalid) {
            v = try self.lazy_override(g, self.vstack.items[f.vbase + k], v);
        } else v = try self.pool.fcn_replace(g, pos, v);
    }
    value.truncate_list(&self.vstack, f.vbase);
    value.truncate_list(&self.aux, f.abase);
    const t = self.top();
    t.a = v;
    t.b = f.b + 1;
    t.c = 0;
    t.d = 0;
}

pub fn lazy_override(self: *ModelEnv, lf: ValueId, key: ValueId, v: ValueId) Error!ValueId {
    const e = self.pool.get(lf);
    assert(e.tag == .lazy_fcn);
    if (e.n < 16) {
        var kbuf: [16]ValueId = undefined;
        var vbuf: [16]ValueId = undefined;
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            kbuf[k] = self.pool.kid(lf, k);
            vbuf[k] = self.pool.kid(lf, e.n + k);
        }
        kbuf[e.n] = key;
        vbuf[e.n] = v;
        const n = e.n + 1;
        assert(n <= kbuf.len);
        return self.pool.mk_lazy_fcn_dom(e.b, @intCast(e.i), kbuf[0..n], vbuf[0..n]);
    }
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(self.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(self.gpa);
    var k: u32 = 0;
    while (k < e.n) : (k += 1) {
        try keys.append(self.gpa, self.pool.kid(lf, k));
        try vals.append(self.gpa, self.pool.kid(lf, e.n + k));
    }
    try keys.append(self.gpa, key);
    try vals.append(self.gpa, v);
    assert(keys.items.len == e.n + 1);
    return self.pool.mk_lazy_fcn_dom(e.b, @intCast(e.i), keys.items, vals.items);
}

// ---------------------------------------------------------------- lazy functions

const LazyParts = struct {
    lfn: LazyFn,
    bounds: RangeSlice,
    body: NodeId,
    rec: StrId,
};

pub fn lazy_parts(self: *const ModelEnv, lf: ValueId) LazyParts {
    assert(lf != none);
    const h = self.pool.get(lf).b;
    assert(h < self.lazy_fns.items.len);
    const lfn = self.lazy_fns.items[h];
    const fd = self.node(lfn.node).fcn_def;
    return .{ .lfn = lfn, .bounds = fd.bounds, .body = fd.body, .rec = fd.rec_name };
}

/// Evaluates the domain sets of a lazy function one per step (on the value stack after the
/// frame's own entries); true once all are there.
pub fn lazy_sets(
    self: *ModelEnv,
    f: Frame,
    lfn: LazyFn,
    bounds: RangeSlice,
    first: u32,
) Error!bool {
    assert(f.vbase <= self.vstack.items.len);
    const have: u32 = @as(u32, @intCast(self.vstack.items.len)) - f.vbase - first;
    assert(have <= bounds.len);
    if (have == bounds.len) return true;
    const b = self.bound_at(bounds.start + have);
    if (b.set_node == invalid) return self.fail(
        "TLC cannot handle a function over an unbounded domain.",
        .{},
    );
    var env = lfn.env;
    const rec = self.node(lfn.node).fcn_def.rec_name;
    if (rec != invalid) env = try self.bind_val(env, rec, f.a);
    try self.push_eval(b.set_node, env, true);
    return false;
}

/// The sets each argument position ranges over (one per bound variable or tuple pattern).
pub fn lazy_positions(
    self: *ModelEnv,
    bounds: RangeSlice,
    sets: []const ValueId,
    out: *std.ArrayList(ValueId),
) Error!void {
    assert(sets.len == bounds.len);
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds), 0..) |b, k| {
        if (b.is_tuple) {
            try out.append(self.gpa, sets[k]);
            continue;
        }
        var j: u32 = 0;
        while (j < b.names.len) : (j += 1) try out.append(self.gpa, sets[k]);
    }
    assert(out.items.len >= sets.len);
}

/// Forces a lazy function (`b` = 1: only its DOMAIN is wanted). Stays lazy when the domain
/// cannot be enumerated.
pub fn mk_int_lit(self: *ModelEnv, x: i64) Error!ValueId {
    assert(self.pool.consistent());
    if (x < value.tlc_int_min or x > value.tlc_int_max) {
        return self.pool.fail("TLC can't handle a number this big.", .{});
    }
    assert(x >= value.tlc_int_min);
    assert(x <= value.tlc_int_max);
    return self.pool.mk_int(x);
}

pub fn is_domain_apply(self: *const ModelEnv, v: ValueId) bool {
    assert(v != none);
    if (self.pool.tag(v) != .lazy_fcn or self.frames.items.len < 2) return false;
    const cur = self.frames.items[self.frames.items.len - 1];
    if (cur.op != .eval) return false;
    const cn = self.node(cur.node);
    const cur_ok = cn == .field_access or cn == .fcn_apply or
        ((cn == .ident or cn == .apply) and (cur.step == 100 or cur.step == 101));
    if (!cur_ok) return false;
    var idx = self.frames.items.len - 1;
    while (idx > 0) {
        idx -= 1;
        const par = self.frames.items[idx];
        if (par.op != .eval) return false;
        const pn = self.node(par.node);
        if (pn == .op and pn.op.kind == .domain) return true;
        if ((pn == .ident or pn == .apply) and (par.step == 100 or par.step == 101)) continue;
        if ((pn == .let_in or pn == .label or pn == .subexpr) and par.step == 1) continue;
        return false;
    }
    return false;
}

pub fn step_force_compound(self: *ModelEnv, f: Frame) Error!void {
    const e = self.pool.get(f.a);
    assert(e.tag == .tuple or e.tag == .record or e.tag == .fcn or e.tag == .set_enum);
    assert(f.vbase <= self.vstack.items.len);
    const base: u32 = if (e.tag == .record or e.tag == .fcn) e.n else 0;
    const t = self.top();
    while (t.d < e.n) {
        const child = self.pool.kid(f.a, base + t.d);
        t.d += 1;
        if (self.pool.has_lazy(child)) {
            return self.push_op(.force, false, child, 0);
        }
        try self.vstack.append(self.gpa, child);
    }
    const vals = try self.copy_vals(self.args_slice(f));
    assert(vals.len == e.n);
    if (e.tag == .tuple) return self.finish(try self.pool.mk_tuple(vals));
    if (e.tag == .set_enum) return self.finish(try self.pool.mk_set_raw(vals));
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(self.gpa);
    for (0..e.n) |k| try keys.append(self.gpa, self.pool.kid(f.a, @intCast(k)));
    if (e.tag == .fcn) {
        return self.finish(try self.pool.mk_fcn_sorted(.scratch, keys.items, vals));
    }
    return self.finish(try self.pool.mk_record_sorted(.scratch, keys.items, vals));
}

pub fn step_force_filter(self: *ModelEnv, f: Frame) Error!void {
    assert(f.op == .force);
    assert(self.pool.tag(f.a) == .filter_set);
    if (!self.pool.is_enumerable_filter_set(f.a)) return self.finish(f.a);
    const e = self.pool.get(f.a);
    const lf = self.lazy_fns.items[e.b];
    if (f.step == 0) {
        if (self.pool.tag(e.a) == .filter_set) {
            self.top().step = 1;
            return self.push_op(.force, false, e.a, 0);
        }
        try self.vstack.append(self.gpa, e.a);
    }
    const base_s = self.take();
    const t = self.top();
    t.* = .{
        .op = .eval,
        .node = lf.node,
        .env = lf.env,
        .lazy = false,
        .step = 1,
        .vbase = f.vbase,
        .abase = f.abase,
    };
    try self.vstack.append(self.gpa, base_s);
}

pub fn step_force(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    const tag = self.pool.tag(f.a);
    if (tag == .filter_set) return self.step_force_filter(f);
    if (tag != .lazy_fcn) return self.step_force_compound(f);
    const parts = self.lazy_parts(f.a);
    if (f.step == 0) {
        if (!try self.lazy_sets(f, parts.lfn, parts.bounds, 0)) return;
        var pos: std.ArrayList(ValueId) = .empty;
        defer pos.deinit(self.gpa);
        try self.lazy_positions(parts.bounds, self.args_slice(f), &pos);
        const dom = if (pos.items.len == 1) pos.items[0] else try self.pool.mk_cross(pos.items);
        if (f.b == 1) return self.finish(dom);
        if (self.pool.tag(dom) == .set_enum and self.pool.has_lazy(dom)) {
            self.vstack.shrinkRetainingCapacity(f.vbase);
            self.top().step = 2;
            return self.push_op(.force, false, dom, 0);
        }
        if (!self.pool.enumerable(dom)) return self.finish(f.a);
        self.vstack.shrinkRetainingCapacity(f.vbase);
        const t = self.top();
        t.c = try self.pool.elems(dom);
        t.d = 0;
        t.step = 1;
    } else if (f.step == 2) {
        const dom = self.take();
        if (!self.pool.enumerable(dom)) return self.finish(f.a);
        const t = self.top();
        t.c = try self.pool.elems(dom);
        t.d = 0;
        t.step = 1;
    }
    const t = self.top();
    const n = self.pool.elem_count(t.c);
    if (t.d < n) {
        const x = self.pool.elem_at(t.c, t.d);
        t.d += 1;
        return self.push_apply_lazy(f.a, x, false);
    }
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(self.gpa);
    var k: u32 = 0;
    while (k < n) : (k += 1) try dom.append(self.gpa, self.pool.elem_at(t.c, k));
    const vals = try self.copy_vals(self.args_slice(f));
    assert(vals.len == n);
    try self.finish(try self.pool.mk_fcn_sorted(.scratch, dom.items, vals));
}

/// f[arg] for a lazy function: overrides, the memo of recursive functions, then the body.
/// When `f.d == 1`, skips memo lookup and returns the bound body environment on `vstack`
/// without evaluating the body (used by action/init drivers for `f[arg]` goals).
/// When `f.d == 2` (EXCEPT descent), out-of-domain sets `except_miss = true` instead of fail.
pub fn step_apply_lazy(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    const parts = self.lazy_parts(f.a);
    if (f.step == 5) return self.lazy_not_in_domain_fmt(self.take(), f.b);
    if (f.step == 6) {
        self.cur = @truncate(f.x);
        self.nxt = @truncate(f.x >> 32);
        self.init_mode = (f.y & 1) != 0;
        self.prime_depth = @truncate(f.y >> 32);
        self.ctx.prime_depth = self.prime_depth;
        if (f.d != invalid) value.truncate_list(&self.state_mem, f.d);
        return self.finish(self.take());
    }
    if (f.step == 2) {
        const v = self.take();
        const tag = self.pool.tag(v);
        const pure = self.reads_cur == f.y and self.reads_nxt == f.x and
            tag != .lazy_fcn and tag != .filter_set;
        if (parts.rec != invalid and pure) try self.memo_put(f, v);
        return self.finish(v);
    }
    if (f.step == 0) {
        if (f.d != 1) {
            if (try self.lazy_lookup(f.a, f.b)) |v| return self.finish(v);
        }
        self.top().step = 1;
    }
    if (f.step <= 1) {
        if (!try self.lazy_sets(f, parts.lfn, parts.bounds, 0)) return;
        switch (try self.lazy_prepare_dom(parts.bounds, self.args_slice(f), f.b, f.d == 2)) {
            .ok => {},
            .miss => {
                self.except_miss = true;
                return self.finish(self.pool.mk_bool(false));
            },
            .oob => return self.begin_lazy_not_in_domain(f, parts.rec != invalid),
            .wait => unreachable,
        }
        self.vstack.shrinkRetainingCapacity(f.vbase);
        const t = self.top();
        t.c = 0;
        t.step = 3;
    } else if (f.step == 4) {
        if (!self.pool.bool_of(self.take())) {
            if (f.d == 2) {
                self.except_miss = true;
                return self.finish(self.pool.mk_bool(false));
            }
            return self.begin_lazy_not_in_domain(f, parts.rec != invalid);
        }
        const t = self.top();
        t.c += 1;
        t.step = 3;
    } else if (f.step == 7) {
        const t = self.top();
        self.aux.items[f.abase + t.c] = self.take();
        t.step = 8;
    }
    const dom_ok = try self.lazy_check_dom(f.abase, f.b, f.d == 2);
    if (dom_ok == .wait) return;
    if (dom_ok == .miss) {
        self.except_miss = true;
        return self.finish(self.pool.mk_bool(false));
    }
    if (dom_ok == .oob) return self.begin_lazy_not_in_domain(f, parts.rec != invalid);
    return self.lazy_apply_enter(f, parts);
}

pub fn lazy_apply_enter(
    self: *ModelEnv,
    f: Frame,
    parts: LazyParts,
) Error!void {
    assert(f.abase < self.aux.items.len);
    assert(f.op == .apply_lazy);
    var env = parts.lfn.env;
    if (parts.rec != invalid) {
        const e = self.pool.get(f.a);
        const rec_fn = if (e.n == 0)
            f.a
        else
            try self.pool.mk_lazy_fcn_dom(e.b, @intCast(e.i), &.{}, &.{});
        env = try self.bind_val(env, parts.rec, rec_fn);
    }
    env = try self.lazy_bind(env, parts.bounds, @intCast(self.aux.items.len - f.abase), f.b);
    self.aux.shrinkRetainingCapacity(f.abase);
    if (f.d == 1) {
        const cur_f = self.top();
        self.vstack.shrinkRetainingCapacity(cur_f.vbase);
        _ = self.frames.pop();
        try self.vstack.append(self.gpa, env);
        return;
    }
    if (parts.lfn.cur != invalid) {
        const t = self.top();
        t.step = 6;
        t.d = invalid;
        t.x = @as(u64, self.cur) | (@as(u64, self.nxt) << 32);
        t.y = @as(u64, @intFromBool(self.init_mode)) | (@as(u64, self.prime_depth) << 32);
        self.cur = parts.lfn.cur;
        self.nxt = invalid;
        self.init_mode = false;
        self.prime_depth += 1;
        self.ctx.prime_depth = self.prime_depth;
    } else if (parts.lfn.snap_off != invalid) {
        const old_len: u32 = @intCast(self.state_mem.items.len);
        const nv: usize = parts.lfn.snap_len;
        try self.state_mem.ensureUnusedCapacity(self.gpa, nv);
        const snap = self.lazy_state_vals.items[parts.lfn.snap_off..][0..nv];
        const live_cur = self.cur != invalid and !is_enabled_state(self.cur);
        for (0..nv) |vi| {
            const sv = if (snap[vi] != none)
                snap[vi]
            else if (live_cur)
                self.state_mem.items[self.cur + vi]
            else
                none;
            self.state_mem.appendAssumeCapacity(sv);
        }
        const t = self.top();
        t.step = 6;
        t.d = old_len;
        t.x = @as(u64, self.cur) | (@as(u64, self.nxt) << 32);
        t.y = @as(u64, @intFromBool(self.init_mode)) | (@as(u64, self.prime_depth) << 32);
        self.cur = old_len;
        self.nxt = invalid;
        self.init_mode = false;
        self.prime_depth = 0;
        self.ctx.prime_depth = 0;
    } else {
        const t = self.top();
        t.step = 2;
        t.x = self.reads_nxt;
        t.y = self.reads_cur;
    }
    try self.push_eval(parts.body, env, f.lazy);
}
