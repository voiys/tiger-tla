//! Binders: quantifiers, CHOOSE, set maps / filters and lazy function defs.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const m_fcns = @import("eval_fcns.zig");
const m_resolve_bind = @import("eval_resolve_bind.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const NodeId = ast.NodeId;
const RangeSlice = ast.RangeSlice;
const invalid = intern.invalid_id;
const none = value.none;
const Frame = et.Frame;
const ModelEnv = ev_core.ModelEnv;
const is_enabled_state = m_resolve_bind.is_enabled_state;
const PrunePlan = m_fcns.PrunePlan;

pub fn ev_quant(
    self: *ModelEnv,
    f: Frame,
    forall: bool,
    bounds: RangeSlice,
    body: NodeId,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (bounds.len == 1) {
        const b = self.bound_at(bounds.start);
        if (b.is_tuple or b.names.len == 1) {
            return self.ev_quant_single(f, forall, b, body);
        }
    }
    if (f.step == 0) {
        const count = try self.eval_bound_sets(f, bounds, false) orelse return;
        if (!self.binders_start(f.abase, count)) return self.finish(self.pool.mk_bool(forall));
        const t = self.top();
        t.step = 1;
        t.d = count;
        if (self.can_rewind_eval()) {
            try self.push_eval_mark(@intCast(self.frames.items.len - 1));
            t.c = 1;
        }
        return self.push_eval(body, try self.binders_env(f.abase, count, f.env), f.lazy);
    }
    const b = try self.want_bool(self.take(), if (forall) "\\A" else "\\E");
    if (f.c == 1) self.maybe_rewind_quant_mark();
    if (b != forall) {
        if (f.c == 1) self.pop_eval_mark();
        return self.finish(self.pool.mk_bool(b));
    }
    if (!self.binders_next(f.abase, f.d, true)) {
        if (f.c == 1) self.pop_eval_mark();
        return self.finish(self.pool.mk_bool(forall));
    }
    try self.push_eval(body, try self.binders_env(f.abase, f.d, f.env), f.lazy);
}

pub inline fn eval_bound_set_step0(
    self: *ModelEnv,
    f: Frame,
    set_node: NodeId,
    comptime msg: []const u8,
) Error!void {
    assert(f.step == 0);
    assert(f.vbase <= self.vstack.items.len);
    if (set_node == invalid) return self.fail(msg, .{});
    self.top().step = 1;
    return self.push_eval(set_node, f.env, f.lazy);
}

pub inline fn init_quant_or_choose_stream(
    self: *ModelEnv,
    f: Frame,
    bound: ast.Bound,
    body: NodeId,
    allow_prune: bool,
    comptime non_set_msg: []const u8,
) Error!bool {
    assert(self.frames.items.len > 0);
    assert(body != invalid);
    const s = self.take();
    if (f.step == 1 and self.pool.is_raw_set(s) and self.pool.has_lazy(s)) {
        self.top().step = 10;
        try self.push_op(.force, false, s, 0);
        return true;
    }
    if (!self.pool.is_set(s)) return self.pool.fail_value(non_set_msg, s, "");
    const t = self.top();
    if (self.pool.should_stream(s)) {
        const plan = if (allow_prune)
            try self.extract_prefix_prune(s, bound, body, f.env)
        else
            PrunePlan{};
        var cur = try value.ProductCursor.init(
            &self.pool,
            s,
            plan.range_override,
            plan.prune,
        );
        errdefer cur.deinit(self.gpa);
        t.a = try self.push_cursor(cur);
        t.x = 1;
    } else {
        t.a = try self.pool.elems(s);
        t.b = 0;
        t.x = 0;
    }
    t.step = 2;
    return false;
}

pub fn ev_quant_single(
    self: *ModelEnv,
    f: Frame,
    forall: bool,
    bound: ast.Bound,
    body: NodeId,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 0) {
        return self.eval_bound_set_step0(
            f,
            bound.set_node,
            "TLC cannot handle unbounded quantification.",
        );
    }
    if (f.step == 1 or f.step == 10) {
        if (try self.init_quant_or_choose_stream(
            f,
            bound,
            body,
            !forall,
            "Attempted to quantify over the non-set value ",
        )) return;
        if (forall and !f.lazy and !self.has_cur_state and
            (self.node(body) == .apply or self.node(body) == .quant or
                self.node(body) == .let_in))
        {
            const opened = self.top().*;
            if (try @import("eval_attain.zig").solve(self, opened, bound, body)) |ok| {
                if (opened.x == 1) self.pop_cursor(opened.a);
                return self.finish(self.pool.mk_bool(ok));
            }
        }
        if (self.can_rewind_eval()) {
            try self.push_eval_mark(@intCast(self.frames.items.len - 1));
            self.top().c = 1;
        }
    } else {
        const bv = try self.want_bool(self.take(), if (forall) "\\A" else "\\E");
        if (f.c == 1) self.maybe_rewind_quant_mark();
        if (bv != forall) {
            if (f.c == 1) self.pop_eval_mark();
            if (f.x == 1) self.pop_cursor(f.a);
            return self.finish(self.pool.mk_bool(bv));
        }
    }
    const t = self.top();
    const next_v: ValueId = if (t.x == 1)
        (try self.cursors.items[t.a].next(&self.pool)) orelse {
            if (t.c == 1) self.pop_eval_mark();
            self.pop_cursor(t.a);
            return self.finish(self.pool.mk_bool(forall));
        }
    else blk: {
        if (t.b >= self.pool.elem_count(t.a)) {
            if (t.c == 1) self.pop_eval_mark();
            return self.finish(self.pool.mk_bool(forall));
        }
        const v = self.pool.elem_at(t.a, t.b);
        t.b += 1;
        break :blk v;
    };
    try self.push_eval(body, try self.bind_bound(f.env, bound, next_v), f.lazy);
}

pub fn ev_choose(self: *ModelEnv, f: Frame, bound: ast.Bound, body: NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 0) {
        return self.eval_bound_set_step0(
            f,
            bound.set_node,
            "TLC attempted to evaluate an unbounded CHOOSE.\nMake sure that the e" ++
                "xpression is of form CHOOSE x \\in S: P(x).",
        );
    }
    if (f.step == 1 or f.step == 10) {
        if (try self.init_quant_or_choose_stream(
            f,
            bound,
            body,
            true,
            "Attempted to CHOOSE from the non-set value ",
        )) return;
        if (self.can_rewind_eval()) {
            try self.push_eval_mark(@intCast(self.frames.items.len - 1));
            self.top().c = 1;
        }
    } else {
        if (try self.want_bool(self.take(), "CHOOSE predicate")) {
            if (f.c == 1) self.pop_eval_mark();
            if (f.x == 1) {
                const chosen = f.b;
                self.pop_cursor(f.a);
                return self.finish(chosen);
            }
            return self.finish(self.pool.elem_at(f.a, f.b - 1));
        }
        if (f.c == 1) self.maybe_rewind_quant_mark();
    }
    const t = self.top();
    const x: ValueId = if (t.x == 1)
        (try self.cursors.items[t.a].next(&self.pool)) orelse {
            if (t.c == 1) self.pop_eval_mark();
            self.pop_cursor(t.a);
            return self.choose_empty_fail(f.node);
        }
    else blk: {
        if (t.b >= self.pool.elem_count(t.a)) {
            if (t.c == 1) self.pop_eval_mark();
            return self.choose_empty_fail(f.node);
        }
        const v = self.pool.elem_at(t.a, t.b);
        t.b += 1;
        break :blk v;
    };
    if (t.x == 1) t.b = x;
    try self.push_eval(body, try self.bind_bound(f.env, bound, x), f.lazy);
}

pub fn choose_empty_fail(self: *ModelEnv, node_id: NodeId) Error {
    assert(node_id < self.store.locs.items.len);
    assert(self.frames.items.len > 0);
    const loc = self.store.locs.items[node_id];
    if (loc.line_start > 0 and loc.module_name != invalid) {
        return self.fail(
            "Attempted to compute the value of an expression of form\nCHOOSE x \\" ++
                "in S: P, but no element of S satisfied P.\nline {d}, col {d} to line " ++
                "{d}, col {d} of module {s}",
            .{
                loc.line_start,                    loc.col_start, loc.line_end, loc.col_end,
                self.strings.get(loc.module_name),
            },
        );
    }
    return self.fail(
        "Attempted to compute the value of an expression of form\nCHOOSE x \\" ++
            "in S: P, but no element of S satisfied P.",
        .{},
    );
}

pub fn can_stream_union(self: *const ModelEnv, s: ValueId) bool {
    assert(s != none);
    assert(self.pool.consistent());
    const e = self.pool.get(s);
    if (e.tag != .union_set or e.n == 0 or !self.pool.enumerable(s)) return false;
    if (self.pool.tag(s) == .union_set and self.pool.get(s).i != -1) return false;
    var k: u32 = 0;
    while (k < e.n) : (k += 1) {
        if (!self.pool.should_stream(self.pool.kid(s, k))) return false;
    }
    return true;
}

pub fn set_filter_open_part(
    self: *ModelEnv,
    part: ValueId,
    bound: ast.Bound,
    pred: NodeId,
    env: u32,
) Error!u32 {
    assert(part != none);
    assert(pred != invalid);
    const plan = try self.extract_prefix_prune(part, bound, pred, env);
    var cur = try value.ProductCursor.init(
        &self.pool,
        part,
        plan.range_override,
        plan.prune,
    );
    errdefer cur.deinit(self.gpa);
    if (cur.kind == .fcn_set and plan.range_override == none and self.top().x == 0)
        try @import("eval_key_filter.zig").select(self, &cur, part, bound, pred, env);
    return self.push_cursor(cur);
}

pub fn set_filter_next(self: *ModelEnv, bound: ast.Bound, pred: NodeId, env: u32) Error!?ValueId {
    assert(self.frames.items.len > 0);
    const t = self.top();
    assert(t.x <= 2);
    if (t.x == 0) {
        const n = self.pool.elem_count(t.a);
        while (t.b < n) {
            const v = self.pool.elem_at(t.a, t.b);
            t.b += 1;
            if (!self.is_tuple_of_other_len(v, t.d)) return v;
        }
        return null;
    }
    if (t.x == 1) {
        if (try self.cursors.items[t.a].next(&self.pool)) |v| {
            t.b = v;
            return v;
        }
        self.pop_cursor(t.a);
        return null;
    }
    const n_parts = self.pool.get(t.d).n;
    var guard: u32 = 0;
    while (guard <= n_parts) : (guard += 1) {
        if (try self.cursors.items[t.a].next(&self.pool)) |v| {
            t.b = v;
            return v;
        }
        self.pop_cursor(t.a);
        if (t.c >= n_parts) return null;
        const part = self.pool.kid(t.d, t.c);
        t.c += 1;
        t.a = try self.set_filter_open_part(part, bound, pred, env);
    }
    unreachable;
}

pub fn ev_set_filter(self: *ModelEnv, f: Frame, bound: ast.Bound, pred: NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 0) {
        return self.eval_bound_set_step0(
            f,
            bound.set_node,
            "TLC cannot handle unbounded set comprehension.",
        );
    }
    if (f.step == 1 or f.step == 10) {
        if (try self.ev_set_filter_init(f, bound, pred)) return;
    } else {
        const keep = try self.want_bool(self.take(), "set filter predicate");
        if (keep) {
            const kept_v = if (f.x != 0) f.b else self.pool.elem_at(f.a, f.b - 1);
            try self.aux.append(self.gpa, kept_v);
        }
        if (f.y == 1) self.set_filter_rewind(keep);
    }
    const x = (try self.set_filter_next(bound, pred, f.env)) orelse {
        if (self.top().y == 1) self.pop_eval_mark();
        const kept = try self.copy_vals(self.aux.items[f.abase..]);
        const result = try self.pool.mk_set_filtered(kept);
        if (self.record_filters and self.top().x == 0) {
            try @import("eval_filter_cache.zig").record(self, self.top().*, bound, pred);
        }
        return self.finish(result);
    };
    if (self.top().y == 1) self.set_filter_note_keep(self.top().x == 1);
    const env = try self.bind_bound(f.env, bound, x);
    const t = self.top();
    if (t.x == 1 and self.cursors.items[t.a].selected) {
        return @import("eval_key_filter.zig").resume_filter(self, pred, env, f.lazy);
    }
    try self.push_eval(pred, env, f.lazy);
}

pub fn ev_set_filter_init(
    self: *ModelEnv,
    f: Frame,
    bound: ast.Bound,
    pred: NodeId,
) Error!bool {
    assert(self.frames.items.len > 0);
    assert(f.step == 1 or f.step == 10);
    const s = self.take();
    if (!self.pool.is_set(s)) return self.pool.fail_value(
        "Attempted to filter the non-set value ",
        s,
        "",
    );
    // Match Java TLC SetPredValue laziness: lazy/symbolic/infinite base sets stay lazy on
    // membership tests, while eager finite sets (SetEnum, Interval, SetCup/Cap/Diff) evaluate
    // the filter predicate over every element so undefined predicates surface as errors.
    const s_lazy = switch (self.pool.tag(s)) {
        .subset, .k_subset, .fcn_set, .union_set, .cross, .rec_set, .filter_set => true,
        else => !self.pool.enumerable(s),
    };
    self.top().deferred_domain = s_lazy;
    if ((f.set_lazy and s_lazy) or !self.pool.enumerable(s)) {
        try self.finish(try self.pool.mk_filter_set(s, try self.lazy_handle(f.node, f.env)));
        return true;
    }
    if (f.step == 1 and self.pool.is_raw_set(s) and self.pool.has_lazy(s)) {
        self.top().step = 10;
        try self.push_op(.force, false, s, 0);
        return true;
    }
    var t = self.top();
    if (self.pool.should_stream(s)) {
        const cursor = try self.set_filter_open_part(s, bound, pred, f.env);
        t = self.top();
        t.a = cursor;
        t.x = 1;
        if (self.cursors.items[cursor].certified) {
            while (try self.cursors.items[cursor].next(&self.pool)) |v|
                try self.aux.append(self.gpa, v);
            self.pop_cursor(cursor);
            const kept = try self.copy_vals(self.aux.items[f.abase..]);
            try self.finish(try self.pool.mk_set_filtered(kept));
            return true;
        }
    } else if (self.can_stream_union(s)) {
        t.d = s;
        t.c = 1;
        t.x = 2;
        t.a = try self.set_filter_open_part(self.pool.kid(s, 0), bound, pred, f.env);
    } else {
        t.a = try self.pool.elems(s);
        t.b = 0;
        t.x = 0;
        t.d = self.filter_skip_arity(s, bound);
        t.filter_epoch = self.nonpure_calls;
    }
    if (self.can_rewind_eval() and (t.x != 0 or self.pool.elem_count(t.a) >= 256)) {
        try self.push_eval_mark(@intCast(self.frames.items.len - 1));
        t.y = 1;
    }
    t.step = 2;
    return false;
}

/// The tuple length an eager `{<<a, b>> \in S : P}` drops other-length tuples at, or 0.
/// TLC 1.8.0 (`Tool.evalAppl`, OPCODE_sso, tlaplus ec64e692) filters an enumerated set
/// eagerly and skips a tuple of another length: `{<<a, b>> \in {<<1, 2, 3>>} : P} = {}`
/// (Specifying Systems 16.1.6). A lazily represented domain (`\X`, `[S -> T]`, `Seq`, ...)
/// still refuses such a tuple, and a non-tuple element is refused in every domain.
pub fn filter_skip_arity(self: *const ModelEnv, s: ValueId, bound: ast.Bound) u32 {
    assert(s != none);
    assert(bound.names.len > 0);
    if (!bound.is_tuple or self.pool.tag(s) != .set_enum) return 0;
    return bound.names.len;
}

/// `v` is a tuple whose length is not `len` (never when `len` is 0).
pub fn is_tuple_of_other_len(self: *const ModelEnv, v: ValueId, len: u32) bool {
    assert(v != none);
    assert(len <= std.math.maxInt(u16));
    if (len == 0 or self.pool.tag(v) != .tuple) return false;
    return self.pool.fcn_len(v) != len;
}

pub fn set_filter_note_keep(self: *ModelEnv, can_drop_elem: bool) void {
    assert(self.eval_marks.items.len > 0);
    const m = &self.eval_marks.items[self.eval_marks.items.len - 1];
    assert(self.pool.scratch_rewind_depth > 0);
    if (!can_drop_elem) {
        self.pool.advance_scratch_mark(&m.pool);
        m.cells = @intCast(self.cells.items.len);
        m.scopes = @intCast(self.scopes.items.len);
        m.lazy = @intCast(self.lazy_fns.items.len);
        m.has_keep = false;
        return;
    }
    m.keep_pool = m.pool;
    self.pool.advance_scratch_mark(&m.keep_pool);
    m.keep_cells = @intCast(self.cells.items.len);
    m.keep_scopes = @intCast(self.scopes.items.len);
    m.keep_lazy = @intCast(self.lazy_fns.items.len);
    m.has_keep = true;
}

pub fn set_filter_rewind(self: *ModelEnv, kept: bool) void {
    assert(self.eval_marks.items.len > 0);
    const m = &self.eval_marks.items[self.eval_marks.items.len - 1];
    assert(self.pool.scratch_rewind_depth > 0);
    if (m.pinned) return self.advance_pinned_mark();
    if (kept and m.has_keep) {
        self.rewind_to_state(m.keep_pool, m.keep_cells, m.keep_scopes, m.keep_lazy);
        m.pool = m.keep_pool;
        m.cells = m.keep_cells;
        m.scopes = m.keep_scopes;
        m.lazy = m.keep_lazy;
    } else {
        self.rewind_to_state(m.pool, m.cells, m.scopes, m.lazy);
    }
    m.has_keep = false;
}

pub fn ev_set_map(self: *ModelEnv, f: Frame, elem: NodeId, bounds: RangeSlice) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 0) {
        const count = try self.eval_bound_sets(f, bounds, false) orelse return;
        if (!self.binders_start(f.abase, count)) return self.finish(self.pool.empty_set);
        const t = self.top();
        t.step = 1;
        t.d = count;
        return self.push_eval(elem, try self.binders_env(f.abase, count, f.env), f.lazy);
    }
    if (self.binders_next(f.abase, f.d, true)) {
        return self.push_eval(elem, try self.binders_env(f.abase, f.d, f.env), f.lazy);
    }
    const vals = try self.copy_vals(self.args_slice(f));
    const res = if (f.lazy or f.set_lazy)
        try self.pool.mk_set_raw(vals)
    else
        try self.pool.mk_set(vals);
    try self.finish(res);
}

pub fn trim_lazy_vals(self: *ModelEnv) void {
    assert(self.lazy_fns.items.len >= self.lazy_frozen);
    assert(self.lazy_state_vals.items.len >= self.lazy_vals_frozen);
    var want: usize = self.lazy_vals_frozen;
    var k = self.lazy_fns.items.len;
    while (k > self.lazy_frozen) {
        k -= 1;
        const lf = self.lazy_fns.items[k];
        if (lf.snap_off != invalid) {
            want = @max(want, @as(usize, lf.snap_off) + lf.snap_len);
            break;
        }
    }
    value.truncate_list(&self.lazy_state_vals, want);
}

pub fn snapshot_lazy_state(self: *ModelEnv) Error!struct { off: u32, len: u16 } {
    const nv = self.var_count();
    assert(nv > 0);
    assert(self.cur != invalid);
    assert(!is_enabled_state(self.cur));
    assert(self.cur + nv <= self.state_mem.items.len);
    const off: u32 = @intCast(self.lazy_state_vals.items.len);
    try self.lazy_state_vals.appendSlice(self.gpa, self.state_mem.items[self.cur..][0..nv]);
    return .{ .off = off, .len = @intCast(nv) };
}

pub fn lazy_handle(self: *ModelEnv, n: NodeId, env: u32) Error!u32 {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    const nv = self.var_count();
    const has_cur_row = nv > 0 and self.cur != invalid and !is_enabled_state(self.cur);
    if (self.prime_depth > 0) {
        var snap_off: u32 = invalid;
        var snap_len: u16 = 0;
        if (has_cur_row) {
            const sn = try self.snapshot_lazy_state();
            snap_off = sn.off;
            snap_len = sn.len;
        }
        const h: u32 = @intCast(self.lazy_fns.items.len);
        try self.lazy_fns.append(self.gpa, .{
            .node = n,
            .env = env,
            .cur = self.cur,
            .snap_off = snap_off,
            .snap_len = snap_len,
        });
        assert(self.lazy_fns.items[h].node == n);
        return h;
    }
    if (has_cur_row) {
        const body = switch (self.node(n)) {
            .fcn_def => |fd| fd.body,
            .set_filter => |sf| sf.pred,
            else => n,
        };
        if ((try self.node_level_in_env(body, env)) >= 1) {
            const sn = try self.snapshot_lazy_state();
            const h: u32 = @intCast(self.lazy_fns.items.len);
            try self.lazy_fns.append(self.gpa, .{
                .node = n,
                .env = env,
                .cur = invalid,
                .snap_off = sn.off,
                .snap_len = sn.len,
            });
            assert(self.lazy_fns.items[h].node == n);
            return h;
        }
    }
    const key = (@as(u64, n) << 32) | env;
    if (self.lazy_index.get(key)) |h| return h;
    const h: u32 = @intCast(self.lazy_fns.items.len);
    try self.lazy_fns.append(self.gpa, .{ .node = n, .env = env });
    try self.lazy_index.put(self.gpa, key, h);
    assert(self.lazy_fns.items[h].node == n);
    return h;
}

/// Evaluates domain expressions of a lazy or recursive function definition (matching TLC
/// `OPCODE_fc` / `OPCODE_rfs`) without forcing or enumerating the domains or body.
pub fn ev_lazy_fcn_def(self: *ModelEnv, f: Frame, bounds: RangeSlice) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(bounds.len > 0);
    if (f.c > 0) {
        const s = self.take();
        if (self.pool.is_set(s) and !self.pool.enumerable(s) and self.top().d == 0) {
            self.top().d = s;
        }
    }
    if (f.c < bounds.len) {
        const b = self.bound_at(bounds.start + f.c);
        if (b.set_node == invalid) return self.fail(
            "TLC cannot handle unbounded quantification.",
            .{},
        );
        self.top().c = f.c + 1;
        return self.push_eval(b.set_node, f.env, f.lazy);
    }
    const dom: ValueId = if (self.top().d != 0) self.top().d else none;
    try self.finish(
        try self.pool.mk_lazy_fcn_dom(try self.lazy_handle(f.node, f.env), dom, &.{}, &.{}),
    );
}
