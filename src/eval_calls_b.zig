//! Names and calls: operator memo store, constant calls and constants.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const m_resolve_bind = @import("eval_resolve_bind.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const enabled_state_base: u32 = et.enabled_state_base;
const Override = et.Override;
const Cell = et.Cell;
const OpMemoKey = et.OpMemoKey;
const Frame = et.Frame;
const ModelEnv = ev_core.ModelEnv;
const is_enabled_state = m_resolve_bind.is_enabled_state;
const or_oom = @import("eval_cold.zig").or_oom;

pub fn store_op_memo(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
    assert(f.a < self.op_memo_pending.items.len);
    assert(v != none);
    const p = self.op_memo_pending.items[f.a];
    value.truncate_list(&self.op_memo_pending, f.a);
    const impure = self.reads_cur != f.y or self.reads_nxt != f.x or
        @as(u32, @truncate(self.nonpure_calls)) != f.c;
    if (impure) {
        if (p.def_id < self.def_strict_mask.items.len) {
            self.def_strict_mask.items[p.def_id] |= 0x40;
        }
        return;
    }
    const scratch_now: u32 = @intCast(self.pool.arenas[1].entries.items.len);
    const work = scratch_now -| p.scratch_before;
    if (work < 32) {
        if (p.def_id < self.def_strict_mask.items.len) {
            const m = &self.def_strict_mask.items[p.def_id];
            if ((m.* & 0x60) == 0) {
                const streak: u16 = @min((m.* >> 8) + 1, 16);
                m.* = (m.* & 0xFF) | (streak << 8);
                if (streak >= 16) m.* |= 0x40;
            }
        }
        return;
    }
    if (p.def_id < self.def_strict_mask.items.len) self.def_strict_mask.items[p.def_id] |= 0x20;
    if (self.op_memo.len == 0 or self.pool.has_lazy(v)) return;
    const e = self.pool.get(v);
    const is_scalar = e.tag == .bool_v or e.tag == .int_v or e.tag == .str_v or
        e.tag == .model_v;
    if (!is_scalar and (self.op_memo_promotes >= 4096 or e.n > 32)) return;
    const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
        error.EvalFailed => return,
        else => |er| return er,
    };
    if (ValuePool.is_scratch(kept)) return;
    if (self.lazy_fns.items.len > self.lazy_frozen and
        self.pool.has_lazy_above(kept, self.lazy_frozen)) return;
    if (!is_scalar) self.op_memo_promotes += 1;
    self.op_memo[p.slot] = .{
        .key_fp = p.key_fp,
        .def_id = p.def_id,
        .denv = p.denv,
        .res = kept,
    };
}

// A union of two known finite homogeneous sets cannot fail a comparison.
// This includes a projection from an already bound function at an exact key.
fn ready_union(m: *ModelEnv, args: []const NodeId, env: u32) Error!bool {
    assert(args.len == 2);
    assert(env < m.cells.items.len);
    var tag: ?value.Tag = null;
    for (args) |arg| {
        const e = m.node(arg);
        const set = if (e == .fcn_apply) blk: {
            const fa = e.fcn_apply;
            const f = m.node(fa.fcn);
            if (fa.args.len != 1 or f != .ident or f.ident.module_alias != invalid) return false;
            const key = (try m.eval_const_simple(m.node_ids(fa.args)[0], env)) orelse return false;
            const r = try m.resolve_ref(f.ident.name, invalid, env, &.{});
            if (r.kind != .local or m.cells.items[r.cell].kind != .val) return false;
            const fn_id = m.cells.items[r.cell].a;
            const fn_e = m.pool.get(fn_id);
            if (fn_e.tag != .fcn or fn_e.n > 64) return false;
            for (0..fn_e.n) |i| {
                if (m.pool.kid(fn_id, @intCast(i)) == key)
                    break :blk m.pool.fcn_val_at(fn_id, @intCast(i));
            }
            return false;
        } else (try m.eval_const_simple(arg, env)) orelse return false;
        if (!m.pool.is_sorted_set(set) or m.pool.get(set).n > 64) return false;
        for (m.pool.set_kids_slice(set)) |v| {
            const elem = m.pool.get(v);
            switch (elem.tag) {
                .int_v, .str_v, .bool_v => {},
                .model_v => if (elem.b != 0) return false,
                else => return false,
            }
            if (tag) |t| if (t != elem.tag) return false;
            tag = elem.tag;
        }
    }
    return true;
}

// Inspect only ready arguments and transparent forwarding thunks. A call may
// ignore any actual or demand it out of order. Never force it to build a key.
fn ready_arg(self: *ModelEnv, node: NodeId, caller: u32) Error!bool {
    assert(node != invalid);
    assert(caller < self.cells.items.len);
    var n = node;
    var env = caller;
    for (0..16) |_| {
        const e = self.node(n);
        switch (e) {
            .ident => |id| {
                if (id.module_alias != invalid) return false;
                const cell = self.lookup_local(env, id.name) orelse
                    return (try self.const_ident_val(id.name, env)) != null;
                const c = self.cells.items[cell];
                if (c.kind == .val) return !self.pool.has_lazy(c.a);
                if (c.kind != .thunk) return false;
                if (self.cache_valid(c)) return !self.pool.has_lazy(c.cache);
                n = c.a;
                env = c.b;
            },
            .op => |o| {
                if (o.kind == .cup and !self.init_mode and self.any_shadowed_ops == 0)
                    return ready_union(self, self.node_ids(o.args), env);
                if (o.kind == .set_enum and o.args.len == 0) return true;
                if (o.kind != .set_enum or o.args.len != 1) return false;
                n = self.node_ids(o.args)[0];
            },
            .int_lit => |x| return x >= value.tlc_int_min and x <= value.tlc_int_max,
            .str_lit, .bool_lit => return true,
            .apply => |a| {
                if (self.init_mode or a.args.len != 1 or a.module_alias != invalid) return false;
                const args = self.node_ids(a.args);
                const r = try self.resolve_ref(a.op_name, invalid, env, args);
                if (r.kind != .builtin or self.builtin_over.contains(r.builtin) or
                    @import("stdlib.zig").table[r.builtin].info.id != .range) return false;
                const v = (try self.eval_const_simple(args[0], env)) orelse return false;
                if (!self.pool.is_fcn_like(v) or self.pool.has_lazy(v)) return false;
                // Validate the projection without exposing a comparison error.
                const len = self.pool.err_msg.items.len;
                defer self.pool.restore_err_len(len);
                return (try or_oom(
                    @import("stdlib_ext.zig").range(&self.pool, v),
                )) != null;
            },
            else => return false,
        }
    }
    return false;
}

pub fn call_user_def(
    self: *ModelEnv,
    f: Frame,
    d: DefId,
    denv: u32,
    args: []const NodeId,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    if (self.def_params(d).len != args.len) {
        return self.fail(
            "The operator {s} requires {d} arguments, but is applied to {d}.",
            .{ self.name_text(self.def_of(d).name), self.def_params(d).len, args.len },
        );
    }
    if (self.def_of(d).body == invalid) return self.fail(
        "The operator {s} has no definition.",
        .{self.name_text(self.def_of(d).name)},
    );
    if (args.len == 0) {
        if (self.endpoint_cache) |cache| if (try cache.begin(self, f, d, denv)) return;
    }
    const constant = !self.has_cur_state or self.init_mode;
    if (constant and f.step == 0 and !f.lazy and try self.can_memo_const_call(d, denv, args)) {
        for (args) |arg| {
            if (!try ready_arg(self, arg, f.env)) break;
        } else return self.start_memo_call(f, d, denv, args);
    }
    if (f.step > 0 or (!constant and try self.can_memo_def_entry(f, d, denv, args))) {
        return self.step_memo_user_def(f, d, denv, args);
    }
    const env = try self.bind_args(d, denv, args, f.env);
    assert(env < self.cells.items.len);
    try self.push_body(f, self.def_of(d).body, env, 100, 0, 0);
}

pub fn can_memo_const_call(
    self: *ModelEnv,
    d: DefId,
    denv: u32,
    args: []const NodeId,
) Error!bool {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    if (self.is_worker or !self.frozen or self.step_budget != null) return false;
    if (self.prime_depth != 0 or self.nxt != invalid) return false;
    if (args.len == 0 or args.len > 4 or self.def_impure.items[d]) return false;
    if (self.init_mode and
        (denv >= self.cells_frozen or self.perm_op_memo.count() == 0)) return false;
    if (d < self.op_memo_stats.items.len and self.op_memo_stats.items[d].disabled) return false;
    const key = (@as(u64, d) << 32) | denv;
    const cache = if (denv < self.cells_frozen) &self.pure_calls else &self.scratch_pure_calls;
    if (cache.get(key)) |ok| return ok;
    var names: [4]StrId = undefined;
    for (self.def_params(d), 0..) |prm, i| {
        if (prm.arity != 0) return false;
        names[i] = prm.name;
    }
    const ok = try @import("eval_levels.zig").cacheable_body(
        self,
        self.def_of(d).body,
        denv,
        names[0..args.len],
    );
    try cache.put(self.gpa, key, ok);
    return ok;
}

pub fn start_memo_call(
    self: *ModelEnv,
    f: Frame,
    d: DefId,
    denv: u32,
    args: []const NodeId,
) Error!void {
    assert(args.len >= 1);
    assert(args.len <= 4);
    assert(f.vbase <= self.vstack.items.len);
    self.top().step = 100;
    try self.push_op(.memo_call, f.lazy, d, denv);
    const t = self.top();
    t.env = f.env;
    t.d = @intCast(args.len);
    try self.aux.appendSlice(self.gpa, args);
}

pub fn memo_val_small(self: *const ModelEnv, root: ValueId, budget: u32) bool {
    assert(root != none);
    assert(budget > 0);
    const p = &self.pool;
    if (p.has_lazy_above(root, 0)) return false;
    const FrameItem = struct { id: ValueId, idx: u32, end: u32 };
    var stack: [32]FrameItem = undefined;
    var sp: usize = 0;
    var cur: ValueId = root;
    var rem: u32 = budget;
    while (true) {
        if (rem == 0) return false;
        rem -= 1;
        const e = p.get(cur);
        // Never force an arbitrary symbolic child merely to fingerprint an argument.
        if (budget == 256 and p.is_set(cur) and !p.is_sorted_set(cur)) {
            if (e.tag != .cup or !p.is_sorted_set(e.a) or !p.is_sorted_set(e.b)) return false;
        }
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .model_v => {},
            .set_enum, .tuple, .cross => if (e.n > 0) {
                if (e.n > rem or sp >= stack.len) return false;
                stack[sp] = .{ .id = cur, .idx = 0, .end = e.n };
                sp += 1;
            },
            .record, .rec_set => if (e.n > 0) {
                if (e.n > rem or sp >= stack.len) return false;
                stack[sp] = .{ .id = cur, .idx = e.n, .end = e.n * 2 };
                sp += 1;
            },
            .fcn => if (e.n > 0) {
                if (e.n * 2 > rem or sp >= stack.len) return false;
                stack[sp] = .{ .id = cur, .idx = 0, .end = e.n * 2 };
                sp += 1;
            },
            .interval => {},
            .union_set => if (e.n > 0) {
                if (e.n > rem or sp >= stack.len) return false;
                stack[sp] = .{ .id = cur, .idx = 0, .end = e.n };
                sp += 1;
            },
            .subset => {
                cur = e.a;
                continue;
            },
            .fcn_set, .cup, .cap, .diff => {
                if (sp + 2 > stack.len) return false;
                stack[sp] = .{ .id = e.b, .idx = 0, .end = 0 };
                sp += 1;
                cur = e.a;
                continue;
            },
            else => return false,
        }
        while (sp > 0) {
            const top_f = &stack[sp - 1];
            if (top_f.end == 0) {
                cur = top_f.id;
                sp -= 1;
                break;
            }
            if (top_f.idx < top_f.end) {
                cur = p.kid(top_f.id, top_f.idx);
                top_f.idx += 1;
                break;
            }
            sp -= 1;
        } else return true;
    }
}

pub fn note_memo_probe(self: *ModelEnv, d: DefId, is_hit: bool) Error!void {
    assert(d < self.store.defs.items.len);
    if (d >= self.op_memo_stats.items.len) {
        const old = self.op_memo_stats.items.len;
        try self.op_memo_stats.resize(self.gpa, self.store.defs.items.len);
        @memset(self.op_memo_stats.items[old..], .{});
    }
    const st = &self.op_memo_stats.items[d];
    assert(!st.disabled);
    st.probes +|= 1;
    if (is_hit) st.hits +|= 1;
    // Give a first full sweep room before judging reuse.
    const window: u32 = if (st.costly and st.admitted)
        16384
    else if (st.hits > 0)
        1024
    else
        256;
    if (st.probes >= window and st.hits < st.probes / 8) st.disabled = true;
}

pub fn memo_args_hash(
    self: *ModelEnv,
    d: DefId,
    denv: u32,
    lazy: bool,
    xs: []const ValueId,
) Error!?u64 {
    assert(xs.len >= 1);
    assert(xs.len <= 4);
    assert(d < self.store.defs.items.len);
    var h: u64 = (@as(u64, d) *% 0x9E37_79B9_7F4A_7C15) ^
        (@as(u64, denv) *% 0xBF58_476D_1CE4_E5B9) ^
        @intFromBool(lazy);
    for (xs) |x| {
        if (!self.memo_val_small(x, 256)) return null;
        const fp = self.pool.value_fp(x) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        h = (h ^ fp.lo) *% 0x94D0_49BB_1331_11EB;
        h = (h ^ fp.hi) *% 0xBF58_476D_1CE4_E5B9;
    }
    return h;
}

pub fn memo_lookup(self: *ModelEnv, key: OpMemoKey, xs: []const ValueId) Error!?ValueId {
    assert(xs.len == key.argc);
    assert(xs.len >= 1);
    assert(xs.len <= 4);
    const hit = if (key.denv < self.cells_frozen)
        self.perm_op_memo.get(key)
    else
        self.scratch_op_memo.get(key);
    const val = hit orelse return null;
    for (xs, 0..) |x, i| {
        const same = try or_oom(self.pool.value_eq(val.args[i], x));
        if (!(same orelse false)) return null;
    }
    return val.result;
}

pub fn memo_store(self: *ModelEnv, key: OpMemoKey, xs: []const ValueId, res: ValueId) Error!void {
    assert(xs.len == key.argc);
    assert(res != none);
    if (self.pool.has_lazy_above(res, 0)) return;
    const rtag = self.pool.tag(res);
    if (rtag == .lazy_fcn or rtag == .filter_set) return;
    if (key.denv < self.cells_frozen) {
        if (self.init_mode or self.perm_op_memo.count() >= 16384) return;
        // Reserve headroom for four 256-node arguments and a 4096-node result.
        if (self.memo_nodes > (1 << 19) - 5120) return;
        const perm = &self.pool.arenas[0];
        const before = perm.entries.items.len;
        const ids = perm.ids.items.len;
        if (self.memo_ids > (4 << 20) - 10240) return;
        defer self.memo_nodes += @intCast(perm.entries.items.len - before);
        defer self.memo_ids += @intCast(perm.ids.items.len - ids);
        if (!self.memo_val_small(res, 4096)) return;
        var pargs: [4]ValueId = .{ none, none, none, none };
        for (xs, 0..) |x, i| {
            pargs[i] = self.pool.promote_preserve_derived(x) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return,
            };
        }
        const pres = self.pool.promote_preserve_derived(res) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return,
        };
        try self.perm_op_memo.put(self.gpa, key, .{ .args = pargs, .result = pres });
        self.op_memo_stats.items[key.def].admitted = true;
        return;
    }
    if (self.scratch_op_memo.len >= 16384) return;
    var sargs: [4]ValueId = .{ none, none, none, none };
    for (xs, 0..) |x, i| sargs[i] = x;
    try self.scratch_op_memo.put(self.gpa, key, .{ .args = sargs, .result = res });
    self.op_memo_stats.items[key.def].admitted = true;
}

pub fn step_memo_call(self: *ModelEnv, f: Frame) Error!void {
    assert(f.op == .memo_call);
    assert(f.d >= 1);
    assert(f.d <= 4);
    if (f.step == 2) return self.finish(self.take());
    if (f.step == 1) {
        const res = self.take();
        const xs = self.vstack.items[f.vbase .. f.vbase + f.d];
        if (self.nonpure_calls == f.x) {
            const key: OpMemoKey = .{
                .def = f.a,
                .denv = f.b,
                .lazy = @intFromBool(f.lazy),
                .argc = @intCast(f.d),
                .hash = f.y,
            };
            const work = self.pool.scratch_count() -| f.filter_epoch;
            if (self.cells.items.len -| f.c >= 64 or work >= 32)
                self.op_memo_stats.items[f.a].costly = true;
            try self.memo_store(key, xs, res);
        }
        return self.finish(res);
    }
    const have: u32 = @intCast(self.vstack.items.len - f.vbase);
    if (have < f.d) return self.push_eval(self.aux.items[f.abase + have], f.env, true);
    const xs = self.vstack.items[f.vbase .. f.vbase + f.d];
    const h_opt = try self.memo_args_hash(f.a, f.b, f.lazy, xs);
    if (h_opt) |h| {
        const key: OpMemoKey = .{
            .def = f.a,
            .denv = f.b,
            .lazy = @intFromBool(f.lazy),
            .argc = @intCast(f.d),
            .hash = h,
        };
        if (try self.memo_lookup(key, xs)) |cached| {
            try self.note_memo_probe(f.a, true);
            return self.finish(cached);
        }
        try self.note_memo_probe(f.a, false);
    }
    var env = f.b;
    const params = self.def_params(f.a);
    for (params, xs) |prm, v| env = try self.bind_val(env, prm.name, v);
    const t = self.top();
    if (h_opt) |h| {
        t.step = 1;
        t.x = self.nonpure_calls;
        t.c = @intCast(self.cells.items.len);
        t.filter_epoch = self.pool.scratch_count();
        t.y = h;
    } else {
        t.step = 2;
    }
    try self.push_eval(self.def_of(f.a).body, env, f.lazy);
}

pub fn call_lambda(
    self: *ModelEnv,
    f: Frame,
    lam: NodeId,
    lenv: u32,
    args: []const NodeId,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    const l = self.node(lam).lambda;
    const params = AstStore.get_slice(ast.Param, &self.store.params, l.params);
    if (params.len != args.len) return self.fail(
        "A LAMBDA with {d} parameters is applied to {d} arguments.",
        .{ params.len, args.len },
    );
    var env = lenv;
    for (params, args) |prm, a| env = try self.bind_arg(env, prm, a, f.env);
    assert(env < self.cells.items.len);
    try self.push_body(f, l.body, env, 100, 0, 0);
}

pub fn cache_usable(self: *const ModelEnv, c: Cell, lazy: bool) bool {
    assert(c.scope < self.scopes.items.len);
    assert(c.kind == .thunk or c.kind == .let_val);
    if (!self.cache_valid(c)) return false;
    const tag = self.pool.tag(c.cache);
    return lazy or (tag != .lazy_fcn and tag != .filter_set);
}

pub fn ev_def_call(
    self: *ModelEnv,
    f: Frame,
    d: DefId,
    scope: u32,
    args: []const NodeId,
    qualified: bool,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (self.def_over.get(d)) |ov| {
        if (self.override_applies(ov, self.scope_of(f.env), qualified)) {
            return self.ev_override(f, ov, self.def_of(d).name, args);
        }
    }
    return self.ev_def_call_no_over(f, d, scope, args);
}

pub fn ev_def_call_const_ir(
    self: *ModelEnv,
    key: u64,
    body: NodeId,
    denv: u32,
) Error!bool {
    assert(body != invalid);
    assert(denv < self.cells.items.len);
    const try_ir = switch (self.node(body)) {
        .set_map => true,
        .set_filter => |sf| !self.filter_prefers_stream(sf.pred),
        else => false,
    };
    if (!try_ir) return false;
    const v = (try general_ir.eval_const_node(self, body, denv)) orelse return false;
    const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
        error.EvalFailed => v,
        else => |e| return e,
    };
    const has_scratch_lazy =
        self.lazy_fns.items.len > self.lazy_frozen and
        self.pool.has_lazy_above(kept, self.lazy_frozen);
    if (!ValuePool.is_scratch(kept) and !has_scratch_lazy) {
        try self.def_cache.put(self.gpa, key, kept);
    }
    try self.finish(kept);
    return true;
}

pub fn ev_def_call_no_over(
    self: *ModelEnv,
    f: Frame,
    d: DefId,
    scope: u32,
    args: []const NodeId,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(d < self.store.defs.items.len);
    const def = self.def_of(d);
    if (def.inst_id != invalid) return self.fail(
        "The instance {s} is not a value.",
        .{self.name_text(def.name)},
    );
    const denv = self.scopes.items[scope].root;
    if (args.len != 0 or self.def_params(d).len != 0) {
        return self.call_user_def(f, d, denv, args);
    }
    const key = (@as(u64, d) << 32) | scope;
    if (self.def_cache.get(key)) |v| return self.finish(v);
    if (def.body == invalid) return self.fail(
        "The operator {s} has no definition.",
        .{self.name_text(def.name)},
    );
    const constant = self.is_scope_constant(d, scope);
    const persistent = self.consts_ready and (!self.frozen or scope < self.scopes_frozen);
    if (!persistent or !constant) return self.call_user_def(f, d, denv, args);
    if (!self.is_worker and !f.lazy and self.frozen and self.step_budget == null) {
        if (try self.ev_def_call_const_ir(key, def.body, denv)) return;
    }
    return self.push_body(f, def.body, denv, 102, d, scope);
}

/// A use of `name` that the configuration overrides with a value, table, builtin, or operator.
pub fn ev_override(
    self: *ModelEnv,
    f: Frame,
    ov: Override,
    name: StrId,
    args: []const NodeId,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
    if (ov.table_len > 0) return self.ev_op_table(f, ov, name, args);
    if (ov.val != none) {
        if (args.len > 0 and !ov.from_def) return self.not_operator(name);
        return self.finish(ov.val);
    }
    if (ov.builtin != invalid) return self.ev_builtin(f, ov.builtin, args);
    try self.ev_def_call_no_over(f, ov.def, self.over_scope(ov), args);
}

pub fn ev_op_table(
    self: *ModelEnv,
    f: Frame,
    ov: Override,
    name: StrId,
    args: []const NodeId,
) Error!void {
    assert(ov.table_len > 0);
    assert(f.vbase <= self.vstack.items.len);
    if (!try self.collect(f, args)) return;
    const xs = self.args_slice(f);
    const entries = self.const_op_entries.items[ov.table_start..][0..ov.table_len];
    for (entries) |ent| {
        if (ent.arity != xs.len) continue;
        const eargs = self.const_op_vals.items[ent.args_start .. ent.args_start + ent.arity];
        var match = true;
        for (eargs, xs) |ea, x| {
            if (!try self.pool.value_eq(ea, x)) {
                match = false;
                break;
            }
        }
        if (match) return self.finish(ent.val);
    }
    return self.fail(
        "Operator {s} is not defined in the configuration for the given arguments.",
        .{self.name_text(name)},
    );
}

pub fn read_var(self: *ModelEnv, name: StrId) Error!ValueId {
    assert(name != invalid);
    if (is_enabled_state(self.cur)) {
        const di = self.cur - enabled_state_base;
        const v = self.lookup_enabled(di, name) orelse return self.undefined_ident(name);
        self.reads_nxt += 1;
        return v;
    }
    const idx = self.var_index.get(name) orelse return self.undefined_ident(name);
    assert(idx < self.var_count());
    if (self.cur == invalid) return self.fail(
        "Attempted to read the variable {s} where no state is available.",
        .{self.name_text(name)},
    );
    const v = self.state_mem.items[self.cur + idx];
    if (v == none) return self.undefined_ident(name);
    if (self.prime_depth > 0) self.reads_nxt += 1 else self.reads_cur += 1;
    return v;
}

/// A state variable (substitutions were already followed by `resolve_ref`).
pub fn ev_variable(self: *ModelEnv, f: Frame, name: StrId, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (args.len > 0) return self.fail(
        "The variable {s} is not an operator.",
        .{self.name_text(name)},
    );
    return self.finish(try self.read_var(name));
}

/// A CONSTANT of the specification: its configuration value, or the operator the
/// configuration substitutes for it, applied to `args`.
pub fn ev_constant(self: *ModelEnv, f: Frame, name: StrId, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(name != invalid);
    const ov = self.const_vals.get(name) orelse return self.undefined_ident(name);
    try self.ev_override(f, ov, name, args);
}
