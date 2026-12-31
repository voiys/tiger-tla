//! Functions and records, then the first binder helpers (bound sets, streams).
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const eval_cold = @import("eval_cold.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const binder_width: u32 = et.binder_width;
const Frame = et.Frame;
const ModelEnv = ev_core.ModelEnv;

// ---------------------------------------------------------------- functions and records

pub fn ev_fcn_apply(self: *ModelEnv, f: Frame, fcn: NodeId, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 0) {
        self.top().step = 1;
        return self.push_eval(fcn, f.env, true);
    }
    if (f.step == 100) return self.finish(self.take());
    if (f.step != 101 and f.step <= args.len) {
        const fv0 = self.args_slice(f)[0];
        const rec_fcn = self.pool.tag(fv0) == .lazy_fcn and
            self.lazy_parts(fv0).rec != invalid;
        self.top().step = f.step + 1;
        return self.push_eval(args[f.step - 1], f.env, f.lazy or rec_fcn);
    }
    const xs = self.args_slice(f);
    const fv = xs[0];
    const arg = if (f.step == 101)
        self.take()
    else if (args.len == 1)
        xs[1]
    else
        try self.pool.mk_tuple(try self.copy_vals(xs[1..]));
    if (f.step != 101 and self.pool.has_lazy(arg)) {
        self.top().step = 101;
        return self.push_op(.force, false, arg, 0);
    }
    if (self.pool.tag(fv) == .lazy_fcn) {
        self.top().step = 100;
        return self.push_apply_lazy(fv, arg, f.lazy);
    }
    if (!self.pool.is_fcn_like(fv)) {
        if (self.pool.is_set(fv) or self.pool.tag(fv) == .int_v) return self.pool.fail_value(
            "A non-function (",
            fv,
            ") was applied as a function.",
        );
    }
    try self.finish(try self.pool.fcn_apply(fv, arg));
}

pub fn push_apply_lazy(self: *ModelEnv, fv: ValueId, arg: ValueId, lazy: bool) Error!void {
    assert(self.pool.tag(fv) == .lazy_fcn);
    assert(arg != none);
    try self.push_op(.apply_lazy, lazy, fv, arg);
}

pub fn ev_field(self: *ModelEnv, f: Frame, rec: NodeId, field: StrId) Error!void {
    const r = (try self.step_unary_lazy(f, rec)) orelse return;
    const p = &self.pool;
    if (p.tag(r) == .record) {
        var k: u32 = 0;
        while (k < p.fcn_len(r)) : (k += 1) {
            if (p.kid(r, k) == field) return self.finish(p.fcn_val_at(r, k));
        }
        p.msg_reset();
        try p.msg_print(
            "Attempted to access nonexistent field '{s}' of record\n",
            .{self.name_text(field)},
        );
        try p.msg_val(r);
        return error.EvalFailed;
    }
    if (p.tag(r) == .lazy_fcn) {
        self.top().step = 2;
        return self.push_apply_lazy(r, try p.mk_str(field), f.lazy);
    }
    if (p.tag(r) == .fcn) {
        return self.finish(try p.fcn_apply(r, try p.mk_str(field)));
    }
    p.msg_reset();
    try p.msg_print(
        "Attempted to select field '{s}' from the non-record value ",
        .{self.name_text(field)},
    );
    try p.msg_val(r);
    return error.EvalFailed;
}

pub fn ev_if(self: *ModelEnv, f: Frame, c: NodeId, t: NodeId, e: NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    switch (f.step) {
        0 => {
            self.top().step = 1;
            try self.push_eval(c, f.env, f.lazy);
        },
        1 => {
            const b = try self.want_bool(self.take(), "IF condition");
            self.top().step = 2;
            try self.push_eval_mode(if (b) t else e, f.env, f.lazy, f.set_lazy);
        },
        else => try self.finish(self.take()),
    }
}

pub fn ev_case(self: *ModelEnv, f: Frame, arms_r: RangeSlice, other: NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, arms_r);
    if (f.step == 1000) return self.finish(self.take());
    if (f.step > 0) {
        if (try self.want_bool(self.take(), "CASE guard")) {
            self.top().step = 1000;
            return self.push_eval(arms[f.step - 1].body, f.env, f.lazy);
        }
    }
    if (f.step < arms.len) {
        self.top().step = f.step + 1;
        return self.push_eval(arms[f.step].guard, f.env, f.lazy);
    }
    if (other == invalid) return self.undefined_case();
    self.top().step = 1000;
    try self.push_eval(other, f.env, f.lazy);
}

pub fn ev_record(self: *ModelEnv, f: Frame, r: RangeSlice) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    const fields = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
    if (f.step < fields.len) {
        self.top().step = f.step + 1;
        return self.push_eval(fields[f.step].node, f.env, f.lazy);
    }
    var names: std.ArrayList(StrId) = .empty;
    defer names.deinit(self.gpa);
    for (fields) |fd| try names.append(self.gpa, fd.name);
    const vals = try self.copy_vals(self.args_slice(f));
    assert(vals.len == names.items.len);
    try self.finish(try self.pool.mk_record(names.items, vals));
}

pub fn ev_record_set(self: *ModelEnv, f: Frame, r: RangeSlice) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    const fields = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
    if (f.step < fields.len) {
        self.top().step = f.step + 1;
        return self.push_eval(fields[f.step].node, f.env, f.lazy);
    }
    var start_k: usize = 0;
    if (f.step > fields.len) {
        self.vstack.items[f.vbase + f.c] = self.take();
        start_k = f.c + 1;
    }
    var fk: usize = start_k;
    while (fk < fields.len) : (fk += 1) {
        const sv = self.vstack.items[f.vbase + fk];
        if (self.pool.has_lazy(sv)) {
            const t = self.top();
            t.c = @intCast(fk);
            t.step = @intCast(fields.len + 1);
            return self.push_op(.force, false, sv, 0);
        }
    }
    const xs = self.args_slice(f);
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(self.gpa);
    for (fields, 0..) |fd, k| {
        var j = order.items.len;
        try order.append(self.gpa, @intCast(k));
        while (j > 0 and fields[order.items[j - 1]].name > fd.name) : (j -= 1) {
            order.items[j] = order.items[j - 1];
        }
        order.items[j] = @intCast(k);
    }
    var names: std.ArrayList(StrId) = .empty;
    defer names.deinit(self.gpa);
    var sets: std.ArrayList(ValueId) = .empty;
    defer sets.deinit(self.gpa);
    for (order.items) |o| {
        try names.append(self.gpa, fields[o].name);
        try sets.append(self.gpa, xs[o]);
    }
    try self.finish(try self.pool.mk_rec_set(names.items, sets.items));
}

// ---------------------------------------------------------------- binders

/// Evaluates the sets of `bounds` one per step (frame field `c` counts them); returns the
/// number of binders once all are in the aux stack, or null while still evaluating.
pub fn eval_bound_sets(self: *ModelEnv, f: Frame, bounds: RangeSlice, lazy_ok: bool) Error!?u32 {
    assert(f.vbase <= self.vstack.items.len);
    if (f.c > 0) {
        const s = self.take();
        if (f.y != f.c and self.pool.is_raw_set(s) and self.pool.has_lazy(s) and
            (!lazy_ok or self.pool.enumerable(s)))
        {
            self.top().y = f.c;
            try self.push_op(.force, false, s, 0);
            return null;
        }
        if (lazy_ok) switch (self.pool.tag(s)) {
            .subset, .k_subset, .fcn_set, .union_set, .cross, .rec_set, .filter_set => {
                self.top().deferred_domain = true;
            },
            else => {},
        };
        if (lazy_ok and self.pool.is_set(s) and !self.pool.enumerable(s)) {
            self.top().x = 1;
            if (self.top().d == 0) self.top().d = s;
        } else try self.add_binders(bounds.start + f.c - 1, s);
    }
    if (f.c < bounds.len) {
        const b = self.bound_at(bounds.start + f.c);
        if (b.set_node == invalid) return self.fail(
            "TLC cannot handle unbounded quantification.",
            .{},
        );
        self.top().c = f.c + 1;
        try self.push_eval(b.set_node, f.env, f.lazy);
        return null;
    }
    const count: u32 = (@as(u32, @intCast(self.aux.items.len)) - f.abase) / binder_width;
    assert((self.aux.items.len - f.abase) % binder_width == 0);
    return count;
}

pub fn push_cursor(self: *ModelEnv, c: value.ProductCursor) Error!u32 {
    assert(self.cursors.items.len < invalid);
    const idx: u32 = @intCast(self.cursors.items.len);
    try self.cursors.append(self.gpa, c);
    assert(self.cursors.items.len == idx + 1);
    return idx;
}

pub fn pop_cursor(self: *ModelEnv, idx: u32) void {
    assert(self.cursors.items.len > 0);
    assert(idx + 1 == self.cursors.items.len);
    var c = self.cursors.pop().?;
    c.deinit(self.gpa);
}

pub const PrunePlan = struct {
    range_override: ValueId = none,
    prune: value.IntPrune = .{},
};

pub fn eval_const_simple(self: *ModelEnv, root: NodeId, env: u32) error{OutOfMemory}!?ValueId {
    assert(root != invalid);
    assert(env < self.cells.items.len);
    const err_len = self.pool.err_msg.items.len;
    defer self.pool.restore_err_len(err_len);
    var work: [32]struct { node: NodeId, step: u8 } = undefined;
    var vals: [32]ValueId = undefined;
    var wsp: usize = 0;
    var vsp: usize = 0;
    work[0] = .{ .node = root, .step = 0 };
    wsp = 1;
    var steps: u32 = 0;
    while (wsp > 0 and steps < 128) : (steps += 1) {
        const top_w = &work[wsp - 1];
        const e = self.node(top_w.node);
        switch (e) {
            .bool_lit => |b| {
                wsp -= 1;
                vals[vsp] = self.pool.mk_bool(b);
                vsp += 1;
            },
            .int_lit => |x| {
                if (x < value.tlc_int_min or x > value.tlc_int_max) return null;
                wsp -= 1;
                vals[vsp] = (try eval_cold.or_oom(self.pool.mk_int(x))) orelse return null;
                vsp += 1;
            },
            .str_lit => |s| {
                wsp -= 1;
                vals[vsp] = (try eval_cold.or_oom(self.pool.mk_str(s))) orelse return null;
                vsp += 1;
            },
            .ident => |id| {
                if (id.module_alias != invalid) return null;
                const v = (try self.const_ident_val(id.name, env)) orelse return null;
                wsp -= 1;
                vals[vsp] = v;
                vsp += 1;
            },
            .op => |o| {
                const args = self.node_ids(o.args);
                const stepped = self.step_const_op(o.kind, args, &work, &wsp, &vals, &vsp);
                if (!((try eval_cold.or_oom(stepped)) orelse return null)) return null;
            },
            else => return null,
        }
    }
    if (wsp != 0 or vsp != 1) return null;
    return vals[0];
}

pub fn const_ident_val(self: *ModelEnv, name: StrId, env: u32) error{OutOfMemory}!?ValueId {
    assert(name != invalid);
    assert(env < self.cells.items.len);
    if (self.lookup_local(env, name)) |ci| {
        const cell = self.cells.items[ci];
        return if (cell.kind == .val) cell.a else null;
    }
    const res_r = eval_cold.or_oom(self.resolve_ref(name, invalid, env, &.{}));
    const res = (try res_r) orelse return null;
    return switch (res.kind) {
        .value => res.node,
        .sym => switch (res.sym.kind) {
            .constant => if (self.const_vals.get(res.name)) |ov| blk: {
                if (ov.val != none) break :blk ov.val;
                if (ov.def != invalid and self.def_params(ov.def).len == 0) {
                    const key = (@as(u64, ov.def) << 32) | self.over_scope(ov);
                    break :blk self.def_cache.get(key);
                }
                break :blk null;
            } else null,
            .def => blk: {
                if (self.def_params(res.sym.id).len != 0) break :blk null;
                if (self.def_over.get(res.sym.id)) |ov| {
                    break :blk if (ov.val != none) ov.val else null;
                }
                const key = (@as(u64, res.sym.id) << 32) | res.scope;
                break :blk self.def_cache.get(key);
            },
            else => null,
        },
        else => null,
    };
}

pub fn step_const_op(
    self: *ModelEnv,
    kind: ast.OpKind,
    args: []const NodeId,
    work: anytype,
    wsp: *usize,
    vals: []ValueId,
    vsp: *usize,
) Error!bool {
    assert(wsp.* > 0);
    assert(vsp.* <= vals.len);
    const top_w = &work[wsp.* - 1];
    if (top_w.step == 0) {
        if (args.len == 0 or args.len > 2 or wsp.* + args.len > work.len) return false;
        switch (kind) {
            .add, .sub, .mul, .neg, .dot_dot => {},
            else => return false,
        }
        top_w.step = 1;
        var k = args.len;
        while (k > 0) {
            k -= 1;
            work[wsp.*] = .{ .node = args[k], .step = 0 };
            wsp.* += 1;
        }
        return true;
    }
    wsp.* -= 1;
    if (kind == .neg) {
        if (vsp.* < 1 or self.pool.tag(vals[vsp.* - 1]) != .int_v) return false;
        const x = -self.pool.int_of(vals[vsp.* - 1]);
        if (x < value.tlc_int_min or x > value.tlc_int_max) return false;
        vals[vsp.* - 1] = try self.pool.mk_int(x);
        return true;
    }
    if (vsp.* < 2) return false;
    const b = vals[vsp.* - 1];
    const a = vals[vsp.* - 2];
    vsp.* -= 2;
    if (self.pool.tag(a) != .int_v or self.pool.tag(b) != .int_v) return false;
    const ai = self.pool.int_of(a);
    const bi = self.pool.int_of(b);
    const out = switch (kind) {
        .dot_dot => try self.pool.mk_interval(ai, bi),
        .add, .sub, .mul => blk: {
            const r: i128 = switch (kind) {
                .add => @as(i128, ai) + bi,
                .sub => @as(i128, ai) - bi,
                .mul => @as(i128, ai) * bi,
                else => unreachable,
            };
            if (r < value.tlc_int_min or r > value.tlc_int_max) return false;
            break :blk try self.pool.mk_int(@intCast(r));
        },
        else => return false,
    };
    vals[vsp.*] = out;
    vsp.* += 1;
    return true;
}

pub fn is_ident(self: *const ModelEnv, n: NodeId, target: StrId) bool {
    assert(n != invalid);
    assert(target != invalid);
    return switch (self.node(n)) {
        .ident => |i| i.module_alias == invalid and i.name == target,
        else => false,
    };
}

pub fn is_fcn_at(self: *const ModelEnv, n: NodeId, f_name: StrId, arg_name: StrId) bool {
    assert(n != invalid);
    assert(f_name != invalid);
    const fa = switch (self.node(n)) {
        .fcn_apply => |a| a,
        else => return false,
    };
    const args = self.node_ids(fa.args);
    if (args.len != 1) return false;
    return self.is_ident(fa.fcn, f_name) and self.is_ident(args[0], arg_name);
}

pub fn flatten_conjs(self: *const ModelEnv, root: NodeId, out: *[32]NodeId) usize {
    assert(root != invalid);
    assert(out.len == 32);
    var stack: [32]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var count: usize = 0;
    while (sp > 0 and count < out.len) {
        sp -= 1;
        const n = stack[sp];
        const e = self.node(n);
        if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
            const args = self.node_ids(e.op.args);
            if (sp + args.len <= stack.len) {
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp] = args[k];
                    sp += 1;
                }
                continue;
            }
        }
        out[count] = n;
        count += 1;
    }
    return count;
}

pub fn extract_prefix_prune(
    self: *ModelEnv,
    s: ValueId,
    bound: ast.Bound,
    pred: NodeId,
    env: u32,
) Error!PrunePlan {
    assert(s != none);
    assert(pred != invalid);
    var plan: PrunePlan = .{};
    if (bound.is_tuple or bound.names.len != 1 or self.any_shadowed_ops != 0) return plan;
    const tag = self.pool.tag(s);
    if (tag != .fcn_set and tag != .cross and tag != .rec_set) return plan;
    const f_name = self.str_ids(bound.names)[0];
    var conjs: [32]NodeId = undefined;
    const n_conjs = self.flatten_conjs(pred, &conjs);
    if (n_conjs == 0) return plan;
    if (tag == .fcn_set) {
        const e = self.pool.get(s);
        const ov = try eval_cold.match_per_cell_filter(self, e.a, e.b, f_name, conjs[0], env);
        if (ov != none) {
            plan.range_override = ov;
            return plan;
        }
    }
    const shape = self.int_product_shape(s) orelse return plan;
    const sum_safe = @as(i128, shape.n) * @max(@abs(shape.lo), @abs(shape.hi)) <=
        value.tlc_int_max;
    for (conjs[0..n_conjs]) |cj| {
        const m = if (tag == .rec_set)
            value.MonoKind.none
        else
            try eval_cold.match_mono_conjunct(self, shape.n, f_name, cj, env);
        if (m != .none) {
            if (plan.prune.mono == .none) plan.prune.mono = m;
            continue;
        }
        if (sum_safe) {
            const record = if (tag == .rec_set) s else none;
            if (try eval_cold.match_sum_conjunct(self, shape.n, f_name, cj, env, record)) |sb| {
                plan.prune.has_sum = true;
                plan.prune.sum_lo = @max(plan.prune.sum_lo, sb.lo);
                plan.prune.sum_hi = @min(plan.prune.sum_hi, sb.hi);
                continue;
            }
        }
        break;
    }
    if (plan.prune.mono != .none or plan.prune.has_sum) plan.prune.active = true;
    return plan;
}

pub fn int_product_shape(
    self: *const ModelEnv,
    s: ValueId,
) ?struct { n: u32, lo: i64, hi: i64 } {
    assert(s != none);
    assert(self.pool.consistent());
    const e = self.pool.get(s);
    if (e.tag == .fcn_set) {
        const rb = self.pool.int_range_bounds(e.b) orelse return null;
        if (self.pool.tag(e.a) == .interval) {
            const dlo = self.pool.get(e.a).i;
            const dhi = self.pool.interval_hi(e.a);
            if (dlo != 1 or dhi < 2 or dhi > 64) return null;
            return .{ .n = @intCast(dhi), .lo = rb.lo, .hi = rb.hi };
        }
        if (self.pool.is_sorted_set(e.a)) {
            const n = self.pool.get(e.a).n;
            if (n < 2 or n > 64) return null;
            if (!self.pool.is_one_to_n(self.pool.set_kids_slice(e.a))) return null;
            return .{ .n = n, .lo = rb.lo, .hi = rb.hi };
        }
        return null;
    }
    if ((e.tag == .cross or e.tag == .rec_set) and e.n >= 2 and e.n <= 64) {
        const offset = if (e.tag == .rec_set) e.n else 0;
        const f0 = self.pool.kid(s, offset);
        if (self.pool.tag(f0) != .interval) return null;
        var lo = self.pool.get(f0).i;
        var hi = self.pool.interval_hi(f0);
        if (hi < lo or lo < value.tlc_int_min or hi > value.tlc_int_max) return null;
        var k: u32 = 1;
        while (k < e.n) : (k += 1) {
            const fk = self.pool.kid(s, offset + k);
            if (self.pool.tag(fk) != .interval) return null;
            const a = self.pool.get(fk).i;
            const b = self.pool.interval_hi(fk);
            if (e.tag == .cross and (a != lo or b != hi)) return null;
            if (b < a or a < value.tlc_int_min or b > value.tlc_int_max) return null;
            lo = @min(lo, a);
            hi = @max(hi, b);
        }
        return .{ .n = e.n, .lo = lo, .hi = hi };
    }
    return null;
}

pub fn filter_prefers_stream(self: *const ModelEnv, pred: NodeId) bool {
    assert(pred != invalid);
    assert(self.store.nodes.items.len > 0);
    var conjs: [32]NodeId = undefined;
    const nc = self.flatten_conjs(pred, &conjs);
    for (conjs[0..nc]) |cj| {
        if (self.node(cj) == .quant and self.node(cj).quant.is_forall) return true;
    }
    return false;
}
