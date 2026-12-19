//! Subexpression selectors: child selection and tuple binding.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const m_resolve = @import("eval_resolve.zig");
const m_subexpr_a = @import("eval_subexpr_a.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const binder_width: u32 = et.binder_width;
const CellKind = et.CellKind;
const open_name: StrId = et.open_name;
const ModelEnv = ev_core.ModelEnv;
const ArgSrc = m_resolve.ArgSrc;
const ArgRef = m_resolve.ArgRef;
const RmFind = m_resolve.RmFind;
const RmBinds = m_resolve.RmBinds;
const RmVal = m_resolve.RmVal;
const RmAct = m_resolve.RmAct;
const arg_src = m_resolve.arg_src;
const SubRes = m_subexpr_a.SubRes;

pub fn subexpr_child(self: *ModelEnv, n: NodeId, k1: u32) Error!NodeId {
    assert(n != invalid);
    assert(k1 >= 1);
    const idx: usize = k1 - 1;
    switch (self.node(n)) {
        .op => |o| {
            const args = self.node_ids(o.args);
            if (idx < args.len) return args[idx];
        },
        .apply => |a| {
            const args = self.node_ids(a.args);
            if (idx < args.len) return args[idx];
        },
        .apply_expr => |a| {
            const args = self.node_ids(a.args);
            if (idx < args.len) return args[idx];
        },
        .fcn_apply => |fa| {
            if (idx == 0) return fa.fcn;
            const args = self.node_ids(fa.args);
            if (idx - 1 < args.len) return args[idx - 1];
        },
        .if_expr => |ie| {
            if (idx == 0) return ie.cond;
            if (idx == 1) return ie.then_br;
            if (idx == 2) return ie.else_br;
        },
        .case_expr => |ce| {
            const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, ce.arms);
            if (idx < arms.len) return arms[idx].body;
            if (idx == arms.len and ce.other != invalid) return ce.other;
        },
        .record, .record_set => |r| {
            const fds = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
            if (idx < fds.len) return fds[idx].node;
        },
        .quant => |q| {
            const bs = AstStore.get_slice(ast.Bound, &self.store.bounds, q.bounds);
            if (idx < bs.len and bs[idx].set_node != invalid) return bs[idx].set_node;
        },
        .set_map => |sm| {
            const bs = AstStore.get_slice(ast.Bound, &self.store.bounds, sm.bounds);
            if (idx < bs.len and bs[idx].set_node != invalid) return bs[idx].set_node;
        },
        .fcn_def => |fd| {
            const bs = AstStore.get_slice(ast.Bound, &self.store.bounds, fd.bounds);
            if (idx < bs.len and bs[idx].set_node != invalid) return bs[idx].set_node;
        },
        .choose => |c| if (idx == 0 and c.bound.set_node != invalid) return c.bound.set_node,
        .set_filter => |sf| {
            if (idx == 0 and sf.bound.set_node != invalid) return sf.bound.set_node;
        },
        .except => |ex| {
            if (idx == 0) return ex.base;
            const ups = AstStore.get_slice(
                ast.ExceptUpdate,
                &self.store.except_updates,
                ex.updates,
            );
            if (idx - 1 < ups.len) return ups[idx - 1].value;
        },
        .field_access => |fa| if (idx == 0) return fa.rec,
        else => {},
    }
    return self.fail("Subexpression index !{d} is out of range.", .{k1});
}

pub fn subexpr_right(self: *ModelEnv, n: NodeId) Error!NodeId {
    assert(n != invalid);
    assert(n < self.store.nodes.items.len);
    switch (self.node(n)) {
        .op => |o| {
            const args = self.node_ids(o.args);
            if (args.len >= 2) return args[args.len - 1];
            if (args.len == 1) return args[0];
        },
        .fcn_apply => |fa| {
            const args = self.node_ids(fa.args);
            if (args.len > 0) return args[args.len - 1];
        },
        .apply => |a| {
            const args = self.node_ids(a.args);
            if (args.len > 0) return args[args.len - 1];
        },
        else => return self.subexpr_child(n, 2),
    }
    return self.fail("Subexpression selector !>> has no right operand.", .{});
}

pub fn subexpr_bind_node(
    self: *ModelEnv,
    cur: SubRes,
    arg_nodes: []const NodeId,
    base_env: u32,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
    use_extra: bool,
) Error!SubRes {
    assert(cur.node != invalid);
    assert(cur.env < self.cells.items.len);
    const e = self.node(cur.node);
    if (e == .lambda) {
        const lm = e.lambda;
        const prms = AstStore.get_slice(ast.Param, &self.store.params, lm.params);
        var benv = cur.env;
        for (prms, 0..) |prm, k| {
            if (use_extra) {
                benv = try self.subexpr_bind_one(
                    benv,
                    prm,
                    extra_nodes,
                    extra_vals,
                    caller,
                    pos,
                );
                continue;
            }
            if (k >= arg_nodes.len) return self.fail(
                "Subexpression selector argument count mismatch.",
                .{},
            );
            benv = try self.bind_arg(benv, prm, arg_nodes[k], base_env);
        }
        return .{ .node = lm.body, .env = benv };
    }
    const body: NodeId, const names = switch (e) {
        .quant => |q| .{ q.body, try self.bound_var_names(q.bounds) },
        .set_map => |sm| .{ sm.elem, try self.bound_var_names(sm.bounds) },
        .fcn_def => |fd| .{ fd.body, try self.bound_var_names(fd.bounds) },
        .choose => |c| .{ c.body, try self.single_bound_names(c.bound) },
        .set_filter => |sf| .{ sf.pred, try self.single_bound_names(sf.bound) },
        .temporal_quant => |tq| blk: {
            var out: std.ArrayList(StrId) = .empty;
            errdefer out.deinit(self.gpa);
            try out.appendSlice(self.gpa, self.str_ids(tq.names));
            break :blk .{ tq.body, out };
        },
        else => return self.fail("Cannot apply subexpression arguments here.", .{}),
    };
    var name_list = names;
    defer name_list.deinit(self.gpa);
    var benv = cur.env;
    for (name_list.items, 0..) |nm, k| {
        const prm: ast.Param = .{ .name = nm, .arity = 0 };
        if (use_extra) {
            benv = try self.subexpr_bind_one(benv, prm, extra_nodes, extra_vals, caller, pos);
            continue;
        }
        if (k >= arg_nodes.len) return self.fail(
            "Subexpression selector argument count mismatch.",
            .{},
        );
        benv = try self.bind_value_arg(benv, nm, arg_nodes[k], base_env);
    }
    return .{ .node = body, .env = benv };
}

pub fn bound_var_names(self: *ModelEnv, bounds: RangeSlice) Error!std.ArrayList(StrId) {
    assert(@as(u64, bounds.start) + bounds.len <= self.store.bounds.items.len);
    var out: std.ArrayList(StrId) = .empty;
    errdefer out.deinit(self.gpa);
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
        try out.appendSlice(self.gpa, self.str_ids(b.names));
    }
    assert(out.items.len <= 1024);
    return out;
}

pub fn single_bound_names(self: *ModelEnv, b: ast.Bound) Error!std.ArrayList(StrId) {
    assert(b.names.len > 0);
    var out: std.ArrayList(StrId) = .empty;
    errdefer out.deinit(self.gpa);
    try out.appendSlice(self.gpa, self.str_ids(b.names));
    assert(out.items.len == b.names.len);
    return out;
}

pub fn subexpr_find_name(
    self: *ModelEnv,
    cur: SubRes,
    nm: StrId,
    call_args: []const NodeId,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
) Error!SubRes {
    assert(cur.node != invalid);
    assert(nm != invalid);
    const src = arg_src(extra_nodes, extra_vals, caller, pos.*);
    const find: RmFind = .{ .cur = cur, .nm = nm, .call_args = call_args, .src = src };
    const v = (try self.rm_run(.{ .find = find })).sub;
    pos.* = v.pos;
    return v.sr;
}

/// `subexpr_find_name` step: the LET definition `nm` directly in `cur` (its parameters bound
/// by a `binds` frame), or else the label `nm` below it.
pub fn rm_find_name(self: *ModelEnv, f: *RmFind, ret: ?RmVal) Error!RmAct {
    assert(f.cur.node != invalid);
    assert(f.nm != invalid);
    if (ret) |v| return .{ .ret = .{ .sub = .{
        .sr = .{ .node = f.body, .env = v.bound.env },
        .pos = v.bound.pos,
    } } };
    var cur = f.cur;
    if (self.node(cur.node) == .label and self.node(cur.node).label.name != f.nm) {
        cur.node = self.node(cur.node).label.body;
    }
    if (self.node(cur.node) == .let_in) {
        const l = self.node(cur.node).let_in;
        const lenv = try self.bind_let(l.defs, l.insts, cur.env);
        for (AstStore.get_slice(DefId, &self.store.def_ids, l.defs)) |d| {
            const def = self.def_of(d);
            if (def.name != f.nm or def.inst_id != invalid) continue;
            f.body = def.body;
            var src = f.src;
            if (f.call_args.len > 0) {
                src.nodes = f.call_args;
                src.vals = &.{};
                src.strict = f.nm;
            }
            const binds: RmBinds = .{ .params = self.def_params(d), .env = lenv, .src = src };
            return .{ .call = .{ .binds = binds } };
        }
        cur = .{ .node = l.body, .env = lenv };
    }
    var src = f.src;
    const sr = try self.subexpr_search_label(cur, f.nm, f.call_args, &src);
    return .{ .ret = .{ .sub = .{ .sr = sr, .pos = src.pos } } };
}

pub fn subexpr_push_children(
    self: *ModelEnv,
    stack: *std.ArrayList(SubRes),
    kids: *std.ArrayList(NodeId),
    item: SubRes,
) Error!void {
    assert(item.node != invalid);
    assert(item.env < self.cells.items.len);
    kids.clearRetainingCapacity();
    try self.node_children(item.node, kids);
    var j = kids.items.len;
    while (j > 0) {
        j -= 1;
        try stack.append(self.gpa, .{ .node = kids.items[j], .env = item.env });
    }
}

pub fn subexpr_search_label(
    self: *ModelEnv,
    cur: SubRes,
    nm: StrId,
    call_args: []const NodeId,
    src: *ArgSrc,
) Error!SubRes {
    assert(cur.node != invalid);
    assert(nm != invalid);
    var stack: std.ArrayList(SubRes) = .empty;
    defer stack.deinit(self.gpa);
    var kids: std.ArrayList(NodeId) = .empty;
    defer kids.deinit(self.gpa);
    try stack.append(self.gpa, cur);
    var visits: u32 = 0;
    while (stack.pop()) |item| : (visits += 1) {
        assert(visits < 1 << 20);
        const e = self.node(item.node);
        if (e == .let_in) {
            const l = e.let_in;
            const lenv = try self.bind_let(l.defs, l.insts, item.env);
            try stack.append(self.gpa, .{ .node = l.body, .env = lenv });
            continue;
        }
        if (e != .label) {
            try self.subexpr_push_children(&stack, &kids, item);
            continue;
        }
        const lb = e.label;
        if (lb.name != nm) {
            try stack.append(self.gpa, .{ .node = lb.body, .env = item.env });
            continue;
        }
        var benv = item.env;
        for (self.str_ids(lb.params), 0..) |pnm, k| {
            if (call_args.len > 0 and k >= call_args.len) return self.fail(
                "Label {s} argument count mismatch.",
                .{self.name_text(nm)},
            );
            const arg: ArgRef = if (call_args.len > 0)
                .{ .node = call_args[k] }
            else
                try self.src_next(src, pnm, @intCast(k));
            benv = switch (arg) {
                .node => |a| try self.bind_value_arg(benv, pnm, a, src.caller),
                .val => |x| try self.bind_val(benv, pnm, x),
            };
        }
        return .{ .node = lb.body, .env = benv };
    }
    return self.fail("Unknown subexpression label {s}.", .{self.name_text(nm)});
}

/// LET definitions: zero-arity ones are evaluated lazily (and cached), the others are
/// operators; named instances become instance cells, unnamed ones open their module's
/// definitions. All of them see the whole LET group.
pub fn bind_let(self: *ModelEnv, defs: RangeSlice, insts: RangeSlice, env: u32) Error!u32 {
    assert(@as(u64, defs.start) + defs.len <= std.math.maxInt(u32));
    assert(env < self.cells.items.len);
    return self.bind_let_impl(false, defs, insts, env);
}

/// Binds only the instance cells of a LET block into scratch cells (used by general_ir).
pub fn bind_let_insts(
    self: *ModelEnv,
    defs: RangeSlice,
    insts: RangeSlice,
    env: u32,
) Error!u32 {
    assert(@as(u64, defs.start) + defs.len <= std.math.maxInt(u32));
    assert(env < self.cells.items.len);
    return self.bind_let_impl(true, defs, insts, env);
}

pub fn bind_let_impl(
    self: *ModelEnv,
    comptime insts_only: bool,
    defs: RangeSlice,
    insts: RangeSlice,
    env: u32,
) Error!u32 {
    assert(@as(u64, defs.start) + defs.len <= std.math.maxInt(u32));
    assert(env < self.cells.items.len);
    var head = env;
    const first: u32 = @intCast(self.cells.items.len);
    const def_list = AstStore.get_slice(DefId, &self.store.def_ids, defs);
    for (def_list) |d| {
        const def = self.def_of(d);
        if (def.inst_id != invalid) {
            head = try self.bind(head, .inst_def, def.name, def.inst_id, 0);
            continue;
        }
        if (insts_only) continue;
        const kind: CellKind = if (self.def_params(d).len == 0) .let_val else .op_let;
        head = try self.bind(head, kind, def.name, d, 0);
    }
    for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
        const alias = self.store.insts.items[i].alias;
        if (alias == invalid) {
            head = try self.bind(head, .inst_open, open_name, i, 0);
        } else if (!self.let_def_inst(def_list, i)) {
            head = try self.bind(head, .inst_def, alias, i, 0);
        }
    }
    var c = first;
    while (c < self.cells.items.len) : (c += 1) self.cells.items[c].b = head;
    assert(head >= env);
    return head;
}

pub fn let_def_inst(self: *const ModelEnv, defs: []const DefId, inst: InstId) bool {
    assert(inst < self.store.insts.items.len);
    assert(defs.len <= self.store.defs.items.len);
    for (defs) |d| {
        if (self.def_of(d).inst_id == inst) return true;
    }
    return false;
}

/// Adds one binder per bound variable of bound `bidx` ranging over set `s`.
pub fn add_binders(self: *ModelEnv, bidx: u32, s: ValueId) Error!void {
    assert(s != none);
    const b = self.bound_at(bidx);
    if (!self.pool.is_set(s)) return self.pool.fail_value(
        "Attempted to quantify over the non-set value ",
        s,
        "",
    );
    const c = try self.pool.elems(s);
    const n = self.pool.elem_count(c);
    if (b.is_tuple) {
        try self.aux.appendSlice(self.gpa, &.{ bidx, invalid, c, 0, n });
        return;
    }
    var k: u32 = 0;
    while (k < b.names.len) : (k += 1) try self.aux.appendSlice(
        self.gpa,
        &.{ bidx, k, c, 0, n },
    );
    assert(b.names.len > 0);
}

/// Resets the odometer; false when some binder ranges over the empty set.
pub fn binders_start(self: *ModelEnv, base: u32, count: u32) bool {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(base + count * binder_width <= self.aux.items.len);
    var k: u32 = 0;
    var any_empty = false;
    while (k < count) : (k += 1) {
        const o = base + k * binder_width;
        self.aux.items[o + 3] = 0;
        if (self.aux.items[o + 4] == 0) any_empty = true;
    }
    return !any_empty;
}

/// Advances the odometer: the first binder fastest (`first_fastest`) or the last one.
pub fn binders_next(self: *ModelEnv, base: u32, count: u32, first_fastest: bool) bool {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(base + count * binder_width <= self.aux.items.len);
    var j: u32 = 0;
    while (j < count) : (j += 1) {
        const k = if (first_fastest) j else count - 1 - j;
        const o = base + k * binder_width;
        self.aux.items[o + 3] += 1;
        if (self.aux.items[o + 3] < self.aux.items[o + 4]) return true;
        self.aux.items[o + 3] = 0;
    }
    return false;
}

pub fn binder_value(self: *const ModelEnv, base: u32, k: u32) ValueId {
    assert(self.cells.items.len >= self.cells_frozen);
    const o = base + k * binder_width;
    assert(o + 4 < self.aux.items.len);
    return self.pool.elem_at(self.aux.items[o + 2], self.aux.items[o + 3]);
}

pub fn binders_env(self: *ModelEnv, base: u32, count: u32, env: u32) Error!u32 {
    assert(env < self.cells.items.len);
    var e = env;
    var k: u32 = 0;
    while (k < count) : (k += 1) {
        const o = base + k * binder_width;
        const b = self.bound_at(self.aux.items[o]);
        const v = self.binder_value(base, k);
        if (self.aux.items[o + 1] == invalid) {
            e = try self.bind_tuple(e, b.names, v);
        } else {
            e = try self.bind_val(e, self.str_ids(b.names)[self.aux.items[o + 1]], v);
        }
    }
    assert(e < self.cells.items.len);
    return e;
}

pub fn bind_tuple(self: *ModelEnv, env: u32, names_r: RangeSlice, v: ValueId) Error!u32 {
    assert(env < self.cells.items.len);
    const names = self.str_ids(names_r);
    const p = &self.pool;
    if (p.tag(v) != .tuple or p.fcn_len(v) != names.len) {
        p.msg_reset();
        try p.msg_text("Attempted to match the tuple pattern <<");
        for (names, 0..) |n, k| {
            if (k > 0) try p.msg_text(", ");
            try p.msg_text(self.name_text(n));
        }
        try p.msg_text(">> against the value ");
        try p.msg_val(v);
        return error.EvalFailed;
    }
    var e = env;
    for (names, 0..) |n, k| e = try self.bind_val(e, n, p.kid(v, @intCast(k)));
    assert(e < self.cells.items.len);
    return e;
}
