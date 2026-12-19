//! Lowerer: primed-variable scans, bound lowering helpers and model decoding.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const LinExpr = @import("symbolic_types.zig").LinExpr;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymVal = @import("symbolic_types.zig").SymVal;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const Polarity = schema_mod.Polarity;
const DecodeItem = Lowerer.DecodeItem;
const PrimeScanItem = Lowerer.PrimeScanItem;
const composite_len = Lowerer.composite_len;

pub fn primed_var_index(self: *Lowerer, n: NodeId, env_id: u32) SymError!?u32 {
    assert(n != invalid);
    assert(env_id < self.env.cells.items.len);
    const e = self.env.node(n);
    if (e != .op or e.op.kind != .prime) return null;
    const inner = self.env.node_ids(e.op.args)[0];
    const ie = self.env.node(inner);
    if (ie != .ident) return null;
    const res = self.env.resolve_ref(
        ie.ident.name,
        ie.ident.module_alias,
        env_id,
        &.{},
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    if (res.kind == .sym and res.sym.kind == .variable) return self.env.var_index.get(res.name);
    return null;
}

pub fn node_has_prime(self: *Lowerer, root: NodeId, env0: u32, bind0: u32) bool {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    var stack: [128]PrimeScanItem = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root, .env = env0, .bind = bind0, .depth = 0 };
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 1024) return true;
        sp -= 1;
        const it = stack[sp];
        if (it.depth >= max_call_depth) return true;
        if (self.step_prime_scan(it, &stack, &sp)) return true;
    }
    return false;
}

pub fn push_prime_item(
    stack: *[128]PrimeScanItem,
    sp: *usize,
    nid: NodeId,
    env_id: u32,
    bind_id: u32,
    depth: u16,
) bool {
    assert(nid != invalid);
    assert(sp.* <= stack.len);
    if (sp.* >= stack.len) return false;
    stack[sp.*] = .{ .node = nid, .env = env_id, .bind = bind_id, .depth = depth };
    sp.* += 1;
    return true;
}

pub fn step_prime_scan(
    self: *Lowerer,
    it: PrimeScanItem,
    stack: *[128]PrimeScanItem,
    sp: *usize,
) bool {
    assert(it.node != invalid);
    assert(it.env < self.env.cells.items.len);
    switch (self.env.node(it.node)) {
        .op => |o| {
            if (o.kind == .prime or o.kind == .unchanged or o.kind == .box_act or
                o.kind == .angle_act) return true;
            for (self.env.node_ids(o.args)) |a| {
                if (!push_prime_item(stack, sp, a, it.env, it.bind, it.depth)) return true;
            }
        },
        .ident, .apply => {
            const ne = self.env.node(it.node);
            if (ne == .apply) {
                for (self.env.node_ids(ne.apply.args)) |a| {
                    if (!push_prime_item(stack, sp, a, it.env, it.bind, it.depth)) return true;
                }
            }
            if (self.expand_enabled_def(it.node, it.env, it.bind) catch return true) |exp| {
                if (!push_prime_item(stack, sp, exp.node, exp.env, exp.bind, it.depth + 1)) {
                    return true;
                }
            }
        },
        .if_expr => |ie| {
            if (!push_prime_item(stack, sp, ie.cond, it.env, it.bind, it.depth)) return true;
            if (!push_prime_item(stack, sp, ie.then_br, it.env, it.bind, it.depth)) return true;
            if (!push_prime_item(stack, sp, ie.else_br, it.env, it.bind, it.depth)) return true;
        },
        .quant => |q| {
            if (!push_prime_item(stack, sp, q.body, it.env, it.bind, it.depth)) return true;
            const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
            for (bs) |b| {
                if (b.set_node != invalid) {
                    if (!push_prime_item(stack, sp, b.set_node, it.env, it.bind, it.depth)) {
                        return true;
                    }
                }
            }
        },
        .let_in => |li| {
            if (!push_prime_item(stack, sp, li.body, it.env, it.bind, it.depth + 1)) {
                return true;
            }
        },
        .label => |lb| {
            if (!push_prime_item(stack, sp, lb.body, it.env, it.bind, it.depth)) return true;
        },
        else => {},
    }
    return false;
}

pub fn lower_pred_with_bind(
    self: *Lowerer,
    node: NodeId,
    env_id: u32,
    bind_id: u32,
    cur: []const SymValId,
    pol: Polarity,
) SymError!smt.Lit {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    const sv = try self.lower_expr_with_bind(node, env_id, bind_id, cur, pol);
    return self.expect_bool_lit(sv);
}

pub fn lower_expr_with_bind(
    self: *Lowerer,
    node: NodeId,
    env_id: u32,
    bind_id: u32,
    cur: []const SymValId,
    pol: Polarity,
) SymError!SymValId {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    self.cur_state = cur;
    self.nxt_state = null;
    self.record_skolems = false;
    return self.run_lowering(node, env_id, bind_id, pol);
}

// ---------------------------------------------------------------- Model decoding (iterative!)

pub fn eval_lin_model(self: *const Lowerer, e: LinExpr) SymError!i128 {
    assert(self.solver.has_model);
    assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
    var acc = e.offset;
    for (self.lin_slice(e)) |t| {
        const mv = self.solver.model_int(t.var_id);
        const prod = try smt.checked_mul(t.coeff, mv);
        acc = try smt.checked_add(acc, prod);
    }
    return acc;
}

pub fn decode_sym_val(self: *Lowerer, root: SymValId) SymError!ValueId {
    assert(self.solver.has_model);
    assert(root < self.vals.items.len);
    var stack: [128]DecodeItem = undefined;
    var sp: usize = 1;
    stack[0] = .{ .id = root, .stage = 0, .base = 0 };
    var res: std.ArrayList(ValueId) = .empty;
    defer res.deinit(self.gpa);
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        assert(steps < 4096);
        const top = &stack[sp - 1];
        const sv = self.vals.items[top.id];
        if (top.stage == 0) {
            if (try self.decode_sym_leaf(sv, &res)) {
                sp -= 1;
                continue;
            }
            top.stage = 1;
            top.base = @intCast(res.items.len);
            try self.push_decode_children(sv, &stack, &sp);
            continue;
        }
        const built = try self.finish_decode_composite(sv, res.items[top.base..]);
        res.items.len = top.base;
        try res.append(self.gpa, built);
        sp -= 1;
    }
    assert(res.items.len == 1);
    return res.items[0];
}

pub fn decode_sym_leaf(self: *Lowerer, sv: SymVal, res: *std.ArrayList(ValueId)) SymError!bool {
    assert(self.solver.has_model);
    switch (sv) {
        .bool_v => |l| {
            try res.append(self.gpa, self.env.pool.mk_bool(self.solver.model_bool(l)));
            return true;
        },
        .int_v => |le| {
            const iv = try self.eval_lin_model(le);
            if (iv < value.tlc_int_min or iv > value.tlc_int_max) {
                return error.ArithmeticOverflow;
            }
            const vid = self.env.pool.mk_int_in(.perm, @intCast(iv)) catch
                return error.EvalFailed;
            try res.append(self.gpa, vid);
            return true;
        },
        .enum_v => |ev| {
            const code: i128 = switch (ev) {
                .constant => |c| c,
                .sym => |av| self.solver.model_int(av),
            };
            const vid = self.enums.decode(code) orelse return error.EvalFailed;
            try res.append(self.gpa, vid);
            return true;
        },
        .fin_set_v => |r| {
            var elems: std.ArrayList(ValueId) = .empty;
            defer elems.deinit(self.gpa);
            for (0..r.len) |i| {
                const el = self.set_elems.items[r.start + i];
                if (self.solver.model_bool(el.lit)) try elems.append(self.gpa, el.key);
            }
            const raw = self.env.pool.mk_set(elems.items) catch return error.EvalFailed;
            const perm = self.env.pool.promote(raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return error.EvalFailed,
            };
            try res.append(self.gpa, perm);
            return true;
        },
        .set_const => |sc| {
            try res.append(self.gpa, sc);
            return true;
        },
        .tuple_v, .record_v, .fcn_v => return false,
        else => return error.Unsupported,
    }
}

pub fn push_decode_children(
    self: *Lowerer,
    sv: SymVal,
    stack: *[128]DecodeItem,
    sp: *usize,
) SymError!void {
    assert(sp.* > 0);
    assert(sp.* <= stack.len);
    const n = composite_len(sv);
    if (sp.* + n > stack.len) return error.Unsupported;
    var k: usize = n;
    while (k > 0) {
        k -= 1;
        stack[sp.*] = .{ .id = self.composite_child(sv, k), .stage = 0, .base = 0 };
        sp.* += 1;
    }
}

pub fn finish_decode_composite(
    self: *Lowerer,
    sv: SymVal,
    items: []const ValueId,
) SymError!ValueId {
    assert(items.len <= max_fcn_dom);
    const raw = switch (sv) {
        .tuple_v => self.env.pool.mk_tuple(items) catch return error.EvalFailed,
        .record_v => |r| blk: {
            var names: [max_fcn_dom]StrId = undefined;
            for (0..r.len) |i| names[i] = self.fields.items[r.start + i].name;
            break :blk self.env.pool.mk_record_sorted(
                .scratch,
                names[0..r.len],
                items,
            ) catch return error.EvalFailed;
        },
        .fcn_v => |f| blk: {
            var keys: [max_fcn_dom]ValueId = undefined;
            for (0..f.len) |i| keys[i] = self.fcn_entries.items[f.start + i].key;
            break :blk self.env.pool.mk_fcn_sorted(
                .scratch,
                keys[0..f.len],
                items,
            ) catch return error.EvalFailed;
        },
        else => unreachable,
    };
    return self.env.pool.promote(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.EvalFailed,
    };
}
